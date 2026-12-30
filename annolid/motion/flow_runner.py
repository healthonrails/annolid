"""
Standalone optical-flow runner (Farneback, Torch Farneback, or RAFT) for videos.

Usage (CLI):
    python -m annolid.motion.flow_runner --video /path/to/video.mp4 \
        --backend farneback --csv flow_stats.csv --ndjson flow.ndjson \
        --viz quiver

Notes:
- Torch Farneback uses --backend farneback_torch.
- RAFT requires torch+torchvision optical_flow models; pass --backend raft to opt in.
- Overlays use annolid.utils.draw.draw_flow for visualization and can be streamed
  via a preview callback instead of saving to disk.
- NDJSON output mirrors depth-anything metadata: one record per frame with
  base64-encoded uint16 flow components and scales for reconstruction.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import csv
import gzip
import io
import json
from pathlib import Path
import threading
from typing import Any, Callable, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from annolid.motion import flow_viz
from annolid.motion.optical_flow import (
    DEFAULT_FARNEBACK_ITERATIONS,
    DEFAULT_FARNEBACK_LEVELS,
    DEFAULT_FARNEBACK_POLY_N,
    DEFAULT_FARNEBACK_POLY_SIGMA,
    DEFAULT_FARNEBACK_PYR_SCALE,
    DEFAULT_FARNEBACK_WINSIZE,
    DIS_OPTICAL_FLOW_PRESETS,
    OPTICAL_FLOW_BACKENDS,
    compute_optical_flow_field,
    normalize_optical_flow_backend,
    resolve_optical_flow_backend_flags,
)
from annolid.utils import draw
from annolid.utils.atomic_io import atomic_write_file
from annolid.utils.logger import logger

_DEFAULT_COMPUTE_OPTICAL_FLOW_FIELD = compute_optical_flow_field
DEFAULT_FLOW_GZIP_COMPRESSLEVEL = 3
_PERCENTILE_MAX_SAMPLES = 65536
_MIN_STABLE_MAG_SCALE = 1e-3
_MAX_DECOMPRESSED_COMPONENT_BYTES = 128 * 1024 * 1024  # 128 MiB cap per component


class _FlowRunCancelled(Exception):
    """Internal sentinel used to abort atomic NDJSON promotion on cooperative stop."""


def _decompress_gzip_bounded(payload: bytes, max_bytes: int) -> bytes:
    """Decompress gzip bytes while enforcing a strict upper size cap."""
    limit = max(1, int(max_bytes))
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as gz:
        raw = gz.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(
            f"Decompressed optical-flow component exceeds safety cap ({limit} bytes)."
        )
    return raw


def _fast_percentile(
    arr: np.ndarray,
    q: float,
    *,
    max_samples: int = _PERCENTILE_MAX_SAMPLES,
    default: float = 1.0,
) -> float:
    """Compute exact percentile on small arrays and strided percentile on large frames."""
    if arr.size == 0:
        return float(default)
    flat = arr.ravel()
    if flat.size > max_samples:
        stride = max(1, flat.size // max_samples)
        flat = flat[::stride]
    if not np.isfinite(flat).all():
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            return float(default)
    return float(np.percentile(flat, q))


def flow_to_color(
    flow: np.ndarray,
    max_mag: Optional[float] = None,
    *,
    mag: Optional[np.ndarray] = None,
    ang_deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Convert flow (H, W, 2) to an RGB visualization similar to classic flow color wheels.
    Hue encodes direction; saturation encodes magnitude; value is fixed bright.
    """
    flow_f32 = np.asarray(flow, dtype=np.float32)
    if flow_f32.ndim != 3 or flow_f32.shape[2] < 2:
        raise ValueError(f"Expected flow with shape (H, W, 2), got {flow_f32.shape}")
    dx = flow_f32[..., 0]
    dy = flow_f32[..., 1]
    h, w = dx.shape[:2]
    if h == 0 or w == 0:
        return np.empty((h, w, 3), dtype=np.uint8)

    if mag is not None and ang_deg is not None:
        mag_arr = np.asarray(mag, dtype=np.float32)
        ang_work = np.array(ang_deg, dtype=np.float32, copy=True)
    else:
        computed_mag, computed_ang = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        mag_arr = computed_mag if mag is None else np.asarray(mag, dtype=np.float32)
        ang_work = (
            computed_ang
            if ang_deg is None
            else np.array(ang_deg, dtype=np.float32, copy=True)
        )

    if max_mag is None:
        max_mag = _fast_percentile(mag_arr, 95.0, default=1.0)
    max_mag = max(float(max_mag), 1e-6)

    hsv = np.empty((h, w, 3), dtype=np.uint8)
    if not np.isfinite(ang_work).all():
        ang_work = np.nan_to_num(ang_work, nan=0.0, posinf=0.0, neginf=0.0)
    np.mod(ang_work, 360.0, out=ang_work)
    np.multiply(ang_work, 0.5, out=ang_work)
    np.clip(ang_work, 0.0, 179.0, out=ang_work)
    hsv[..., 0] = ang_work

    sat = (
        mag_arr.copy()
        if np.isfinite(mag_arr).all()
        else np.nan_to_num(mag_arr, nan=0.0, posinf=0.0, neginf=0.0)
    )
    np.multiply(sat, 255.0 / max_mag, out=sat)
    np.clip(sat, 0.0, 255.0, out=sat)
    hsv[..., 1] = sat
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def flow_to_colorwheel(
    flow: np.ndarray,
    max_mag: Optional[float] = None,
    *,
    mag: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert flow (H, W, 2) to a Middlebury colorwheel RGB visualization."""
    flow_f32 = np.asarray(flow, dtype=np.float32)
    dx = flow_f32[..., 0]
    dy = flow_f32[..., 1]
    if max_mag is None:
        mag_arr = (
            np.hypot(dx, dy).astype(np.float32, copy=False)
            if mag is None
            else np.asarray(mag, dtype=np.float32)
        )
        max_mag = _fast_percentile(mag_arr, 95.0, default=1.0)
    inv_scale = 1.0 / max(float(max_mag), 1e-6)
    return flow_viz.flow_uv_to_colors(
        dx * inv_scale, dy * inv_scale, convert_to_bgr=False
    )


def _rgb_to_rgba_overlay(
    rgb: np.ndarray,
    *,
    opacity: int = 70,
    mag: Optional[np.ndarray] = None,
    max_mag: Optional[float] = None,
    fade_static: bool = False,
) -> np.ndarray:
    """Pack an RGB overlay into a contiguous RGBA buffer without intermediate copies."""
    h, w = rgb.shape[:2]
    alpha_max = int(np.clip(float(opacity), 0.0, 100.0) / 100.0 * 255.0)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    if fade_static and mag is not None and alpha_max > 0 and mag.size > 0:
        scale_ref = (
            max(float(max_mag), _MIN_STABLE_MAG_SCALE)
            if max_mag is not None
            else max(_fast_percentile(mag, 95.0, default=1.0), _MIN_STABLE_MAG_SCALE)
        )
        # Smoothly attenuate near-zero static pixels so the white neutral background
        # of HSV/colorwheel maps does not haze over stationary video regions.
        ramp = np.clip(
            np.nan_to_num(mag, nan=0.0, posinf=scale_ref, neginf=0.0)
            * (4.0 / scale_ref),
            0.0,
            1.0,
        )
        rgba[..., 3] = np.clip(np.rint(ramp * alpha_max), 0.0, 255.0).astype(np.uint8)
    else:
        rgba[..., 3] = alpha_max
    return rgba


def ensure_rgba_overlay(
    overlay: np.ndarray,
    *,
    opacity: int = 70,
    rescale_alpha: bool = False,
    reference_opacity: Optional[int] = None,
) -> np.ndarray:
    """Ensure an RGB or RGBA uint8 overlay is a contiguous 4-channel RGBA array.

    By default, existing 4-channel RGBA overlays are returned untouched so
    pre-computed per-pixel alpha fades are preserved. Set ``rescale_alpha=True``
    to dynamically scale an existing RGBA overlay's alpha to ``opacity``.
    """
    arr = np.asarray(overlay, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected 3- or 4-channel overlay image, got {arr.shape}")
    if arr.shape[2] == 3:
        return _rgb_to_rgba_overlay(arr, opacity=opacity)
    out = np.ascontiguousarray(arr[..., :4], dtype=np.uint8)
    if rescale_alpha:
        target_pct = float(np.clip(float(opacity), 0.0, 100.0))
        ref_pct = (
            float(np.clip(float(reference_opacity), 0.0, 100.0))
            if reference_opacity is not None
            else 100.0
        )
        out = out.copy()
        if target_pct <= 0.0:
            out[..., 3] = 0
        elif ref_pct > 0.0 and abs(target_pct - ref_pct) > 1e-6:
            scale = target_pct / ref_pct
            out[..., 3] = np.clip(
                np.rint(out[..., 3].astype(np.float32) * scale), 0.0, 255.0
            ).astype(np.uint8)
    return out


def flow_to_quiver_rgba(
    flow: np.ndarray,
    *,
    opacity: int = 70,
    step: int = 16,
    gain: float = 1.0,
    arrowheads: bool = True,
) -> np.ndarray:
    """Render flow vectors directly onto a single transparent RGBA overlay."""
    flow_f32 = np.asarray(flow, dtype=np.float32)
    h, w = flow_f32.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    alpha_val = int(np.clip(float(opacity), 0.0, 100.0) / 100.0 * 255.0)
    if h <= 0 or w <= 0 or alpha_val == 0:
        return rgba

    gain_f = float(gain)
    flow_scaled = flow_f32 if gain_f == 1.0 else (flow_f32 * gain_f)
    # Pure green has identical channel values in RGB and BGR, so OpenCV polylines can
    # write directly into the 4-channel RGBA buffer in a single pass with zero copies.
    draw.draw_flow(
        rgba,
        flow_scaled,
        step=max(1, int(step)),
        quiver=(0, 100, 0, alpha_val),
        in_place=True,
        draw_arrowheads=bool(arrowheads),
        dot_color=(0, 255, 0, alpha_val),
    )
    return rgba


def _stamp_legend_on_overlay(
    overlay: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    """Stamp a compact corner colorwheel/HSV legend onto an RGB or RGBA overlay."""
    if overlay.ndim != 3 or overlay.shape[2] not in (3, 4):
        return overlay
    h, w = int(overlay.shape[0]), int(overlay.shape[1])
    side = int(np.clip(min(h, w) // 5, 24, 96))
    margin = 6
    if h <= side + 2 * margin or w <= side + 2 * margin:
        return overlay
    out = overlay.copy()
    is_rgba = out.shape[2] == 4
    legend = flow_viz.make_colorwheel_legend(
        size=side,
        mode=mode,
        as_rgba=is_rgba,
        convert_to_bgr=False,
    )
    y0 = margin
    x0 = w - side - margin
    if is_rgba:
        mask = legend[..., 3] > 0
        roi = out[y0 : y0 + side, x0 : x0 + side]
        roi[mask] = legend[mask]
    else:
        out[y0 : y0 + side, x0 : x0 + side] = legend
    return out


def render_flow_overlay(
    flow: np.ndarray,
    *,
    visualization: str = "quiver",
    opacity: int = 70,
    quiver_step: int = 16,
    quiver_gain: float = 1.0,
    max_mag: Optional[float] = None,
    mag: Optional[np.ndarray] = None,
    ang_deg: Optional[np.ndarray] = None,
    as_rgba: bool = False,
    fade_static: bool = False,
    arrowheads: bool = True,
    draw_legend: bool = False,
) -> np.ndarray:
    """Render a quiver, HSV, or Middlebury colorwheel overlay for `flow`."""
    viz = str(visualization or "").strip().lower()
    if viz == "hsv":
        rgb = flow_to_color(flow, max_mag=max_mag, mag=mag, ang_deg=ang_deg)
        if not as_rgba:
            return _stamp_legend_on_overlay(rgb, mode="hsv") if draw_legend else rgb
        mag_for_alpha = (
            mag
            if mag is not None or not fade_static
            else np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32, copy=False)
        )
        rgba = _rgb_to_rgba_overlay(
            rgb,
            opacity=opacity,
            mag=mag_for_alpha,
            max_mag=max_mag,
            fade_static=fade_static,
        )
        return _stamp_legend_on_overlay(rgba, mode="hsv") if draw_legend else rgba
    if viz == "colorwheel":
        rgb = flow_to_colorwheel(flow, max_mag=max_mag, mag=mag)
        if not as_rgba:
            return (
                _stamp_legend_on_overlay(rgb, mode="colorwheel") if draw_legend else rgb
            )
        mag_for_alpha = (
            mag
            if mag is not None or not fade_static
            else np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32, copy=False)
        )
        rgba = _rgb_to_rgba_overlay(
            rgb,
            opacity=opacity,
            mag=mag_for_alpha,
            max_mag=max_mag,
            fade_static=fade_static,
        )
        return (
            _stamp_legend_on_overlay(rgba, mode="colorwheel") if draw_legend else rgba
        )
    return flow_to_quiver_rgba(
        flow,
        opacity=opacity,
        step=quiver_step,
        gain=quiver_gain,
        arrowheads=arrowheads,
    )


def _compute_mean_flow(
    flow: np.ndarray, *, mag: Optional[np.ndarray] = None
) -> Tuple[float, float, float]:
    flow_arr = np.asarray(flow, dtype=np.float32)
    if flow_arr.size == 0 or flow_arr.ndim != 3 or flow_arr.shape[2] < 2:
        return 0.0, 0.0, 0.0
    dx = flow_arr[..., 0]
    dy = flow_arr[..., 1]
    if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
        dx = np.nan_to_num(dx, nan=0.0, posinf=0.0, neginf=0.0)
        dy = np.nan_to_num(dy, nan=0.0, posinf=0.0, neginf=0.0)
    mag_arr = np.hypot(dx, dy) if mag is None else np.asarray(mag, dtype=np.float32)
    if not np.isfinite(mag_arr).all():
        mag_arr = np.nan_to_num(mag_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if mag_arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_dx = float(np.mean(dx, dtype=np.float64))
    mean_dy = float(np.mean(dy, dtype=np.float64))
    mean_mag = float(np.mean(mag_arr, dtype=np.float64))
    return mean_dx, mean_dy, mean_mag


def encode_flow_array(
    arr: np.ndarray,
    quantize: bool = True,
    *,
    compresslevel: int = DEFAULT_FLOW_GZIP_COMPRESSLEVEL,
    include_p95: bool = False,
) -> dict:
    """Encode a 2D float array with gzip + base64 (uint16 quantized or raw float16)."""
    data = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    d_min = float(data.min()) if data.size else 0.0
    d_max = float(data.max()) if data.size else 0.0
    scale: dict[str, float] = {"min": d_min, "max": d_max}
    if include_p95:
        scale["p95"] = _fast_percentile(data, 95.0, default=d_max)

    if quantize:
        span = d_max - d_min
        if abs(span) < 1e-6:
            quantized = np.zeros(data.shape, dtype=np.uint16)
        else:
            normalized = (data - d_min) * (65535.0 / span)
            quantized = np.clip(np.rint(normalized), 0.0, 65535.0).astype(np.uint16)
        raw_bytes = np.ascontiguousarray(quantized).tobytes()
        dtype = "uint16"
    else:
        # Clamp to finite float16 range before cast so extreme outliers saturate
        # cleanly instead of overflowing to +/-inf and decoding back to 0.0.
        f16_max = float(np.finfo(np.float16).max)
        clipped = np.clip(data, -f16_max, f16_max)
        arr16 = np.ascontiguousarray(clipped, dtype=np.float16)
        raw_bytes = arr16.tobytes()
        dtype = "float16"

    compressed = gzip.compress(raw_bytes, compresslevel=int(compresslevel))
    b64 = base64.b64encode(compressed).decode("ascii")
    return {
        "dtype": dtype,
        "shape": list(data.shape),
        "scale": scale,
        "compressed": True,
        "data": b64,
    }


# Backward-compatible alias for internal callers/tests.
_encode_array = encode_flow_array


def decode_flow_component(
    comp: Optional[Mapping[str, Any]],
    height: int,
    width: int,
    *,
    rescale_factor_by_axis: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Decode one encoded flow component (compressed base64 or legacy values list)."""
    if not comp or not isinstance(comp, Mapping):
        return None
    target_h = int(height)
    target_w = int(width)
    if target_h <= 0 or target_w <= 0:
        return None

    dtype_raw = comp.get("dtype")
    dtype_name = str(dtype_raw).strip().lower() if dtype_raw is not None else "uint16"
    if dtype_name == "float16":
        np_dtype = np.float16
    elif dtype_name == "float32":
        np_dtype = np.float32
    elif dtype_name == "uint16":
        np_dtype = np.uint16
    else:
        return None

    values = comp.get("values")
    if values is None and comp.get("compressed"):
        b64 = comp.get("data")
        if not b64:
            return None
        try:
            shape = comp.get("shape") or []
            itemsize = int(np.dtype(np_dtype).itemsize)
            max_bytes = _MAX_DECOMPRESSED_COMPONENT_BYTES
            if shape:
                dims = tuple(int(s) for s in shape)
                if len(dims) != 2 or dims[0] <= 0 or dims[1] <= 0:
                    return None
                expected_bytes = dims[0] * dims[1] * itemsize
                if expected_bytes > _MAX_DECOMPRESSED_COMPONENT_BYTES:
                    return None
                max_bytes = expected_bytes
            raw = _decompress_gzip_bounded(base64.b64decode(b64), max_bytes=max_bytes)
            arr = np.frombuffer(raw, dtype=np_dtype)
            if shape:
                arr = arr.reshape(tuple(int(s) for s in shape))
        except Exception:
            logger.debug(
                "Failed decoding compressed optical-flow component.", exc_info=True
            )
            return None
    else:
        if values is None:
            return None
        try:
            arr = np.asarray(values, dtype=np_dtype)
        except Exception:
            logger.debug(
                "Failed coercing legacy optical-flow component values.", exc_info=True
            )
            return None

    if arr.ndim != 2 or arr.size == 0:
        return None

    scale = comp.get("scale")
    scale_map = scale if isinstance(scale, Mapping) else {}
    has_min = "min" in scale_map and scale_map.get("min") is not None
    has_max = "max" in scale_map and scale_map.get("max") is not None

    try:
        if dtype_name == "uint16":
            v_min = float(scale_map.get("min", 0.0))
            v_max = float(scale_map.get("max", 0.0))
            if not (np.isfinite(v_min) and np.isfinite(v_max)):
                v_min, v_max = 0.0, 0.0
            if v_max < v_min:
                return None
            span = v_max - v_min
            if abs(span) < 1e-6:
                out = np.full(arr.shape, v_min, dtype=np.float32)
            else:
                out = arr.astype(np.float32) * (span / 65535.0) + v_min
                out = np.clip(out, v_min, v_max)
        else:
            out = arr.astype(np.float32, copy=False)
            if not np.isfinite(out).all():
                out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            if has_min and has_max:
                v_min = float(scale_map["min"])
                v_max = float(scale_map["max"])
                if np.isfinite(v_min) and np.isfinite(v_max) and v_max >= v_min:
                    out = np.clip(out, v_min, v_max)

        if out.shape != (target_h, target_w):
            src_h, src_w = int(out.shape[0]), int(out.shape[1])
            out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if rescale_factor_by_axis == "x" and src_w > 0:
                out = out * np.float32(float(target_w) / float(src_w))
            elif rescale_factor_by_axis == "y" and src_h > 0:
                out = out * np.float32(float(target_h) / float(src_h))
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        logger.debug("Failed reconstructing optical-flow component.", exc_info=True)
        return None


def decode_flow_record(record: Mapping[str, Any]) -> Optional[np.ndarray]:
    """Decode `(H, W, 2)` float32 flow from an OpticalFlow NDJSON record."""
    try:
        height = int(record.get("imageHeight") or 0)
        width = int(record.get("imageWidth") or 0)
        if height <= 0 or width <= 0:
            return None
        other = record.get("otherData")
        if not isinstance(other, Mapping):
            return None
        dx_comp = other.get("flow_dx_raw") or other.get("flow_dx")
        dy_comp = other.get("flow_dy_raw") or other.get("flow_dy")
        dx = decode_flow_component(dx_comp, height, width, rescale_factor_by_axis="x")
        dy = decode_flow_component(dy_comp, height, width, rescale_factor_by_axis="y")
        if dx is None or dy is None:
            return None
        return np.stack((dx, dy), axis=-1).astype(np.float32, copy=False)
    except Exception:
        logger.debug("Failed decoding optical-flow NDJSON record.", exc_info=True)
        return None


def _build_flow_record(
    video_name: str,
    frame_index: int,
    flow: np.ndarray,
    image_height: int,
    image_width: int,
    quantize: bool = True,
    *,
    mag: Optional[np.ndarray] = None,
    compresslevel: int = DEFAULT_FLOW_GZIP_COMPRESSLEVEL,
) -> dict:
    """Create a depth-like NDJSON record for optical flow without float16 overflow."""
    dx = np.asarray(flow[..., 0], dtype=np.float32)
    dy = np.asarray(flow[..., 1], dtype=np.float32)
    mag_f32 = np.hypot(dx, dy) if mag is None else np.asarray(mag, dtype=np.float32)

    return {
        "version": "OpticalFlow",
        "flags": {},
        "shapes": [],
        "imagePath": "",
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
        "otherData": {
            "flow_dx_raw": encode_flow_array(
                dx, quantize=quantize, compresslevel=compresslevel
            ),
            "flow_dy_raw": encode_flow_array(
                dy, quantize=quantize, compresslevel=compresslevel
            ),
            "flow_mag_raw": encode_flow_array(
                mag_f32,
                quantize=quantize,
                compresslevel=compresslevel,
                include_p95=True,
            ),
        },
        "frame_index": int(frame_index),
        "video_name": video_name,
    }


def _compose_flow_video_frame(
    frame_bgr: np.ndarray,
    overlay_rgba: np.ndarray,
    *,
    video_mode: str = "blend",
    legend_bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose a BGR video frame from source ``frame_bgr`` and ``overlay_rgba``."""
    h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    ov = overlay_rgba
    if ov.shape[0] != h or ov.shape[1] != w:
        ov = cv2.resize(ov, (w, h), interpolation=cv2.INTER_LINEAR)
    ov_bgr = cv2.cvtColor(ov[..., :3], cv2.COLOR_RGB2BGR)
    alpha = ov[..., 3:4].astype(np.float32) * np.float32(1.0 / 255.0)
    blended = np.clip(
        frame_bgr.astype(np.float32) * (1.0 - alpha)
        + ov_bgr.astype(np.float32) * alpha,
        0.0,
        255.0,
    ).astype(np.uint8)

    mode = str(video_mode or "blend").strip().lower()
    if mode == "overlay":
        out = ov_bgr.copy()
    elif mode == "side_by_side":
        out = np.concatenate([frame_bgr, blended], axis=1)
    else:
        out = blended

    if legend_bgr is not None and legend_bgr.size > 0:
        lh, lw = int(legend_bgr.shape[0]), int(legend_bgr.shape[1])
        margin = 8
        if out.shape[0] > lh + 2 * margin and out.shape[1] > lw + 2 * margin:
            y0 = margin
            x0 = out.shape[1] - lw - margin
            if legend_bgr.ndim == 3 and legend_bgr.shape[2] == 4:
                la = legend_bgr[..., 3:4].astype(np.float32) * np.float32(1.0 / 255.0)
                roi = out[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
                out[y0 : y0 + lh, x0 : x0 + lw] = np.clip(
                    roi * (1.0 - la) + legend_bgr[..., :3].astype(np.float32) * la,
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                out[y0 : y0 + lh, x0 : x0 + lw] = legend_bgr[..., :3]
    return out


def process_video_flow(
    video_path: str,
    backend: str = "farneback",
    save_csv: Optional[str] = None,
    save_ndjson: Optional[str] = None,
    sample_stride: int = 1,
    visualization: str = "quiver",
    raft_model: str = "small",
    opacity: int = 70,
    quiver_step: int = 16,
    quiver_gain: float = 1.0,
    stable_hsv: bool = True,
    smooth: bool = False,
    smooth_kernel: int = 3,
    quantize: bool = True,
    use_torch_farneback: bool = False,
    farneback_pyr_scale: float = DEFAULT_FARNEBACK_PYR_SCALE,
    farneback_levels: int = DEFAULT_FARNEBACK_LEVELS,
    farneback_winsize: int = DEFAULT_FARNEBACK_WINSIZE,
    farneback_iterations: int = DEFAULT_FARNEBACK_ITERATIONS,
    farneback_poly_n: int = DEFAULT_FARNEBACK_POLY_N,
    farneback_poly_sigma: float = DEFAULT_FARNEBACK_POLY_SIGMA,
    scale: float = 1.0,
    max_dim: Optional[int] = None,
    torch_device: Optional[str] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    preview_callback: Optional[Callable[[dict], None]] = None,
    stop_event: Optional[threading.Event] = None,
    preview_as_rgba: bool = False,
    fade_static: bool = False,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    raft_iters: Optional[int] = None,
    dis_preset: Optional[str] = None,
    save_video: Optional[str] = None,
    video_mode: str = "blend",
    draw_legend: bool = False,
    prefer_cuda: Optional[bool] = None,
    use_umat: Optional[bool] = None,
    index_out: Optional[dict[str, Any]] = None,
) -> None:
    """
    Compute optical flow for a video and optionally stream overlays/metrics.

    Args:
        video_path: input video file path.
        backend: 'farneback' (default), 'farneback_torch', 'raft', or 'dis'.
        raft_model: 'small' or 'large' RAFT variant when backend='raft'.
        save_csv: output csv path with mean dx, dy, magnitude per frame (optional).
        save_ndjson: optional NDJSON path (depth-anything style) storing flow components.
        sample_stride: process every Nth frame (>=1).
        visualization: 'quiver', 'hsv', or 'colorwheel' for overlay previews.
        opacity: overlay opacity percent (0-100).
        quiver_step: arrow sampling density for quiver visualization.
        quiver_gain: arrow length gain for quiver visualization.
        stable_hsv: if True, stabilize HSV/colorwheel scaling across frames.
        smooth: spatially smooth flow before encoding/preview.
        smooth_kernel: odd kernel size for smoothing when enabled.
        quantize: store ndjson values quantized to uint16 (smaller); if False store float16.
        use_torch_farneback: attempt torch Farneback before cv CUDA/UMat/CPU.
        farneback_*: parameters forwarded to Farneback computation.
        scale: optional downscale factor in (0, 1] for faster computation.
        max_dim: optional max frame dimension cap for faster computation.
        torch_device: optional explicit torch device override ('cuda', 'mps', 'cpu').
        progress_callback: optional callable receiving integer percent progress.
        preview_callback: optional callable receiving overlay previews.
        stop_event: optional cooperative cancellation event.
        start_frame: inclusive 0-based start frame index (default 0).
        end_frame: optional inclusive 0-based end frame index (`None` or `< 0` means end of video).
        dis_preset: OpenCV DIS preset ('ultrafast', 'fast', 'medium') when backend='dis'.
        save_video: optional output MP4 path for rendered optical-flow visualization video.
        video_mode: 'blend' (default), 'overlay', or 'side_by_side' when save_video is set.
        draw_legend: draw a corner colorwheel/HSV legend onto exported video frames.
        prefer_cuda: optional override for OpenCV CUDA Farneback.
        use_umat: optional override for OpenCV OpenCL/UMat Farneback.
    """
    sample_stride = max(1, int(sample_stride))
    start_idx = max(0, int(start_frame))
    req_end_idx: Optional[int] = (
        int(end_frame) if (end_frame is not None and int(end_frame) >= 0) else None
    )
    normalized_backend = normalize_optical_flow_backend(backend)
    use_raft_backend, use_torch = resolve_optical_flow_backend_flags(
        backend,
        use_torch_farneback=use_torch_farneback,
    )
    use_dis_backend = (
        normalized_backend == "dis" and not use_raft_backend and not use_torch
    )
    # Honor explicit CPU-only torch_device for OpenCV GPU acceleration too when unspecified.
    if str(torch_device or "").strip().lower() == "cpu":
        if prefer_cuda is None:
            prefer_cuda = False
        if use_umat is None:
            use_umat = False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    stats: List[Tuple[int, float, float, float]] = []
    ndjson_path = Path(save_ndjson) if save_ndjson else None
    video_out_path = Path(save_video) if save_video else None
    completed_cleanly = False
    processed = 0
    # Per-run circuit breaker so unavailable/offline backends fall back once cleanly.
    backend_fallback_state: dict[str, bool] = {}
    written_offsets: dict[int, int] = {}
    written_p95_by_frame: dict[int, float] = {}
    ndjson_byte_pos = 0

    try:
        with ExitStack() as stack:
            stack.callback(cap.release)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if not np.isfinite(video_fps) or video_fps <= 0.0:
                video_fps = 30.0
            effective_end_idx: Optional[int] = req_end_idx
            if total_frames > 0:
                last_valid = total_frames - 1
                effective_end_idx = (
                    min(effective_end_idx, last_valid)
                    if effective_end_idx is not None
                    else last_valid
                )

            if effective_end_idx is not None and effective_end_idx > start_idx:
                step_span = effective_end_idx - start_idx
                total_flows = max(1, step_span // sample_stride)
            elif total_frames > 1 and effective_end_idx is None:
                total_flows = max(1, (total_frames - 1 - start_idx) // sample_stride)
            else:
                total_flows = 0

            ndjson_fh = (
                stack.enter_context(
                    atomic_write_file(ndjson_path, mode="w", encoding="utf-8")
                )
                if ndjson_path is not None
                else None
            )

            if start_idx > 0:
                if start_idx <= 64:
                    for _ in range(start_idx):
                        if not cap.grab():
                            break
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

            ret, prev_frame = cap.read()
            frame_idx = start_idx
            mag_scale: Optional[float] = None
            ema_alpha = 0.9  # higher -> slower adaptation
            video_name = Path(video_path).name
            viz_mode = str(visualization or "quiver").strip().lower()
            smooth_k = int(max(1, smooth_kernel))
            if smooth_k % 2 == 0:
                smooth_k += 1
            video_writer = None
            legend_bgra: Optional[np.ndarray] = None
            if (
                video_out_path is not None
                and draw_legend
                and viz_mode in {"hsv", "colorwheel"}
            ):
                legend_bgra = flow_viz.make_colorwheel_legend(
                    size=96,
                    mode=viz_mode,
                    as_rgba=True,
                    convert_to_bgr=True,
                )

            while ret and prev_frame is not None:
                if stop_event is not None and stop_event.is_set():
                    raise _FlowRunCancelled()
                if effective_end_idx is not None and frame_idx >= effective_end_idx:
                    break

                # When sample_stride > 1, grab skipped frames cheaply without full decoding,
                # then decode the frame immediately preceding the target frame so flow is
                # computed on a clean pair.
                if sample_stride > 1:
                    skip_remaining = sample_stride - 1
                    while skip_remaining > 0:
                        if (
                            effective_end_idx is not None
                            and frame_idx + 1 >= effective_end_idx
                        ):
                            break
                        if not cap.grab():
                            ret = False
                            break
                        frame_idx += 1
                        skip_remaining -= 1
                    if not ret:
                        break
                    if (
                        skip_remaining == 0
                        and (frame_idx - start_idx) % sample_stride != 0
                    ):
                        ret, prev_frame = cap.retrieve()
                        if not ret or prev_frame is None:
                            break

                ret, curr_frame = cap.read()
                frame_idx += 1
                if not ret or curr_frame is None:
                    break
                if effective_end_idx is not None and frame_idx > effective_end_idx:
                    break

                flow_call_kwargs: dict[str, Any] = {
                    "scale": scale,
                    "max_dim": max_dim,
                    "use_raft": use_raft_backend,
                    "raft_model": raft_model,
                    "use_torch_farneback": use_torch,
                    "torch_device": torch_device,
                    "farneback_pyr_scale": farneback_pyr_scale,
                    "farneback_levels": farneback_levels,
                    "farneback_winsize": farneback_winsize,
                    "farneback_iterations": farneback_iterations,
                    "farneback_poly_n": farneback_poly_n,
                    "farneback_poly_sigma": farneback_poly_sigma,
                }
                if use_dis_backend:
                    flow_call_kwargs["backend"] = "dis"
                    if dis_preset is not None:
                        flow_call_kwargs["dis_preset"] = dis_preset
                if prefer_cuda is not None:
                    flow_call_kwargs["prefer_cuda"] = prefer_cuda
                if use_umat is not None:
                    flow_call_kwargs["use_umat"] = use_umat
                if raft_iters is not None:
                    flow_call_kwargs["raft_iters"] = int(raft_iters)
                if (
                    use_raft_backend or use_torch or use_dis_backend
                ) and compute_optical_flow_field is _DEFAULT_COMPUTE_OPTICAL_FLOW_FIELD:
                    flow_call_kwargs["_fallback_state"] = backend_fallback_state
                flow = compute_optical_flow_field(
                    prev_frame,
                    curr_frame,
                    **flow_call_kwargs,
                )

                if smooth and smooth_k > 1:
                    flow[..., 0] = cv2.GaussianBlur(
                        flow[..., 0], (smooth_k, smooth_k), 0
                    )
                    flow[..., 1] = cv2.GaussianBlur(
                        flow[..., 1], (smooth_k, smooth_k), 0
                    )

                # Compute polar magnitude/angle once and reuse across stats, preview, video, and NDJSON export.
                need_overlay = (preview_callback is not None) or (
                    video_out_path is not None
                )
                ang_deg: Optional[np.ndarray] = None
                if need_overlay and viz_mode == "hsv":
                    mag, ang_deg = cv2.cartToPolar(
                        flow[..., 0], flow[..., 1], angleInDegrees=True
                    )
                else:
                    mag = np.hypot(flow[..., 0], flow[..., 1]).astype(
                        np.float32, copy=False
                    )
                mean_dx, mean_dy, mean_mag = _compute_mean_flow(flow, mag=mag)
                stats.append((frame_idx, mean_dx, mean_dy, mean_mag))
                processed += 1

                overlay_out: Optional[np.ndarray] = None
                if need_overlay:
                    color_max_mag: Optional[float] = None
                    if viz_mode in {"hsv", "colorwheel"} and stable_hsv and mag.size:
                        current_p95 = _fast_percentile(mag, 95.0, default=1.0)
                        clamped_p95 = max(current_p95, _MIN_STABLE_MAG_SCALE)
                        if mag_scale is None:
                            mag_scale = clamped_p95
                        else:
                            mag_scale = max(
                                ema_alpha * mag_scale + (1.0 - ema_alpha) * clamped_p95,
                                _MIN_STABLE_MAG_SCALE,
                            )
                        color_max_mag = mag_scale

                    overlay_out = render_flow_overlay(
                        flow,
                        visualization=viz_mode,
                        opacity=opacity,
                        quiver_step=quiver_step,
                        quiver_gain=quiver_gain,
                        max_mag=color_max_mag,
                        mag=mag,
                        ang_deg=ang_deg,
                        as_rgba=bool(preview_as_rgba or video_out_path is not None),
                        fade_static=bool(fade_static),
                        draw_legend=bool(draw_legend and video_out_path is None),
                    )

                if video_out_path is not None and overlay_out is not None:
                    composed = _compose_flow_video_frame(
                        curr_frame,
                        ensure_rgba_overlay(overlay_out, opacity=opacity),
                        video_mode=video_mode,
                        legend_bgr=legend_bgra,
                    )
                    if video_writer is None:
                        from annolid.postprocessing._video_frame_ops import (
                            atomic_video_writer,
                        )

                        out_h, out_w = int(composed.shape[0]), int(composed.shape[1])
                        video_writer = stack.enter_context(
                            atomic_video_writer(
                                video_out_path,
                                fps=max(1.0, video_fps / float(sample_stride)),
                                frame_size_wh=(out_w, out_h),
                            )
                        )
                    video_writer.write(composed)

                if preview_callback is not None and overlay_out is not None:
                    preview_payload_overlay = (
                        overlay_out
                        if preview_as_rgba
                        else (
                            overlay_out[..., :3]
                            if overlay_out.shape[2] == 4
                            and viz_mode in {"hsv", "colorwheel"}
                            else overlay_out
                        )
                    )
                    preview_callback(
                        {
                            "overlay": preview_payload_overlay,
                            "frame_index": frame_idx,
                            "mean_flow": {
                                "dx": mean_dx,
                                "dy": mean_dy,
                                "magnitude": mean_mag,
                            },
                        }
                    )
                    if stop_event is not None and stop_event.is_set():
                        raise _FlowRunCancelled()

                if progress_callback and total_flows > 0:
                    percent = min(int(processed / total_flows * 100), 100)
                    progress_callback(percent)

                if ndjson_fh is not None:
                    record = _build_flow_record(
                        video_name,
                        frame_idx,
                        flow,
                        curr_frame.shape[0],
                        curr_frame.shape[1],
                        quantize=quantize,
                        mag=mag,
                    )
                    line_str = json.dumps(record) + "\n"
                    if index_out is not None:
                        written_offsets[int(frame_idx)] = ndjson_byte_pos
                        mag_scale_dict = (
                            record.get("otherData", {})
                            .get("flow_mag_raw", {})
                            .get("scale", {})
                        )
                        p95_val = mag_scale_dict.get("p95")
                        if p95_val is None:
                            p95_val = mag_scale_dict.get("max")
                        if p95_val is not None:
                            try:
                                p95_f = float(p95_val)
                                if np.isfinite(p95_f) and p95_f > 0.0:
                                    written_p95_by_frame[int(frame_idx)] = p95_f
                            except (TypeError, ValueError):
                                pass
                        ndjson_byte_pos += len(line_str.encode("utf-8"))
                    ndjson_fh.write(line_str)

                prev_frame = curr_frame

            completed_cleanly = True
    except _FlowRunCancelled:
        completed_cleanly = False

    if completed_cleanly and index_out is not None and ndjson_path is not None:
        mag_vals = list(written_p95_by_frame.values())
        if len(mag_vals) >= 5:
            global_mag: Optional[float] = float(
                np.percentile(mag_vals, 95.0, method="lower")
            )
        elif mag_vals:
            global_mag = float(max(mag_vals))
        else:
            global_mag = None
        if global_mag is not None and global_mag <= 0.0:
            global_mag = None
        index_out.clear()
        index_out.update(
            {
                "path": ndjson_path if written_offsets else None,
                "offsets": written_offsets,
                "global_mag_max": global_mag,
                "bad_lines": 0,
            }
        )
    if completed_cleanly and save_csv:
        with atomic_write_file(save_csv, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "mean_dx", "mean_dy", "mean_magnitude"])
            writer.writerows(stats)
    if completed_cleanly and progress_callback and processed > 0:
        progress_callback(100)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optical flow runner")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument(
        "--backend",
        default="farneback",
        choices=list(OPTICAL_FLOW_BACKENDS),
        help="Flow backend",
    )
    p.add_argument(
        "--dis-preset",
        default=None,
        choices=list(DIS_OPTICAL_FLOW_PRESETS),
        help="OpenCV DIS optical-flow preset when --backend dis",
    )
    p.add_argument(
        "--save-video",
        default=None,
        help="Optional output MP4 path for rendered optical-flow visualization video",
    )
    p.add_argument(
        "--video-mode",
        default="blend",
        choices=["blend", "overlay", "side_by_side"],
        help="Video composition mode when --save-video is set",
    )
    p.add_argument(
        "--legend",
        action="store_true",
        default=False,
        help="Draw a corner colorwheel/HSV legend on exported video frames",
    )
    p.add_argument(
        "--torch-farneback",
        action="store_true",
        default=False,
        help="Attempt Torch Farneback before OpenCV CUDA/UMat/CPU",
    )
    p.add_argument("--csv", help="Path to save CSV of mean flow stats")
    p.add_argument(
        "--stride", type=int, default=1, help="Process every Nth frame (default 1)"
    )
    p.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Inclusive 0-based start frame index (default 0)",
    )
    p.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional inclusive 0-based end frame index (-1 for end of video)",
    )
    p.add_argument("--ndjson", help="Path to save NDJSON of per-frame flow maps")
    p.add_argument(
        "--viz",
        default="quiver",
        choices=["quiver", "hsv", "colorwheel"],
        help="Overlay visualization style",
    )
    p.add_argument(
        "--raft-model",
        default="small",
        choices=["small", "large"],
        help="RAFT model size",
    )
    p.add_argument(
        "--raft-iters",
        type=int,
        default=None,
        help="Optional number of RAFT recurrent flow updates (default: torchvision default)",
    )
    p.add_argument(
        "--opacity", type=int, default=70, help="Overlay opacity percent (0-100)"
    )
    p.add_argument("--quiver-step", type=int, default=16, help="Quiver sampling step")
    p.add_argument("--quiver-gain", type=float, default=1.0, help="Quiver arrow gain")
    p.add_argument(
        "--stable-hsv",
        dest="stable_hsv",
        action="store_true",
        help="Stabilize HSV magnitude across frames",
    )
    p.add_argument(
        "--no-stable-hsv",
        dest="stable_hsv",
        action="store_false",
        help="Disable stabilized HSV magnitude",
    )
    p.add_argument(
        "--smooth", action="store_true", help="Spatially smooth flow before saving"
    )
    p.add_argument(
        "--smooth-kernel",
        type=int,
        default=3,
        help="Gaussian kernel size when smoothing",
    )
    p.add_argument(
        "--no-quantize",
        dest="quantize",
        action="store_false",
        help="Store raw float16 instead of quantized uint16",
    )
    p.add_argument(
        "--farneback-pyr-scale",
        type=float,
        default=DEFAULT_FARNEBACK_PYR_SCALE,
        help="Farneback pyramid scale in (0, 1)",
    )
    p.add_argument(
        "--farneback-levels",
        type=int,
        default=DEFAULT_FARNEBACK_LEVELS,
        help="Farneback pyramid levels",
    )
    p.add_argument(
        "--farneback-winsize",
        type=int,
        default=DEFAULT_FARNEBACK_WINSIZE,
        help="Farneback averaging window size",
    )
    p.add_argument(
        "--farneback-iterations",
        type=int,
        default=DEFAULT_FARNEBACK_ITERATIONS,
        help="Farneback iterations per pyramid level",
    )
    p.add_argument(
        "--farneback-poly-n",
        type=int,
        default=DEFAULT_FARNEBACK_POLY_N,
        help="Farneback polynomial neighborhood size",
    )
    p.add_argument(
        "--farneback-poly-sigma",
        type=float,
        default=DEFAULT_FARNEBACK_POLY_SIGMA,
        help="Farneback Gaussian sigma for polynomial expansion",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Optional frame downscale factor in (0, 1] for faster optical flow",
    )
    p.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Optional maximum frame dimension cap before computing flow",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Optional Torch device override (e.g. 'cuda', 'mps', 'cpu')",
    )
    p.set_defaults(stable_hsv=True)
    p.set_defaults(quantize=True)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    process_video_flow(
        video_path=args.video,
        backend=args.backend,
        save_csv=args.csv,
        save_ndjson=args.ndjson,
        sample_stride=max(1, int(args.stride)),
        visualization=args.viz,
        raft_model=args.raft_model,
        opacity=int(args.opacity),
        quiver_step=int(args.quiver_step),
        quiver_gain=float(args.quiver_gain),
        stable_hsv=bool(args.stable_hsv),
        smooth=bool(args.smooth),
        smooth_kernel=int(args.smooth_kernel),
        quantize=bool(args.quantize),
        use_torch_farneback=bool(args.torch_farneback),
        farneback_pyr_scale=float(args.farneback_pyr_scale),
        farneback_levels=int(args.farneback_levels),
        farneback_winsize=int(args.farneback_winsize),
        farneback_iterations=int(args.farneback_iterations),
        farneback_poly_n=int(args.farneback_poly_n),
        farneback_poly_sigma=float(args.farneback_poly_sigma),
        scale=float(args.scale),
        max_dim=args.max_dim,
        torch_device=args.device,
        start_frame=int(args.start_frame),
        end_frame=args.end_frame,
        raft_iters=args.raft_iters,
        dis_preset=args.dis_preset,
        save_video=args.save_video,
        video_mode=args.video_mode,
        draw_legend=bool(args.legend),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
