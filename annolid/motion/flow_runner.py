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
import csv
import gzip
import io
import json
import os
from pathlib import Path
import tempfile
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
    compute_optical_flow_field,
    resolve_optical_flow_backend_flags,
)
from annolid.utils import draw

DEFAULT_FLOW_GZIP_COMPRESSLEVEL = 3
_PERCENTILE_MAX_SAMPLES = 65536
_MIN_STABLE_MAG_SCALE = 1e-3
_MAX_DECOMPRESSED_COMPONENT_BYTES = 128 * 1024 * 1024  # 128 MiB cap per component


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
    dx = flow_f32[..., 0]
    dy = flow_f32[..., 1]
    h, w = dx.shape[:2]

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
    np.multiply(ang_work, 0.5, out=ang_work)
    np.clip(ang_work, 0.0, 179.0, out=ang_work)
    hsv[..., 0] = ang_work

    sat = (
        mag_arr.copy()
        if np.isfinite(mag_arr).all()
        else np.nan_to_num(mag_arr, nan=0.0, posinf=max_mag, neginf=0.0)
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
) -> np.ndarray:
    """Render a quiver, HSV, or Middlebury colorwheel overlay for `flow`."""
    viz = str(visualization or "").strip().lower()
    if viz == "hsv":
        rgb = flow_to_color(flow, max_mag=max_mag, mag=mag, ang_deg=ang_deg)
        if not as_rgba:
            return rgb
        mag_for_alpha = (
            mag
            if mag is not None or not fade_static
            else np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32, copy=False)
        )
        return _rgb_to_rgba_overlay(
            rgb,
            opacity=opacity,
            mag=mag_for_alpha,
            max_mag=max_mag,
            fade_static=fade_static,
        )
    if viz == "colorwheel":
        rgb = flow_to_colorwheel(flow, max_mag=max_mag, mag=mag)
        if not as_rgba:
            return rgb
        mag_for_alpha = (
            mag
            if mag is not None or not fade_static
            else np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32, copy=False)
        )
        return _rgb_to_rgba_overlay(
            rgb,
            opacity=opacity,
            mag=mag_for_alpha,
            max_mag=max_mag,
            fade_static=fade_static,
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
    dx = flow[..., 0]
    dy = flow[..., 1]
    mag_arr = np.hypot(dx, dy) if mag is None else mag
    mean_dx = float(np.mean(dx, dtype=np.float64))
    mean_dy = float(np.mean(dy, dtype=np.float64))
    mean_mag = float(np.mean(mag_arr, dtype=np.float64))
    return mean_dx, mean_dy, mean_mag


def encode_flow_array(
    arr: np.ndarray,
    quantize: bool = True,
    *,
    compresslevel: int = DEFAULT_FLOW_GZIP_COMPRESSLEVEL,
) -> dict:
    """Encode a 2D float array with gzip + base64 (uint16 quantized or raw float16)."""
    data = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    d_min = float(data.min()) if data.size else 0.0
    d_max = float(data.max()) if data.size else 0.0
    scale = {"min": d_min, "max": d_max}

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
        arr16 = np.ascontiguousarray(data, dtype=np.float16)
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
) -> Optional[np.ndarray]:
    """Decode one encoded flow component (compressed base64 or legacy values list)."""
    if not comp or not isinstance(comp, Mapping):
        return None
    target_h = int(height)
    target_w = int(width)
    if target_h <= 0 or target_w <= 0:
        return None

    dtype_name = str(comp.get("dtype") or "uint16").lower()
    if dtype_name == "float16":
        np_dtype = np.float16
    elif dtype_name == "float32":
        np_dtype = np.float32
    else:
        dtype_name = "uint16"
        np_dtype = np.uint16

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
            return None
    else:
        if values is None:
            return None
        try:
            arr = np.asarray(values, dtype=np_dtype)
        except Exception:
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
            out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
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
        dx = decode_flow_component(dx_comp, height, width)
        dy = decode_flow_component(dy_comp, height, width)
        if dx is None or dy is None:
            return None
        return np.stack((dx, dy), axis=-1).astype(np.float32, copy=False)
    except Exception:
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
                mag_f32, quantize=quantize, compresslevel=compresslevel
            ),
        },
        "frame_index": int(frame_index),
        "video_name": video_name,
    }


def _append_flow_ndjson(ndjson_path: Path, record: dict) -> None:
    ndjson_path.parent.mkdir(parents=True, exist_ok=True)
    with ndjson_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record))
        fh.write("\n")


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
) -> None:
    """
    Compute optical flow for a video and optionally stream overlays/metrics.

    Args:
        video_path: input video file path.
        backend: 'farneback' (default), 'farneback_torch', or 'raft'.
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
    """
    sample_stride = max(1, int(sample_stride))
    start_idx = max(0, int(start_frame))
    req_end_idx: Optional[int] = (
        int(end_frame) if (end_frame is not None and int(end_frame) >= 0) else None
    )
    use_raft_backend, use_torch = resolve_optical_flow_backend_flags(
        backend,
        use_torch_farneback=use_torch_farneback,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    stats: List[Tuple[int, float, float, float]] = []
    ndjson_path = Path(save_ndjson) if save_ndjson else None
    ndjson_tmp_path: Optional[Path] = None
    ndjson_fh = None
    completed_cleanly = False
    cancelled = False
    processed = 0

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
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

        if ndjson_path is not None:
            ndjson_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_fh = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(ndjson_path.parent),
                prefix=f".{ndjson_path.name}.",
                suffix=".tmp",
                delete=False,
            )
            ndjson_tmp_path = Path(tmp_fh.name)
            ndjson_fh = tmp_fh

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

        while ret and prev_frame is not None:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            if effective_end_idx is not None and frame_idx >= effective_end_idx:
                break

            ret, curr_frame = cap.read()
            frame_idx += 1
            if not ret or curr_frame is None:
                break
            if effective_end_idx is not None and frame_idx > effective_end_idx:
                break
            if (frame_idx - start_idx) % sample_stride != 0:
                prev_frame = curr_frame
                continue

            flow = compute_optical_flow_field(
                prev_frame,
                curr_frame,
                scale=scale,
                max_dim=max_dim,
                use_raft=use_raft_backend,
                raft_model=raft_model,
                use_torch_farneback=use_torch,
                torch_device=torch_device,
                farneback_pyr_scale=farneback_pyr_scale,
                farneback_levels=farneback_levels,
                farneback_winsize=farneback_winsize,
                farneback_iterations=farneback_iterations,
                farneback_poly_n=farneback_poly_n,
                farneback_poly_sigma=farneback_poly_sigma,
            )

            if smooth and smooth_k > 1:
                flow[..., 0] = cv2.GaussianBlur(flow[..., 0], (smooth_k, smooth_k), 0)
                flow[..., 1] = cv2.GaussianBlur(flow[..., 1], (smooth_k, smooth_k), 0)

            # Compute polar magnitude/angle once and reuse across stats, preview, and NDJSON export.
            ang_deg: Optional[np.ndarray] = None
            if preview_callback is not None and viz_mode == "hsv":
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

            if preview_callback is not None:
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
                    as_rgba=bool(preview_as_rgba),
                    fade_static=bool(fade_static),
                )
                preview_callback(
                    {
                        "overlay": overlay_out,
                        "frame_index": frame_idx,
                        "mean_flow": {
                            "dx": mean_dx,
                            "dy": mean_dy,
                            "magnitude": mean_mag,
                        },
                    }
                )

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
                ndjson_fh.write(json.dumps(record))
                ndjson_fh.write("\n")

            prev_frame = curr_frame

        completed_cleanly = not cancelled
    finally:
        cap.release()
        if ndjson_fh is not None:
            if completed_cleanly:
                ndjson_fh.flush()
                try:
                    os.fsync(ndjson_fh.fileno())
                except OSError:
                    pass
            ndjson_fh.close()
        if ndjson_tmp_path is not None:
            if completed_cleanly and ndjson_path is not None:
                os.replace(ndjson_tmp_path, ndjson_path)
            else:
                try:
                    ndjson_tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if completed_cleanly and save_csv:
        csv_path = Path(save_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=str(csv_path.parent),
                prefix=f".{csv_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                csv_tmp_path = Path(f.name)
                writer = csv.writer(f)
                writer.writerow(["frame", "mean_dx", "mean_dy", "mean_magnitude"])
                writer.writerows(stats)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(csv_tmp_path, csv_path)
            csv_tmp_path = None
        finally:
            if csv_tmp_path is not None:
                try:
                    csv_tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
    if completed_cleanly and progress_callback and processed > 0:
        progress_callback(100)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optical flow runner")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument(
        "--backend",
        default="farneback",
        choices=["farneback", "farneback_torch", "raft"],
        help="Flow backend",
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
    )


if __name__ == "__main__":  # pragma: no cover
    main()
