"""Lean CPU/OpenCV optical-flow I/O, warping, consistency, and ROI analytics.

All helpers in this module depend strictly on NumPy and OpenCV so they work
inside lean ``annolid[gui]`` installations and frozen desktop bundles with
zero optional ML extras.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from annolid.utils.atomic_io import atomic_write_file

_FLO_MAGIC = 202021.25
_FLO_HEADER_FMT = "<fii"
_FLO_HEADER_SIZE = struct.calcsize(_FLO_HEADER_FMT)
_MAX_FLO_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap for untrusted .flo files


def _sanitize_flow_hw2(flow: np.ndarray) -> np.ndarray:
    arr = np.asarray(flow, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Expected flow with shape (H, W, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_flo(path: Union[str, Path], flow: np.ndarray) -> Path:
    """Atomically write an ``(H, W, 2)`` float32 optical flow field to Middlebury ``.flo`` format."""
    clean = _sanitize_flow_hw2(flow)
    height, width = int(clean.shape[0]), int(clean.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(
            f"Cannot write empty flow field with shape {clean.shape} to .flo"
        )
    target = Path(path)
    header = struct.pack(_FLO_HEADER_FMT, _FLO_MAGIC, width, height)
    payload = np.ascontiguousarray(clean, dtype="<f4").tobytes()
    with atomic_write_file(target, mode="wb") as fh:
        fh.write(header)
        fh.write(payload)
    return target


def read_flo(
    path: Union[str, Path],
    *,
    max_bytes: int = _MAX_FLO_BYTES,
) -> np.ndarray:
    """Read a Middlebury ``.flo`` file into a contiguous ``(H, W, 2)`` float32 array."""
    src = Path(path)
    limit = max(_FLO_HEADER_SIZE, int(max_bytes))
    with src.open("rb") as fh:
        header = fh.read(_FLO_HEADER_SIZE)
        if len(header) != _FLO_HEADER_SIZE:
            raise ValueError(f"Truncated .flo header in {src}")
        magic, width, height = struct.unpack(_FLO_HEADER_FMT, header)
        if not math.isclose(magic, _FLO_MAGIC, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError(
                f"Invalid .flo magic {magic!r} in {src} (expected {_FLO_MAGIC})"
            )
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid .flo dimensions ({width}x{height}) in {src}")
        expected_bytes = int(width) * int(height) * 2 * 4
        if expected_bytes > limit:
            raise ValueError(
                f".flo payload ({expected_bytes} bytes) exceeds max_bytes ({limit})"
            )
        raw = fh.read(expected_bytes + 1)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected .flo payload size in {src}: got {len(raw)}, expected {expected_bytes}"
        )
    arr = np.frombuffer(raw, dtype="<f4").reshape((height, width, 2))
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def warp_image_with_flow(
    image: np.ndarray,
    flow: np.ndarray,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: Any = 0,
    return_valid_mask: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Backward-warp ``image`` into frame 0 coordinates using forward flow ``F_{0->1}``.

    At each destination pixel ``(x, y)``, samples ``image(x + flow_x, y + flow_y)``
    via ``cv2.remap``. When ``return_valid_mask=True``, also returns a boolean
    ``(H, W)`` mask marking pixels whose sampling coordinate stayed inside image bounds.
    """
    if image is None:
        raise ValueError("image must be a non-None array.")
    img_arr = np.asarray(image)
    if img_arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {img_arr.shape}")
    flow_arr = _sanitize_flow_hw2(flow)
    h, w = int(flow_arr.shape[0]), int(flow_arr.shape[1])
    img_h, img_w = int(img_arr.shape[0]), int(img_arr.shape[1])

    if h == 0 or w == 0 or img_h == 0 or img_w == 0:
        empty_shape = (h, w) if img_arr.ndim == 2 else (h, w, img_arr.shape[2])
        empty_img = np.empty(empty_shape, dtype=img_arr.dtype)
        empty_valid = np.zeros((h, w), dtype=bool)
        return (empty_img, empty_valid) if return_valid_mask else empty_img

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    map_x = np.ascontiguousarray(grid_x + flow_arr[..., 0], dtype=np.float32)
    map_y = np.ascontiguousarray(grid_y + flow_arr[..., 1], dtype=np.float32)

    valid_mask = (
        (map_x >= 0.0)
        & (map_x <= float(img_w - 1))
        & (map_y >= 0.0)
        & (map_y <= float(img_h - 1))
    )

    orig_dtype = img_arr.dtype
    if orig_dtype == np.bool_:
        src = img_arr.astype(np.uint8)
        warped = cv2.remap(
            src,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=int(border_mode),
            borderValue=int(bool(border_value)),
        )
        warped = warped > 0
    elif orig_dtype in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        warped = cv2.remap(
            np.ascontiguousarray(img_arr),
            map_x,
            map_y,
            interpolation=int(interpolation),
            borderMode=int(border_mode),
            borderValue=border_value,
        )
    else:
        src_f32 = np.ascontiguousarray(img_arr, dtype=np.float32)
        warped_f32 = cv2.remap(
            src_f32,
            map_x,
            map_y,
            interpolation=int(interpolation),
            borderMode=int(border_mode),
            borderValue=border_value,
        )
        warped = (
            np.rint(warped_f32).astype(orig_dtype)
            if np.issubdtype(orig_dtype, np.integer)
            else warped_f32.astype(orig_dtype)
        )

    if return_valid_mask:
        return warped, valid_mask
    return warped


def warp_mask_with_flow(
    mask: np.ndarray,
    flow: np.ndarray,
    *,
    return_valid_mask: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Warp a binary or integer instance-ID mask with nearest-neighbor sampling."""
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
        mask_arr = mask_arr[..., 0]
    if mask_arr.ndim != 2:
        raise ValueError(f"Expected 2D mask array, got shape {mask_arr.shape}")
    return warp_image_with_flow(
        mask_arr,
        flow,
        interpolation=cv2.INTER_NEAREST,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=0,
        return_valid_mask=return_valid_mask,
    )


def compute_fb_consistency(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    *,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> Dict[str, Any]:
    """Compute forward-backward optical-flow consistency error and occlusion mask.

    Uses the standard Sundaram-Brox / Meister occlusion test:
    ``||F_fwd + warp(F_bwd, F_fwd)||^2 > alpha1 * (||F_fwd||^2 + ||warp(F_bwd)||^2) + alpha2``
    combined with out-of-frame disocclusion detection.
    """
    fwd = _sanitize_flow_hw2(flow_fwd)
    bwd = _sanitize_flow_hw2(flow_bwd)
    if fwd.shape != bwd.shape:
        raise ValueError(
            f"Forward and backward flows must have identical shape, "
            f"got {fwd.shape} vs {bwd.shape}"
        )

    a1 = max(0.0, float(alpha1))
    a2 = max(0.0, float(alpha2))
    h, w = int(fwd.shape[0]), int(fwd.shape[1])
    if h == 0 or w == 0:
        empty_f = np.empty((h, w), dtype=np.float32)
        empty_b = np.zeros((h, w), dtype=bool)
        return {
            "cycle_error": empty_f,
            "occlusion_mask": empty_b,
            "out_of_bounds_mask": empty_b.copy(),
            "valid_mask": empty_b.copy(),
            "mean_cycle_error": 0.0,
            "occluded_fraction": 0.0,
        }

    bwd_warped, in_bounds = warp_image_with_flow(
        bwd,
        fwd,
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_CONSTANT,
        border_value=0.0,
        return_valid_mask=True,
    )
    diff = fwd + bwd_warped
    diff_sq = (diff[..., 0] ** 2) + (diff[..., 1] ** 2)
    cycle_error = np.sqrt(diff_sq).astype(np.float32, copy=False)

    fwd_sq = (fwd[..., 0] ** 2) + (fwd[..., 1] ** 2)
    bwd_sq = (bwd_warped[..., 0] ** 2) + (bwd_warped[..., 1] ** 2)
    thresh_sq = a1 * (fwd_sq + bwd_sq) + a2

    out_of_bounds = ~in_bounds
    occlusion_mask = out_of_bounds | (diff_sq > thresh_sq)
    valid_mask = ~occlusion_mask

    in_bounds_err = cycle_error[in_bounds]
    mean_cycle_error = (
        float(np.mean(in_bounds_err, dtype=np.float64)) if in_bounds_err.size else 0.0
    )
    occluded_fraction = float(np.mean(occlusion_mask, dtype=np.float64))
    return {
        "cycle_error": cycle_error,
        "occlusion_mask": occlusion_mask,
        "out_of_bounds_mask": out_of_bounds,
        "valid_mask": valid_mask,
        "mean_cycle_error": mean_cycle_error,
        "occluded_fraction": occluded_fraction,
    }


def _align_binary_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
        mask_arr = mask_arr[..., 0]
    if mask_arr.ndim != 2 or mask_arr.size == 0:
        return np.zeros(target_hw, dtype=bool)

    if mask_arr.dtype == np.bool_:
        mask_bool = mask_arr
    elif np.issubdtype(mask_arr.dtype, np.floating):
        mask_bool = np.isfinite(mask_arr) & (mask_arr > 0)
    else:
        mask_bool = mask_arr > 0

    if mask_bool.shape != target_hw:
        resized = cv2.resize(
            mask_bool.astype(np.uint8),
            (int(target_hw[1]), int(target_hw[0])),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized > 0
    return mask_bool


def summarize_mask_optical_flow(
    flow: np.ndarray,
    mask: np.ndarray,
    *,
    occlusion_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute rich optical-flow summary metrics inside a binary/nonzero mask.

    Returns magnitude quantiles, mean vector ``(mean_dx, mean_dy)``,
    ``dominant_angle_deg`` in ``[0, 360)``, and ``directional_coherence``
    ``||mean(v)|| / mean(||v||)`` in ``[0, 1]`` (distinguishing directed
    locomotion from undirected jitter/grooming).
    """
    flow_arr = _sanitize_flow_hw2(flow)
    h, w = int(flow_arr.shape[0]), int(flow_arr.shape[1])
    empty_summary: Dict[str, Any] = {
        "pixel_count": 0,
        "valid_pixel_count": 0,
        "mean_magnitude": 0.0,
        "median_magnitude": 0.0,
        "p95_magnitude": 0.0,
        "max_magnitude": 0.0,
        "mean_dx": 0.0,
        "mean_dy": 0.0,
        "dominant_angle_deg": 0.0,
        "directional_coherence": 0.0,
    }
    if h == 0 or w == 0 or mask is None:
        return empty_summary

    roi = _align_binary_mask(mask, (h, w))
    pixel_count = int(np.count_nonzero(roi))
    if pixel_count == 0:
        return empty_summary

    valid = roi
    if occlusion_mask is not None:
        occ = _align_binary_mask(occlusion_mask, (h, w))
        valid = roi & (~occ)

    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        empty_summary["pixel_count"] = pixel_count
        return empty_summary

    dx = flow_arr[valid, 0].astype(np.float64, copy=False)
    dy = flow_arr[valid, 1].astype(np.float64, copy=False)
    mag = np.hypot(dx, dy)

    mean_dx = float(np.mean(dx))
    mean_dy = float(np.mean(dy))
    mean_mag = float(np.mean(mag))
    median_mag = float(np.median(mag))
    p95_mag = float(np.percentile(mag, 95.0))
    max_mag = float(np.max(mag))
    resultant = float(math.hypot(mean_dx, mean_dy))
    coherence = (
        float(np.clip(resultant / mean_mag, 0.0, 1.0)) if mean_mag > 1e-9 else 0.0
    )
    dom_angle = (
        float(math.degrees(math.atan2(mean_dy, mean_dx)) % 360.0)
        if resultant > 1e-9
        else 0.0
    )

    return {
        "pixel_count": pixel_count,
        "valid_pixel_count": valid_count,
        "mean_magnitude": mean_mag,
        "median_magnitude": median_mag,
        "p95_magnitude": p95_mag,
        "max_magnitude": max_mag,
        "mean_dx": mean_dx,
        "mean_dy": mean_dy,
        "dominant_angle_deg": dom_angle,
        "directional_coherence": coherence,
    }


def iter_flow_ndjson(
    path: Union[str, Path],
    *,
    frame_indices: Optional[Sequence[int]] = None,
) -> Iterator[Tuple[int, np.ndarray]]:
    """Stream decoded ``(frame_index, flow_hw2)`` pairs from a ``flow_runner`` NDJSON file."""
    from annolid.motion.flow_runner import decode_flow_record

    src = Path(path)
    wanted = {int(idx) for idx in frame_indices} if frame_indices is not None else None
    if wanted is not None and not wanted:
        return

    with src.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            if not isinstance(record, Mapping):
                continue
            raw_idx = record.get("frame_index")
            try:
                frame_idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if wanted is not None and frame_idx not in wanted:
                continue
            flow = decode_flow_record(record)
            if flow is None:
                continue
            yield frame_idx, flow


def compute_mask_motion_from_flow_ndjson(
    ndjson_path: Union[str, Path],
    masks_by_frame: Mapping[int, Mapping[str, np.ndarray]],
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Extract per-instance optical-flow summaries from a precomputed ``flow.ndjson``.

    Avoids recomputing dense optical flow from video when a cached flow sidecar
    already exists.
    """
    target_frames = sorted(int(k) for k in masks_by_frame.keys())
    results: Dict[int, Dict[str, Dict[str, Any]]] = {}
    if not target_frames:
        return results

    for frame_idx, flow in iter_flow_ndjson(ndjson_path, frame_indices=target_frames):
        frame_masks = masks_by_frame.get(frame_idx) or {}
        per_instance: Dict[str, Dict[str, Any]] = {}
        for inst_name, mask in frame_masks.items():
            per_instance[str(inst_name)] = summarize_mask_optical_flow(flow, mask)
        results[frame_idx] = per_instance
    return results
