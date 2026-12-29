"""Shared lean OpenCV/NumPy frame preprocessing, exclusion-mask, timing, and atomic video I/O helpers.

Internal consolidation module shared across ``pixel_freezing``, ``classic_bgsub``,
``spatial_qc_visuals``, and ``freezing_analyzer``. Strictly stdlib + NumPy + OpenCV
so Annolid's lean ``annolid[gui]`` profile and frozen desktop bundles never pull in
heavy ML or plotting extras.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import tempfile
from typing import Iterator, List, Optional, Sequence, Tuple, Type, Union

import cv2
import numpy as np

from annolid.core.media.timing import FrameTimestamps
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    load_exclusion_masks,
    rasterize_exclusion_masks,
)

__all__ = [
    "normalize_crop_box",
    "crop_and_downsample_frame",
    "preprocess_gray_frame",
    "resolve_effective_fps",
    "resolve_exclusion_mask",
    "compute_frame_step_dt",
    "atomic_video_writer",
]


def normalize_crop_box(
    crop_box: Optional[Sequence[int]],
    frame_hw: Tuple[int, int],
    *,
    error_cls: Type[Exception] = ValueError,
) -> Optional[Tuple[int, int, int, int]]:
    """Clamp an ``(x, y, width, height)`` crop box to valid frame bounds."""
    if crop_box is None:
        return None
    if len(crop_box) != 4:
        raise error_cls(f"crop_box must be (x, y, width, height), got {crop_box!r}.")
    h_full, w_full = int(frame_hw[0]), int(frame_hw[1])
    x, y, w, h = (int(round(float(v))) for v in crop_box)
    x = max(0, min(x, max(0, w_full - 1)))
    y = max(0, min(y, max(0, h_full - 1)))
    w = max(1, min(w, w_full - x))
    h = max(1, min(h, h_full - y))
    return (x, y, w, h)


def crop_and_downsample_frame(
    frame: np.ndarray,
    *,
    crop_box: Optional[Sequence[int]] = None,
    downsample_scale: float = 1.0,
) -> np.ndarray:
    """Apply optional clamped crop and in-memory area downsampling to a 2D/3D frame."""
    out = frame
    if crop_box is not None:
        norm = normalize_crop_box(crop_box, (int(out.shape[0]), int(out.shape[1])))
        if norm is not None:
            x, y, w, h = norm
            out = out[y : y + h, x : x + w]
    scale = float(downsample_scale)
    if 0.0 < scale < 1.0:
        nw = max(1, int(round(out.shape[1] * scale)))
        nh = max(1, int(round(out.shape[0] * scale)))
        out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def preprocess_gray_frame(
    bgr_frame: np.ndarray,
    *,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    gaussian_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(gray_uint8, blurred_float32)`` after optional crop, scale, and Gaussian blur."""
    gray = (
        cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        if bgr_frame.ndim == 3
        else bgr_frame
    )
    gray = crop_and_downsample_frame(
        gray,
        crop_box=crop_box,
        downsample_scale=downsample_scale,
    )
    blurred = gray.astype(np.float32)
    sigma = float(gaussian_sigma)
    if sigma > 0.0:
        blurred = cv2.GaussianBlur(blurred, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return gray, blurred


def resolve_effective_fps(
    cap: cv2.VideoCapture,
    *,
    fps_override: Optional[float] = None,
    timestamps: Optional[FrameTimestamps] = None,
    default_fps: float = 30.0,
) -> Tuple[float, List[str]]:
    """Resolve effective video FPS from override, hardware timestamps, or VideoCapture header."""
    warnings: List[str] = []
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_override is not None and float(fps_override) > 0.0:
        return float(fps_override), warnings
    if timestamps is not None and timestamps.effective_fps() > 0.0:
        return float(timestamps.effective_fps()), warnings
    if math.isfinite(raw_fps) and raw_fps > 0.0:
        return raw_fps, warnings
    warnings.append(
        f"Video reported invalid FPS; defaulting to {float(default_fps):.1f} FPS."
    )
    return float(default_fps), warnings


def resolve_exclusion_mask(
    processed_hw: Tuple[int, int],
    *,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    error_cls: Type[Exception] = ValueError,
) -> Optional[np.ndarray]:
    """Combine explicit boolean masks, polygon specs, and ``*_zones.json`` exclusion shapes."""
    h, w = int(processed_hw[0]), int(processed_hw[1])
    combined = np.zeros((h, w), dtype=bool)
    has_any = False

    if exclusion_mask is not None:
        raw = np.asarray(exclusion_mask, dtype=bool)
        if raw.ndim != 2:
            raise error_cls(
                f"exclusion_mask must be a 2D boolean array, got shape {raw.shape}."
            )
        if raw.shape == (h, w):
            combined |= raw
        else:
            if (
                crop_box is not None
                and raw.shape[0] >= crop_box[1] + crop_box[3]
                and raw.shape[1] >= crop_box[0] + crop_box[2]
            ):
                x, y, cw, ch = crop_box
                raw = raw[y : y + ch, x : x + cw]
            resized = cv2.resize(
                raw.astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            combined |= resized > 0
        has_any = True

    specs: List[Union[ZoneShapeSpec, Sequence[Sequence[float]]]] = []
    if exclusion_polygons:
        specs.extend(exclusion_polygons)
    if zone_file is not None:
        z_path = Path(zone_file).expanduser().resolve()
        if z_path.is_file():
            specs.extend(load_exclusion_masks(z_path))
    if specs:
        poly_mask = rasterize_exclusion_masks(
            specs,
            (h, w),
            crop_box=crop_box,
            downsample_scale=downsample_scale,
        )
        combined |= poly_mask
        has_any = True

    return combined if has_any else None


def compute_frame_step_dt(
    timestamps_s: np.ndarray,
    fps: float,
) -> np.ndarray:
    """Compute positive per-frame durations honoring variable-frame-rate timestamps."""
    dt_frame = 1.0 / max(1e-3, float(fps))
    n_frames = len(timestamps_s)
    if n_frames >= 2:
        step_dt = np.empty(n_frames, dtype=np.float64)
        step_dt[:-1] = np.maximum(np.diff(timestamps_s), 0.0)
        step_dt[-1] = step_dt[-2] if step_dt[-2] > 0.0 else dt_frame
        return np.where(step_dt > 0.0, step_dt, dt_frame)
    if n_frames == 1:
        return np.asarray([dt_frame], dtype=np.float64)
    return np.zeros(0, dtype=np.float64)


@contextmanager
def atomic_video_writer(
    output_path: Union[Path, str],
    *,
    fps: float,
    frame_size_wh: Tuple[int, int],
    fourcc: str = "mp4v",
) -> Iterator[cv2.VideoWriter]:
    """Yield an OpenCV VideoWriter backed by a sibling temp file, replacing atomically on clean exit."""
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None
    completed = False
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(dst.parent),
            prefix=f".{dst.stem}.",
            suffix=dst.suffix or ".mp4",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        writer = cv2.VideoWriter(
            str(tmp_path),
            cv2.VideoWriter_fourcc(*fourcc),
            max(1.0, float(fps)),
            (int(frame_size_wh[0]), int(frame_size_wh[1])),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to open VideoWriter for {dst}")
        yield writer
        completed = True
    finally:
        if writer is not None:
            writer.release()
        if tmp_path is not None:
            if completed:
                os.replace(tmp_path, dst)
            else:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
