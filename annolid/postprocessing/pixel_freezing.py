"""Mask-free pixel-change freezing analysis, empty-chamber noise calibration, and visual QA.

Provides a lightweight, CPU-only fear-conditioning freezing pipeline using frame-to-frame
grayscale pixel differences with empirical noise-floor calibration, exclusion masking,
multi-arena support, named experimental epochs, and stacked raw/binary-mask QA verification.

Designed for Annolid's lean ``annolid[gui]`` profile and frozen desktop bundles:
requires zero PyTorch, SciPy, Matplotlib, or eager Pandas imports.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import html
import io
import math
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import cv2
import numpy as np

from annolid.core.media.timing import (
    FrameTimestamps,
    load_frame_timestamps_csv,
)
from annolid.domain.epochs import (
    EpochSpec,
    parse_epoch_specs,
    resolve_epoch_bounds,
)
from annolid.postprocessing._video_frame_ops import (
    atomic_video_writer,
    compute_frame_step_dt,
    normalize_crop_box,
    preprocess_gray_frame,
    resolve_effective_fps,
    resolve_exclusion_mask,
)
from annolid.postprocessing.zone_schema import ZoneShapeSpec
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

if TYPE_CHECKING:
    from annolid.postprocessing.multi_arena import ArenaROISpec

__all__ = [
    "PixelFreezingError",
    "NoiseFloorCalibration",
    "PixelFreezingConfig",
    "PixelFreezingBout",
    "PixelFreezingResult",
    "MultiArenaFreezingResult",
    "calibrate_motion_noise_floor",
    "score_freezing_from_motion",
    "measure_pixel_motion_and_freezing",
    "measure_multi_arena_pixel_freezing",
    "summarize_pixel_freezing_by_epochs",
    "render_noise_floor_histogram_svg",
    "render_freezing_trace_svg",
    "render_freezing_qa_frame",
    "export_freezing_qa_video",
    "write_pixel_freezing_bundle",
]


class PixelFreezingError(ValueError):
    """Raised when pixel-change freezing inputs or parameters are invalid."""


def _normalize_crop_box(
    crop_box: Optional[Sequence[int]],
    frame_shape_hw: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    return normalize_crop_box(crop_box, frame_shape_hw, error_cls=PixelFreezingError)


def _preprocess_gray_frame(
    bgr_frame: np.ndarray,
    *,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    gaussian_sigma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(gray_uint8, blurred_float32)`` after optional crop and downsampling."""
    return preprocess_gray_frame(
        bgr_frame,
        crop_box=crop_box,
        downsample_scale=downsample_scale,
        gaussian_sigma=gaussian_sigma,
    )


def _resolve_exclusion_mask_for_processed_frame(
    processed_hw: Tuple[int, int],
    *,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
) -> Optional[np.ndarray]:
    return resolve_exclusion_mask(
        processed_hw,
        exclusion_mask=exclusion_mask,
        exclusion_polygons=exclusion_polygons,
        zone_file=zone_file,
        crop_box=crop_box,
        downsample_scale=downsample_scale,
        error_cls=PixelFreezingError,
    )


@dataclass(frozen=True)
class NoiseFloorCalibration:
    """Empirical frame-to-frame camera noise distribution from an empty-chamber clip."""

    video_path: str
    frames_sampled: int
    sample_pixels: int
    gaussian_sigma: float
    downsample_scale: float
    crop_box: Optional[Tuple[int, int, int, int]]
    mean_diff: float
    std_diff: float
    p95: float
    p99: float
    p99_99: float
    percentile: float
    cutoff_multiplier: float
    recommended_motion_cutoff: float
    histogram_edges: Tuple[float, ...]
    histogram_counts: Tuple[int, ...]
    warnings: Tuple[str, ...] = ()
    p99_9: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "pixel_freezing_noise_calibration/v1",
            "video_path": self.video_path,
            "frames_sampled": int(self.frames_sampled),
            "sample_pixels": int(self.sample_pixels),
            "gaussian_sigma": round(float(self.gaussian_sigma), 4),
            "downsample_scale": round(float(self.downsample_scale), 4),
            "crop_box": list(self.crop_box) if self.crop_box is not None else None,
            "mean_diff": round(float(self.mean_diff), 6),
            "std_diff": round(float(self.std_diff), 6),
            "p95": round(float(self.p95), 6),
            "p99": round(float(self.p99), 6),
            "p99_9": round(float(self.p99_9), 6),
            "p99_99": round(float(self.p99_99), 6),
            "percentile": round(float(self.percentile), 4),
            "cutoff_multiplier": round(float(self.cutoff_multiplier), 4),
            "recommended_motion_cutoff": round(
                float(self.recommended_motion_cutoff), 4
            ),
            "histogram_edges": [round(float(v), 4) for v in self.histogram_edges],
            "histogram_counts": [int(v) for v in self.histogram_counts],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PixelFreezingConfig:
    """Parameters governing mask-free pixel-change motion and freezing detection."""

    motion_cutoff: float = 10.0
    freeze_threshold: float = 200.0
    threshold_mode: str = "pixels"  # "pixels" or "fraction"
    min_duration_s: Optional[float] = 1.0
    min_duration_frames: Optional[int] = None
    max_gap_frames: int = 0
    gaussian_sigma: float = 1.0
    downsample_scale: float = 1.0
    crop_box: Optional[Tuple[int, int, int, int]] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    subject_name: str = "Subject"
    fps_override: Optional[float] = None
    check_decode_preflight: bool = False

    def __post_init__(self) -> None:
        mc = float(self.motion_cutoff)
        ft = float(self.freeze_threshold)
        sigma = float(self.gaussian_sigma)
        scale = float(self.downsample_scale)
        mode = str(self.threshold_mode or "pixels").strip().lower()
        if not math.isfinite(mc) or mc < 0.0:
            raise PixelFreezingError(
                f"motion_cutoff must be >= 0, got {self.motion_cutoff}"
            )
        if not math.isfinite(ft) or ft < 0.0:
            raise PixelFreezingError(
                f"freeze_threshold must be >= 0, got {self.freeze_threshold}"
            )
        if mode not in {"pixels", "fraction"}:
            raise PixelFreezingError(
                f"threshold_mode must be 'pixels' or 'fraction', got {self.threshold_mode!r}"
            )
        if mode == "fraction" and ft > 1.0:
            raise PixelFreezingError(
                f"freeze_threshold in 'fraction' mode must be in [0, 1], got {ft}"
            )
        if not math.isfinite(sigma) or sigma < 0.0:
            raise PixelFreezingError(f"gaussian_sigma must be >= 0, got {sigma}")
        if not math.isfinite(scale) or scale <= 0.0 or scale > 1.0:
            raise PixelFreezingError(f"downsample_scale must be in (0, 1], got {scale}")
        if int(self.start_frame) < 0:
            raise PixelFreezingError(
                f"start_frame must be >= 0, got {self.start_frame}"
            )
        if self.end_frame is not None and int(self.end_frame) <= int(self.start_frame):
            raise PixelFreezingError(
                f"end_frame ({self.end_frame}) must be > start_frame ({self.start_frame})"
            )
        if int(self.max_gap_frames) < 0:
            raise PixelFreezingError(
                f"max_gap_frames must be >= 0, got {self.max_gap_frames}"
            )
        object.__setattr__(self, "motion_cutoff", mc)
        object.__setattr__(self, "freeze_threshold", ft)
        object.__setattr__(self, "threshold_mode", mode)
        object.__setattr__(self, "gaussian_sigma", sigma)
        object.__setattr__(self, "downsample_scale", scale)

    def resolve_min_duration_frames(self, fps: float) -> int:
        if self.min_duration_frames is not None:
            return max(1, int(self.min_duration_frames))
        if self.min_duration_s is not None and float(self.min_duration_s) > 0.0:
            return max(
                1, int(round(float(self.min_duration_s) * max(1e-3, float(fps))))
            )
        return 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "motion_cutoff": self.motion_cutoff,
            "freeze_threshold": self.freeze_threshold,
            "threshold_mode": self.threshold_mode,
            "min_duration_s": self.min_duration_s,
            "min_duration_frames": self.min_duration_frames,
            "max_gap_frames": int(self.max_gap_frames),
            "gaussian_sigma": self.gaussian_sigma,
            "downsample_scale": self.downsample_scale,
            "crop_box": list(self.crop_box) if self.crop_box is not None else None,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame) if self.end_frame is not None else None,
            "subject_name": self.subject_name,
            "fps_override": self.fps_override,
        }


@dataclass(frozen=True)
class PixelFreezingBout:
    """Single contiguous freezing bout detected from pixel-change motion."""

    bout_index: int
    start_frame: int
    end_frame: int
    frame_count: int
    start_s: float
    end_s: float
    duration_s: float
    mean_changed_pixels: float
    peak_changed_pixels: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bout_index": int(self.bout_index),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "frame_count": int(self.frame_count),
            "start_s": round(float(self.start_s), 6),
            "end_s": round(float(self.end_s), 6),
            "duration_s": round(float(self.duration_s), 6),
            "mean_changed_pixels": round(float(self.mean_changed_pixels), 4),
            "peak_changed_pixels": round(float(self.peak_changed_pixels), 4),
        }


@dataclass(frozen=True)
class PixelFreezingResult:
    """Complete frame-level and bout-level output from pixel-change freezing analysis."""

    video_path: str
    subject_name: str
    fps: float
    processed_shape_hw: Tuple[int, int]
    active_pixel_count: int
    excluded_pixel_count: int
    crop_box: Optional[Tuple[int, int, int, int]]
    config: PixelFreezingConfig
    min_duration_frames_resolved: int
    frame_indices: np.ndarray
    timestamps_s: np.ndarray
    changed_pixels: np.ndarray
    changed_fraction: np.ndarray
    is_freezing: np.ndarray
    bouts: Tuple[PixelFreezingBout, ...]
    freezing_percent: float
    freezing_seconds: float
    total_duration_s: float
    mean_changed_pixels: float
    epoch_summaries: Tuple[Dict[str, Any], ...] = ()
    warnings: Tuple[str, ...] = ()

    @property
    def frame_count(self) -> int:
        return int(len(self.frame_indices))

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "schema": "pixel_freezing_summary/v1",
            "video_path": self.video_path,
            "subject_name": self.subject_name,
            "fps": round(float(self.fps), 4),
            "frame_count": self.frame_count,
            "processed_height": int(self.processed_shape_hw[0]),
            "processed_width": int(self.processed_shape_hw[1]),
            "active_pixel_count": int(self.active_pixel_count),
            "excluded_pixel_count": int(self.excluded_pixel_count),
            "crop_box": list(self.crop_box) if self.crop_box is not None else None,
            "min_duration_frames_resolved": int(self.min_duration_frames_resolved),
            "freezing_percent": round(float(self.freezing_percent), 4),
            "freezing_seconds": round(float(self.freezing_seconds), 4),
            "total_duration_s": round(float(self.total_duration_s), 4),
            "freezing_bout_count": len(self.bouts),
            "mean_changed_pixels": round(float(self.mean_changed_pixels), 4),
            "config": self.config.to_dict(),
            "bouts": [b.to_dict() for b in self.bouts],
            "epoch_summaries": list(self.epoch_summaries),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class MultiArenaFreezingResult:
    """Single-pass pixel-change freezing results across multiple virtual arenas/chambers."""

    video_path: str
    fps: float
    arenas: Tuple[ArenaROISpec, ...]
    results_by_arena: Dict[str, PixelFreezingResult]
    warnings: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "schema": "multi_arena_pixel_freezing/v1",
            "video_path": self.video_path,
            "fps": round(float(self.fps), 4),
            "arena_count": len(self.arenas),
            "arenas": [a.to_dict() for a in self.arenas],
            "results": {
                name: res.to_summary_dict()
                for name, res in self.results_by_arena.items()
            },
            "warnings": list(self.warnings),
        }


def calibrate_motion_noise_floor(
    video_path: Union[Path, str],
    *,
    num_frames: int = 100,
    sample_pixels: int = 10000,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    gaussian_sigma: float = 1.0,
    crop_box: Optional[Sequence[int]] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
    downsample_scale: float = 1.0,
    percentile: float = 99.99,
    cutoff_multiplier: float = 2.0,
    seed: int = 0,
) -> NoiseFloorCalibration:
    """Estimate camera/codec grayscale noise floor from an empty chamber or baseline segment.

    Samples pixel-wise frame-to-frame absolute grayscale differences after optional
    cropping, downsampling, exclusion masking, and Gaussian smoothing, then recommends
    ``motion_cutoff = cutoff_multiplier * percentile(diffs, percentile)``.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Calibration video not found: {src}")
    if int(num_frames) < 2:
        raise PixelFreezingError("num_frames must be >= 2 for noise calibration.")
    if not (0.0 < float(percentile) <= 100.0):
        raise PixelFreezingError(f"percentile must be in (0, 100], got {percentile}")
    if not math.isfinite(float(cutoff_multiplier)) or float(cutoff_multiplier) <= 0.0:
        raise PixelFreezingError(
            f"cutoff_multiplier must be positive, got {cutoff_multiplier}"
        )

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open calibration video: {src}")

    warnings: List[str] = []
    try:
        total_reported = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        start_idx = max(0, int(start_frame))
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        ret, first_bgr = cap.read()
        if not ret or first_bgr is None:
            raise PixelFreezingError(
                f"Could not read calibration frame {start_idx} from {src}."
            )

        norm_crop = _normalize_crop_box(crop_box, first_bgr.shape[:2])
        _, prev_blur = _preprocess_gray_frame(
            first_bgr,
            crop_box=norm_crop,
            downsample_scale=downsample_scale,
            gaussian_sigma=gaussian_sigma,
        )
        excl = _resolve_exclusion_mask_for_processed_frame(
            prev_blur.shape[:2],
            exclusion_mask=exclusion_mask,
            exclusion_polygons=exclusion_polygons,
            zone_file=zone_file,
            crop_box=norm_crop,
            downsample_scale=downsample_scale,
        )

        if excl is not None:
            valid_ys, valid_xs = np.nonzero(~excl)
        else:
            h, w = prev_blur.shape[:2]
            grid_y, grid_x = np.indices((h, w))
            valid_ys, valid_xs = grid_y.ravel(), grid_x.ravel()

        if len(valid_ys) == 0:
            raise PixelFreezingError(
                "All pixels in calibration ROI were excluded by exclusion_mask."
            )

        rng = np.random.default_rng(int(seed))
        n_pix = min(max(1, int(sample_pixels)), int(len(valid_ys)))
        replace = n_pix > len(valid_ys)
        chosen = rng.choice(len(valid_ys), size=n_pix, replace=replace)
        ys_sample = valid_ys[chosen]
        xs_sample = valid_xs[chosen]

        max_steps = int(num_frames) - 1
        if end_frame is not None:
            max_steps = min(max_steps, max(0, int(end_frame) - start_idx - 1))
        elif total_reported > 0:
            max_steps = min(max_steps, max(0, total_reported - start_idx - 1))

        diffs_list: List[np.ndarray] = []
        for _ in range(max(0, max_steps)):
            ok, cur_bgr = cap.read()
            if not ok or cur_bgr is None:
                break
            _, cur_blur = _preprocess_gray_frame(
                cur_bgr,
                crop_box=norm_crop,
                downsample_scale=downsample_scale,
                gaussian_sigma=gaussian_sigma,
            )
            frame_diff = np.abs(
                cur_blur[ys_sample, xs_sample] - prev_blur[ys_sample, xs_sample]
            )
            diffs_list.append(frame_diff)
            prev_blur = cur_blur
    finally:
        cap.release()

    if not diffs_list:
        raise PixelFreezingError(
            f"Calibration video {src} had fewer than 2 readable frames from frame {start_idx}."
        )

    all_diffs = np.concatenate(diffs_list).astype(np.float64, copy=False)
    frames_sampled = len(diffs_list) + 1
    if frames_sampled < int(num_frames):
        warnings.append(
            f"Requested {num_frames} calibration frames but only {frames_sampled} were readable."
        )

    p95 = float(np.percentile(all_diffs, 95.0))
    p99 = float(np.percentile(all_diffs, 99.0))
    p99_9 = float(np.percentile(all_diffs, 99.9))
    p_target = float(np.percentile(all_diffs, float(percentile)))
    p99_99 = float(np.percentile(all_diffs, 99.99))
    recommended = max(0.5, float(cutoff_multiplier) * p_target)

    if recommended > 40.0 or p99_99 > 20.0:
        warnings.append(
            f"Calibration clip shows elevated pixel motion (p99.99={p99_99:.2f}, "
            f"recommended cutoff={recommended:.2f}); verify the segment is an empty "
            "static chamber without hands, moving animals, camera drift, or burned-in "
            "timestamps/LEDs (or mask them with exclusion_mask)."
        )
    elif p99_99 > 5.0 and p99_99 > 15.0 * max(1.0, p99):
        warnings.append(
            f"Localized high-tail flicker detected in calibration clip "
            f"(p99={p99:.2f} vs p99.99={p99_99:.2f}); check for a blinking cue LED or "
            "timestamp overlay and mask it with exclusion_mask."
        )

    max_bin = max(30.0, math.ceil(recommended * 1.5))
    bin_edges = np.linspace(0.0, max_bin, 31)
    hist_counts, hist_edges = np.histogram(all_diffs, bins=bin_edges)

    return NoiseFloorCalibration(
        video_path=str(src),
        frames_sampled=frames_sampled,
        sample_pixels=int(n_pix),
        gaussian_sigma=float(gaussian_sigma),
        downsample_scale=float(downsample_scale),
        crop_box=norm_crop,
        mean_diff=float(np.mean(all_diffs)),
        std_diff=float(np.std(all_diffs)),
        p95=p95,
        p99=p99,
        p99_99=p99_99,
        percentile=float(percentile),
        cutoff_multiplier=float(cutoff_multiplier),
        recommended_motion_cutoff=recommended,
        histogram_edges=tuple(float(v) for v in hist_edges.tolist()),
        histogram_counts=tuple(int(v) for v in hist_counts.tolist()),
        warnings=tuple(warnings),
        p99_9=p99_9,
    )


def score_freezing_from_motion(
    motion_values: Sequence[float] | np.ndarray,
    freeze_threshold: float,
    min_duration_frames: int = 1,
    *,
    max_gap_frames: int = 0,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Classify per-frame freezing and extract inclusive ``(start_idx, end_idx)`` bouts.

    A run of frames with ``motion < freeze_threshold`` qualifies as a freezing bout
    when its length is ``>= min_duration_frames``. All frames of a qualifying bout
    (including the leading ``min_duration_frames - 1`` frames) are marked ``True``.
    Optionally bridges brief above-threshold interruptions of length ``<= max_gap_frames``
    that are flanked on both sides by below-threshold frames.
    """
    arr = np.asarray(motion_values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=bool), []

    thr = float(freeze_threshold)
    min_dur = max(1, int(min_duration_frames))
    max_gap = max(0, int(max_gap_frames))

    below = np.isfinite(arr) & (arr >= 0.0) & (arr < thr)

    if max_gap > 0 and np.any(below):
        # Bridge short False runs strictly between True runs
        padded = np.concatenate(([False], below, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1
        for idx in range(len(starts) - 1):
            gap_len = int(starts[idx + 1]) - int(ends[idx]) - 1
            if 0 < gap_len <= max_gap:
                below[int(ends[idx]) + 1 : int(starts[idx + 1])] = True

    padded = np.concatenate(([False], below, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1

    is_freezing = np.zeros(n, dtype=bool)
    bouts: List[Tuple[int, int]] = []
    for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
        if (e_idx - s_idx + 1) >= min_dur:
            is_freezing[s_idx : e_idx + 1] = True
            bouts.append((int(s_idx), int(e_idx)))
    return is_freezing, bouts


def _build_freezing_result(
    *,
    video_path: str,
    subject_name: str,
    fps: float,
    processed_hw: Tuple[int, int],
    active_pixel_count: int,
    excluded_pixel_count: int,
    crop_box: Optional[Tuple[int, int, int, int]],
    config: PixelFreezingConfig,
    frame_indices: np.ndarray,
    timestamps_s: np.ndarray,
    changed_pixels: np.ndarray,
    epochs: Optional[Sequence[Any]] = None,
    timestamps_obj: Optional[FrameTimestamps] = None,
    warnings: Sequence[str] = (),
) -> PixelFreezingResult:
    denom = max(1, int(active_pixel_count))
    changed_fraction = changed_pixels.astype(np.float64) / float(denom)
    signal = changed_fraction if config.threshold_mode == "fraction" else changed_pixels
    min_dur_frames = config.resolve_min_duration_frames(fps)

    # Frame 0 of the analyzed segment has no predecessor frame (changed_pixels[0] == 0).
    # Avoid spuriously counting frame 0 as freezing when a clip has < 2 frames or is active.
    out_warnings = list(warnings)
    if len(signal) < 2:
        if len(signal) == 1:
            out_warnings.append(
                "Only 1 frame was readable; at least 2 frames are required to measure pixel-change freezing."
            )
        is_freezing = np.zeros(len(signal), dtype=bool)
        raw_bouts: List[Tuple[int, int]] = []
    else:
        score_signal = signal.copy()
        score_signal[0] = score_signal[1]
        is_freezing, raw_bouts = score_freezing_from_motion(
            score_signal,
            config.freeze_threshold,
            min_duration_frames=min_dur_frames,
            max_gap_frames=config.max_gap_frames,
        )

    n_frames = len(frame_indices)
    step_dt = compute_frame_step_dt(timestamps_s, fps)

    bouts: List[PixelFreezingBout] = []
    for b_idx, (s_pos, e_pos) in enumerate(raw_bouts, start=1):
        sf = int(frame_indices[s_pos])
        ef = int(frame_indices[e_pos])
        s_t = float(timestamps_s[s_pos])
        e_t = float(timestamps_s[e_pos]) + float(step_dt[e_pos])
        bout_motion = changed_pixels[s_pos : e_pos + 1]
        bouts.append(
            PixelFreezingBout(
                bout_index=b_idx,
                start_frame=sf,
                end_frame=ef,
                frame_count=int(e_pos - s_pos + 1),
                start_s=s_t,
                end_s=e_t,
                duration_s=max(0.0, float(np.sum(step_dt[s_pos : e_pos + 1]))),
                mean_changed_pixels=float(np.mean(bout_motion))
                if len(bout_motion)
                else 0.0,
                peak_changed_pixels=float(np.max(bout_motion))
                if len(bout_motion)
                else 0.0,
            )
        )

    if n_frames > 0:
        total_dur_s = float(np.sum(step_dt))
        freeze_s = float(np.sum(step_dt[is_freezing]))
        freeze_pct = (
            (freeze_s / total_dur_s * 100.0)
            if total_dur_s > 0.0
            else (float(np.mean(is_freezing)) * 100.0)
        )
        mean_motion = float(np.mean(changed_pixels))
    else:
        freeze_pct = 0.0
        total_dur_s = 0.0
        freeze_s = 0.0
        mean_motion = 0.0

    prelim = PixelFreezingResult(
        video_path=video_path,
        subject_name=subject_name,
        fps=float(fps),
        processed_shape_hw=processed_hw,
        active_pixel_count=int(active_pixel_count),
        excluded_pixel_count=int(excluded_pixel_count),
        crop_box=crop_box,
        config=config,
        min_duration_frames_resolved=min_dur_frames,
        frame_indices=frame_indices,
        timestamps_s=timestamps_s,
        changed_pixels=changed_pixels,
        changed_fraction=changed_fraction,
        is_freezing=is_freezing,
        bouts=tuple(bouts),
        freezing_percent=freeze_pct,
        freezing_seconds=freeze_s,
        total_duration_s=total_dur_s,
        mean_changed_pixels=mean_motion,
        epoch_summaries=(),
        warnings=tuple(out_warnings),
    )

    if epochs:
        ep_rows = summarize_pixel_freezing_by_epochs(
            prelim,
            epochs,
            timestamps=timestamps_obj,
        )
        return PixelFreezingResult(
            video_path=prelim.video_path,
            subject_name=prelim.subject_name,
            fps=prelim.fps,
            processed_shape_hw=prelim.processed_shape_hw,
            active_pixel_count=prelim.active_pixel_count,
            excluded_pixel_count=prelim.excluded_pixel_count,
            crop_box=prelim.crop_box,
            config=prelim.config,
            min_duration_frames_resolved=prelim.min_duration_frames_resolved,
            frame_indices=prelim.frame_indices,
            timestamps_s=prelim.timestamps_s,
            changed_pixels=prelim.changed_pixels,
            changed_fraction=prelim.changed_fraction,
            is_freezing=prelim.is_freezing,
            bouts=prelim.bouts,
            freezing_percent=prelim.freezing_percent,
            freezing_seconds=prelim.freezing_seconds,
            total_duration_s=prelim.total_duration_s,
            mean_changed_pixels=prelim.mean_changed_pixels,
            epoch_summaries=tuple(ep_rows),
            warnings=prelim.warnings,
        )
    return prelim


def measure_pixel_motion_and_freezing(
    video_path: Union[Path, str],
    config: Optional[PixelFreezingConfig] = None,
    *,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
    timestamps: Optional[Union[FrameTimestamps, Path, str]] = None,
    epochs: Optional[Sequence[Any]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> PixelFreezingResult:
    """Run mask-free frame-to-frame pixel-change motion and freezing detection on a video."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    cfg = config if config is not None else PixelFreezingConfig()

    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None:
        ts_obj = load_frame_timestamps_csv(timestamps)

    warnings: List[str] = []
    if cfg.check_decode_preflight:
        from annolid.core.media.timing import check_video_decode_readability

        preflight = check_video_decode_readability(src)
        if not preflight.ok:
            warnings.extend(preflight.warnings)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file: {src}")

    try:
        eff_fps, fps_warnings = resolve_effective_fps(
            cap,
            fps_override=cfg.fps_override,
            timestamps=ts_obj,
        )
        warnings.extend(fps_warnings)

        total_reported = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        start_idx = max(0, int(cfg.start_frame))
        end_limit = int(cfg.end_frame) if cfg.end_frame is not None else None
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        ret, first_bgr = cap.read()
        if not ret or first_bgr is None:
            raise PixelFreezingError(
                f"Unable to read starting frame {start_idx} from {src}."
            )

        norm_crop = _normalize_crop_box(cfg.crop_box, first_bgr.shape[:2])
        _, prev_blur = _preprocess_gray_frame(
            first_bgr,
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
            gaussian_sigma=cfg.gaussian_sigma,
        )
        proc_hw = (int(prev_blur.shape[0]), int(prev_blur.shape[1]))
        excl = _resolve_exclusion_mask_for_processed_frame(
            proc_hw,
            exclusion_mask=exclusion_mask,
            exclusion_polygons=exclusion_polygons,
            zone_file=zone_file,
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
        )
        total_pixels = proc_hw[0] * proc_hw[1]
        excluded_pixels = int(np.sum(excl)) if excl is not None else 0
        active_pixels = total_pixels - excluded_pixels
        if active_pixels <= 0:
            raise PixelFreezingError(
                "Exclusion mask covers 100% of the analysis ROI; no active pixels remain."
            )

        frame_list: List[int] = [start_idx]
        motion_list: List[float] = [0.0]
        cur_frame_idx = start_idx
        est_total = (
            max(1, end_limit - start_idx)
            if end_limit is not None
            else max(1, total_reported - start_idx)
        )

        while True:
            if cancel_check is not None and cancel_check():
                warnings.append(
                    "Pixel freezing analysis cancelled before end of video."
                )
                break
            next_idx = cur_frame_idx + 1
            if end_limit is not None and next_idx >= end_limit:
                break
            ok, cur_bgr = cap.read()
            if not ok or cur_bgr is None:
                break
            _, cur_blur = _preprocess_gray_frame(
                cur_bgr,
                crop_box=norm_crop,
                downsample_scale=cfg.downsample_scale,
                gaussian_sigma=cfg.gaussian_sigma,
            )
            diff = np.abs(cur_blur - prev_blur)
            changed = diff > cfg.motion_cutoff
            if excl is not None:
                changed &= ~excl
            frame_list.append(next_idx)
            motion_list.append(float(np.count_nonzero(changed)))
            prev_blur = cur_blur
            cur_frame_idx = next_idx

            if progress_callback is not None and (len(frame_list) % 25 == 0):
                progress_callback(
                    len(frame_list),
                    est_total,
                    f"Measuring pixel motion ({len(frame_list)}/{est_total})",
                )
    finally:
        cap.release()

    frame_arr = np.asarray(frame_list, dtype=np.int64)
    motion_arr = np.asarray(motion_list, dtype=np.float64)
    if ts_obj is not None:
        ts_arr = ts_obj.time_for_frames(frame_arr, fallback_fps=eff_fps)
    else:
        ts_arr = frame_arr.astype(np.float64) / eff_fps

    return _build_freezing_result(
        video_path=str(src),
        subject_name=cfg.subject_name,
        fps=eff_fps,
        processed_hw=proc_hw,
        active_pixel_count=active_pixels,
        excluded_pixel_count=excluded_pixels,
        crop_box=norm_crop,
        config=cfg,
        frame_indices=frame_arr,
        timestamps_s=ts_arr,
        changed_pixels=motion_arr,
        epochs=epochs,
        timestamps_obj=ts_obj,
        warnings=warnings,
    )


def measure_multi_arena_pixel_freezing(
    video_path: Union[Path, str],
    arenas: Sequence[ArenaROISpec],
    config: Optional[PixelFreezingConfig] = None,
    *,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
    timestamps: Optional[Union[FrameTimestamps, Path, str]] = None,
    epochs: Optional[Sequence[Any]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> MultiArenaFreezingResult:
    """Measure pixel-change freezing simultaneously across N arenas in a single video pass."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if not arenas:
        raise PixelFreezingError("At least one ArenaROISpec is required.")
    cfg = config if config is not None else PixelFreezingConfig()

    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None:
        ts_obj = load_frame_timestamps_csv(timestamps)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file: {src}")

    warnings: List[str] = []
    try:
        eff_fps, fps_warnings = resolve_effective_fps(
            cap,
            fps_override=cfg.fps_override,
            timestamps=ts_obj,
        )
        warnings.extend(fps_warnings)

        total_reported = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        start_idx = max(0, int(cfg.start_frame))
        end_limit = int(cfg.end_frame) if cfg.end_frame is not None else None
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        ret, first_bgr = cap.read()
        if not ret or first_bgr is None:
            raise PixelFreezingError(
                f"Unable to read starting frame {start_idx} from {src}."
            )

        arena_state: Dict[str, Dict[str, Any]] = {}
        for arena in arenas:
            cbox = _normalize_crop_box(
                (
                    int(round(arena.x1)),
                    int(round(arena.y1)),
                    int(round(arena.width)),
                    int(round(arena.height)),
                ),
                first_bgr.shape[:2],
            )
            _, prev_blur = _preprocess_gray_frame(
                first_bgr,
                crop_box=cbox,
                downsample_scale=cfg.downsample_scale,
                gaussian_sigma=cfg.gaussian_sigma,
            )
            hw = (int(prev_blur.shape[0]), int(prev_blur.shape[1]))
            excl = _resolve_exclusion_mask_for_processed_frame(
                hw,
                exclusion_polygons=exclusion_polygons,
                zone_file=zone_file,
                crop_box=cbox,
                downsample_scale=cfg.downsample_scale,
            )
            excl_px = int(np.sum(excl)) if excl is not None else 0
            active_px = hw[0] * hw[1] - excl_px
            if active_px <= 0:
                raise PixelFreezingError(
                    f"Arena '{arena.name}' has no active pixels after exclusion masking."
                )
            arena_state[arena.name] = {
                "arena": arena,
                "crop_box": cbox,
                "hw": hw,
                "excl": excl,
                "active_px": active_px,
                "excl_px": excl_px,
                "prev_blur": prev_blur,
                "motion": [0.0],
            }

        frame_list: List[int] = [start_idx]
        cur_frame_idx = start_idx
        est_total = (
            max(1, end_limit - start_idx)
            if end_limit is not None
            else max(1, total_reported - start_idx)
        )

        while True:
            if cancel_check is not None and cancel_check():
                warnings.append("Multi-arena pixel freezing analysis cancelled early.")
                break
            next_idx = cur_frame_idx + 1
            if end_limit is not None and next_idx >= end_limit:
                break
            ok, cur_bgr = cap.read()
            if not ok or cur_bgr is None:
                break
            frame_list.append(next_idx)
            for st in arena_state.values():
                _, cur_blur = _preprocess_gray_frame(
                    cur_bgr,
                    crop_box=st["crop_box"],
                    downsample_scale=cfg.downsample_scale,
                    gaussian_sigma=cfg.gaussian_sigma,
                )
                diff = np.abs(cur_blur - st["prev_blur"])
                changed = diff > cfg.motion_cutoff
                if st["excl"] is not None:
                    changed &= ~st["excl"]
                st["motion"].append(float(np.count_nonzero(changed)))
                st["prev_blur"] = cur_blur
            cur_frame_idx = next_idx
            if progress_callback is not None and (len(frame_list) % 25 == 0):
                progress_callback(
                    len(frame_list),
                    est_total,
                    f"Measuring multi-arena motion ({len(frame_list)}/{est_total})",
                )
    finally:
        cap.release()

    frame_arr = np.asarray(frame_list, dtype=np.int64)
    if ts_obj is not None:
        ts_arr = ts_obj.time_for_frames(frame_arr, fallback_fps=eff_fps)
    else:
        ts_arr = frame_arr.astype(np.float64) / eff_fps

    results_by_arena: Dict[str, PixelFreezingResult] = {}
    for name, st in arena_state.items():
        arena: ArenaROISpec = st["arena"]
        arena_cfg = PixelFreezingConfig(
            motion_cutoff=cfg.motion_cutoff,
            freeze_threshold=cfg.freeze_threshold,
            threshold_mode=cfg.threshold_mode,
            min_duration_s=cfg.min_duration_s,
            min_duration_frames=cfg.min_duration_frames,
            max_gap_frames=cfg.max_gap_frames,
            gaussian_sigma=cfg.gaussian_sigma,
            downsample_scale=cfg.downsample_scale,
            crop_box=st["crop_box"],
            start_frame=cfg.start_frame,
            end_frame=cfg.end_frame,
            subject_name=arena.subject_id or arena.name,
            fps_override=cfg.fps_override,
        )
        results_by_arena[name] = _build_freezing_result(
            video_path=str(src),
            subject_name=arena.subject_id or arena.name,
            fps=eff_fps,
            processed_hw=st["hw"],
            active_pixel_count=st["active_px"],
            excluded_pixel_count=st["excl_px"],
            crop_box=st["crop_box"],
            config=arena_cfg,
            frame_indices=frame_arr,
            timestamps_s=ts_arr,
            changed_pixels=np.asarray(st["motion"], dtype=np.float64),
            epochs=epochs,
            timestamps_obj=ts_obj,
            warnings=warnings,
        )

    return MultiArenaFreezingResult(
        video_path=str(src),
        fps=eff_fps,
        arenas=tuple(arenas),
        results_by_arena=results_by_arena,
        warnings=tuple(warnings),
    )


def summarize_pixel_freezing_by_epochs(
    result: PixelFreezingResult,
    epochs: Union[str, Path, Mapping[str, Any], Sequence[Any]],
    *,
    timestamps: Optional[FrameTimestamps] = None,
) -> List[Dict[str, Any]]:
    """Summarize pixel-change motion and freezing % over named experimental epochs."""
    specs: List[EpochSpec] = parse_epoch_specs(epochs)
    if not specs or result.frame_count == 0:
        return []
    total_frames = int(result.frame_indices[-1]) + 1
    resolved = resolve_epoch_bounds(
        specs,
        fps=result.fps,
        timestamps=timestamps,
        total_frames=total_frames,
        start_frame_offset=int(result.config.start_frame),
    )
    step_dt = compute_frame_step_dt(result.timestamps_s, result.fps)

    rows: List[Dict[str, Any]] = []
    for ep in resolved:
        mask = (result.frame_indices >= ep.start_frame) & (
            result.frame_indices < ep.end_frame
        )
        n_obs = int(np.count_nonzero(mask))
        if n_obs > 0:
            ep_motion = result.changed_pixels[mask]
            ep_freeze = result.is_freezing[mask]
            ep_dt = step_dt[mask]
            freeze_s = float(np.sum(ep_dt[ep_freeze]))
            ep_tot_s = float(np.sum(ep_dt))
            freeze_pct = (
                (freeze_s / ep_tot_s * 100.0)
                if ep_tot_s > 0.0
                else (float(np.mean(ep_freeze)) * 100.0)
            )
            mean_m = float(np.mean(ep_motion))
            peak_m = float(np.max(ep_motion))
            # Count bout entries starting or overlapping inside epoch
            bout_count = sum(
                1
                for b in result.bouts
                if b.start_frame < ep.end_frame and b.end_frame >= ep.start_frame
            )
        else:
            freeze_pct = 0.0
            freeze_s = 0.0
            mean_m = 0.0
            peak_m = 0.0
            bout_count = 0

        rows.append(
            {
                "subject": result.subject_name,
                "epoch": ep.name,
                "start_frame": ep.start_frame,
                "end_frame": ep.end_frame,
                "start_s": round(ep.start_s, 6),
                "end_s": round(ep.end_s, 6),
                "observed_frames": n_obs,
                "freezing_percent": round(freeze_pct, 4),
                "freezing_seconds": round(freeze_s, 4),
                "freezing_bout_count": int(bout_count),
                "mean_changed_pixels": round(mean_m, 4),
                "peak_changed_pixels": round(peak_m, 4),
                "motion_cutoff": result.config.motion_cutoff,
                "freeze_threshold": result.config.freeze_threshold,
                "min_duration_frames": result.min_duration_frames_resolved,
            }
        )
    return rows


def render_noise_floor_histogram_svg(
    calibration: NoiseFloorCalibration,
    output_path: Optional[Union[Path, str]] = None,
) -> str:
    """Render a standalone SVG histogram of empty-chamber pixel diffs + cutoff line."""
    w, h = 680, 320
    pad_l, pad_r, pad_t, pad_b = 60, 24, 42, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    edges = calibration.histogram_edges
    counts = calibration.histogram_counts
    max_x = max(
        edges[-1] if edges else 30.0, calibration.recommended_motion_cutoff * 1.15, 1.0
    )
    max_y = max(max(counts) if counts else 1, 1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            f'<text x="{pad_l}" y="24" font-family="sans-serif" font-size="14" font-weight="600" fill="#0f172a">'
            f"Empty-Chamber Noise Floor Calibration (recommended cutoff: {calibration.recommended_motion_cutoff:.2f})</text>"
        ),
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    for idx, count in enumerate(counts):
        if idx + 1 >= len(edges):
            break
        x0 = pad_l + (edges[idx] / max_x) * plot_w
        x1 = pad_l + (edges[idx + 1] / max_x) * plot_w
        bar_h = (float(count) / float(max_y)) * (plot_h - 6)
        y0 = pad_t + plot_h - bar_h
        if bar_h > 0.2:
            lines.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(1.0, x1 - x0 - 1.0):.1f}" '
                f'height="{bar_h:.1f}" fill="#3b82f6" opacity="0.82"/>'
            )

    cx = pad_l + min(1.0, calibration.recommended_motion_cutoff / max_x) * plot_w
    lines.append(
        f'<line x1="{cx:.1f}" y1="{pad_t}" x2="{cx:.1f}" y2="{pad_t + plot_h}" '
        'stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{min(w - 170, cx + 6):.1f}" y="{pad_t + 16}" font-family="sans-serif" '
        f'font-size="11" font-weight="600" fill="#dc2626">'
        f"Cutoff={calibration.recommended_motion_cutoff:.2f} (p99.99={calibration.p99_99:.2f})</text>"
    )
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" '
        'font-family="sans-serif" font-size="11" fill="#334155">Frame-to-frame |Δ Grayscale|</text>'
    )
    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    if output_path is not None:
        atomic_write_text(Path(output_path), svg, encoding="utf-8")
    return svg


def render_freezing_trace_svg(
    result: PixelFreezingResult,
    output_path: Optional[Union[Path, str]] = None,
) -> str:
    """Render a standalone SVG motion trace with shaded freezing spans and cutoff line."""
    w, h = 880, 320
    pad_l, pad_r, pad_t, pad_b = 64, 24, 42, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    signal = (
        result.changed_fraction
        if result.config.threshold_mode == "fraction"
        else result.changed_pixels
    )
    n = len(signal)
    max_y = max(
        float(np.max(signal)) if n > 0 else 1.0,
        float(result.config.freeze_threshold) * 1.25,
        1e-6,
    )
    t_vals = result.timestamps_s
    t_min = float(t_vals[0]) if n > 0 else 0.0
    t_max = float(t_vals[-1]) if n > 1 else t_min + 1.0
    t_span = max(1e-6, t_max - t_min)

    def _x(t: float) -> float:
        return pad_l + ((t - t_min) / t_span) * plot_w

    def _y(v: float) -> float:
        clamped = max(0.0, min(max_y, float(v)))
        return pad_t + plot_h - (clamped / max_y) * (plot_h - 6)

    y_unit = (
        "Changed Fraction"
        if result.config.threshold_mode == "fraction"
        else "Changed Pixels"
    )
    title = (
        f"Pixel Motion & Freezing — {result.subject_name} "
        f"({result.freezing_percent:.1f}% freeze, {len(result.bouts)} bouts)"
    )
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="24" font-family="sans-serif" font-size="14" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Shaded freezing bouts
    for bout in result.bouts:
        bx0 = max(pad_l, _x(bout.start_s))
        bx1 = min(pad_l + plot_w, _x(bout.end_s))
        if bx1 > bx0:
            lines.append(
                f'<rect x="{bx0:.1f}" y="{pad_t}" width="{bx1 - bx0:.1f}" height="{plot_h}" '
                'fill="#93c5fd" opacity="0.38"/>'
            )

    # Optional epoch vertical markers
    for ep in result.epoch_summaries:
        ex = _x(float(ep["start_s"]))
        if pad_l <= ex <= pad_l + plot_w:
            lines.append(
                f'<line x1="{ex:.1f}" y1="{pad_t}" x2="{ex:.1f}" y2="{pad_t + plot_h}" '
                'stroke="#64748b" stroke-width="1" stroke-dasharray="2,3"/>'
            )
            lines.append(
                f'<text x="{ex + 3:.1f}" y="{pad_t + 12}" font-family="sans-serif" '
                f'font-size="9.5" fill="#475569">{html.escape(str(ep["epoch"])[:14])}</text>'
            )

    # Subsample polyline to keep SVG crisp and compact on long videos
    if n > 0:
        stride = max(1, n // 1200)
        pts = " ".join(
            f"{_x(float(t_vals[i])):.1f},{_y(float(signal[i])):.1f}"
            for i in range(0, n, stride)
        )
        lines.append(
            f'<polyline fill="none" stroke="#1d4ed8" stroke-width="1.3" points="{pts}"/>'
        )

    # Horizontal freeze threshold line
    ty = _y(result.config.freeze_threshold)
    lines.append(
        f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{pad_l + plot_w}" y2="{ty:.1f}" '
        'stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{pad_l + plot_w - 6}" y="{max(pad_t + 14, ty - 5):.1f}" text-anchor="end" '
        f'font-family="sans-serif" font-size="10.5" fill="#dc2626">'
        f"FreezeThresh={result.config.freeze_threshold:g}</text>"
    )
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" '
        'font-family="sans-serif" font-size="11" fill="#334155">Time (s)</text>'
    )
    lines.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})" '
        f'text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{html.escape(y_unit)}</text>'
    )
    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"
    if output_path is not None:
        atomic_write_text(Path(output_path), svg, encoding="utf-8")
    return svg


def render_freezing_qa_frame(
    gray_frame: np.ndarray,
    binary_diff_mask: np.ndarray,
    *,
    is_freezing: bool,
    frame_idx: int,
    motion_value: float,
    freeze_threshold: float,
    motion_cutoff: float,
    exclusion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render a stacked dual-view BGR QA frame: raw + status badge over binary diff mask."""
    top = (
        cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        if gray_frame.ndim == 2
        else gray_frame.copy()
    )
    bottom_u8 = (binary_diff_mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    bottom = cv2.cvtColor(bottom_u8, cv2.COLOR_GRAY2BGR)

    if exclusion_mask is not None and exclusion_mask.shape[:2] == top.shape[:2]:
        # Tint excluded regions dark red in bottom binary panel and subtly in top
        bottom[exclusion_mask] = (20, 20, 120)
        top_tint = top.copy()
        top_tint[exclusion_mask] = (30, 30, 140)
        top = cv2.addWeighted(top, 0.72, top_tint, 0.28, 0.0)

    badge_color = (220, 130, 40) if is_freezing else (40, 140, 240)
    status_txt = "FREEZING" if is_freezing else "ACTIVE"
    cv2.rectangle(top, (6, 6), (min(top.shape[1] - 6, 320), 34), (15, 23, 42), -1)
    cv2.putText(
        top,
        f"{status_txt} | f={frame_idx} | m={motion_value:.0f}/{freeze_threshold:g}",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        badge_color,
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(bottom, (6, 6), (min(bottom.shape[1] - 6, 260), 30), (15, 23, 42), -1)
    cv2.putText(
        bottom,
        f"Binary Delta (|dI| > {motion_cutoff:g})",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (230, 240, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([top, bottom])


def export_freezing_qa_video(
    video_path: Union[Path, str],
    result: PixelFreezingResult,
    output_path: Union[Path, str],
    *,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    fps: Optional[float] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
) -> Path:
    """Export an atomic stacked raw+binary-delta verification clip for visual threshold QA."""
    src = Path(video_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if result.frame_count == 0:
        raise PixelFreezingError(
            "Cannot export QA video from an empty freezing result."
        )

    seg_start = (
        int(result.frame_indices[0])
        if start_frame is None
        else max(int(result.frame_indices[0]), int(start_frame))
    )
    seg_end = (
        int(result.frame_indices[-1]) + 1
        if end_frame is None
        else min(int(result.frame_indices[-1]) + 1, int(end_frame))
    )
    if seg_end <= seg_start:
        raise PixelFreezingError(
            f"QA clip frame range [{seg_start}, {seg_end}) is empty."
        )

    idx_map = {int(f): pos for pos, f in enumerate(result.frame_indices.tolist())}
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video for QA export: {src}")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, seg_start)
        ret, first_bgr = cap.read()
        if not ret or first_bgr is None:
            raise PixelFreezingError(f"Could not read QA start frame {seg_start}.")

        cfg = result.config
        gray0, prev_blur = _preprocess_gray_frame(
            first_bgr,
            crop_box=result.crop_box,
            downsample_scale=cfg.downsample_scale,
            gaussian_sigma=cfg.gaussian_sigma,
        )
        excl = _resolve_exclusion_mask_for_processed_frame(
            prev_blur.shape[:2],
            exclusion_mask=exclusion_mask,
            exclusion_polygons=exclusion_polygons,
            zone_file=zone_file,
            crop_box=result.crop_box,
            downsample_scale=cfg.downsample_scale,
        )
        out_fps = float(fps) if (fps is not None and float(fps) > 0.0) else result.fps
        out_h = int(gray0.shape[0] * 2)
        out_w = int(gray0.shape[1])

        with atomic_video_writer(
            dst,
            fps=out_fps,
            frame_size_wh=(out_w, out_h),
        ) as writer:
            for fidx in range(seg_start, seg_end):
                if fidx == seg_start:
                    gray = gray0
                    cur_blur = prev_blur
                    bin_mask = np.zeros(prev_blur.shape[:2], dtype=bool)
                else:
                    ok, cur_bgr = cap.read()
                    if not ok or cur_bgr is None:
                        break
                    gray, cur_blur = _preprocess_gray_frame(
                        cur_bgr,
                        crop_box=result.crop_box,
                        downsample_scale=cfg.downsample_scale,
                        gaussian_sigma=cfg.gaussian_sigma,
                    )
                    bin_mask = np.abs(cur_blur - prev_blur) > cfg.motion_cutoff
                    if excl is not None:
                        bin_mask &= ~excl
                    prev_blur = cur_blur

                pos = idx_map.get(fidx, 0)
                hud_motion_val = (
                    float(result.changed_fraction[pos])
                    if str(cfg.threshold_mode).strip().lower() == "fraction"
                    and pos < len(result.changed_fraction)
                    else float(result.changed_pixels[pos])
                )
                qa_frame = render_freezing_qa_frame(
                    gray,
                    bin_mask,
                    is_freezing=bool(result.is_freezing[pos]),
                    frame_idx=fidx,
                    motion_value=hud_motion_val,
                    freeze_threshold=cfg.freeze_threshold,
                    motion_cutoff=cfg.motion_cutoff,
                    exclusion_mask=excl,
                )
                writer.write(qa_frame)
    finally:
        cap.release()
    return dst


def write_pixel_freezing_bundle(
    result: PixelFreezingResult,
    output_dir: Union[Path, str],
    *,
    prefix: Optional[str] = None,
    write_qa_video: bool = False,
    qa_start_frame: Optional[int] = None,
    qa_end_frame: Optional[int] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    zone_file: Optional[Union[Path, str]] = None,
) -> Dict[str, str]:
    """Atomically write frame CSV, bout CSV, BORIS event CSV, epoch CSV, SVG plot, and JSON."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = prefix or f"{Path(result.video_path).stem}_pixel_freezing"
    artifacts: Dict[str, str] = {}

    # 1. Frame-level CSV (with parameter provenance columns)
    frames_buf = io.StringIO()
    fw = csv.writer(frames_buf)
    fw.writerow(
        [
            "frame_number",
            "timestamp_s",
            "subject",
            "changed_pixels",
            "changed_fraction",
            "freezing",
            "motion_cutoff",
            "freeze_threshold",
            "threshold_mode",
            "min_duration_frames",
        ]
    )
    for i in range(result.frame_count):
        fw.writerow(
            [
                int(result.frame_indices[i]),
                f"{float(result.timestamps_s[i]):.6f}",
                result.subject_name,
                f"{float(result.changed_pixels[i]):.2f}",
                f"{float(result.changed_fraction[i]):.6f}",
                100 if bool(result.is_freezing[i]) else 0,
                result.config.motion_cutoff,
                result.config.freeze_threshold,
                result.config.threshold_mode,
                result.min_duration_frames_resolved,
            ]
        )
    frames_csv = out_root / f"{stem}_frames.csv"
    atomic_write_text(frames_csv, frames_buf.getvalue(), encoding="utf-8")
    artifacts["frames_csv"] = str(frames_csv)

    # 2. Bout summary CSV
    bouts_buf = io.StringIO()
    bw = csv.writer(bouts_buf)
    bw.writerow(
        [
            "bout_index",
            "subject",
            "start_frame",
            "end_frame",
            "frame_count",
            "start_s",
            "end_s",
            "duration_s",
            "mean_changed_pixels",
            "peak_changed_pixels",
        ]
    )
    for bout in result.bouts:
        bw.writerow(
            [
                bout.bout_index,
                result.subject_name,
                bout.start_frame,
                bout.end_frame,
                bout.frame_count,
                f"{bout.start_s:.6f}",
                f"{bout.end_s:.6f}",
                f"{bout.duration_s:.6f}",
                f"{bout.mean_changed_pixels:.4f}",
                f"{bout.peak_changed_pixels:.4f}",
            ]
        )
    bouts_csv = out_root / f"{stem}_bouts.csv"
    atomic_write_text(bouts_csv, bouts_buf.getvalue(), encoding="utf-8")
    artifacts["bouts_csv"] = str(bouts_csv)

    # 3. BORIS / Annolid Behavior Events CSV
    ev_buf = io.StringIO()
    ew = csv.writer(ev_buf)
    ew.writerow(["Recording time", "Subject", "Behavior", "Event", "Modifiers"])
    for bout in result.bouts:
        mod = f"cutoff={result.config.motion_cutoff:g};thresh={result.config.freeze_threshold:g}"
        ew.writerow(
            [f"{bout.start_s:.4f}", result.subject_name, "freezing", "start", mod]
        )
        ew.writerow([f"{bout.end_s:.4f}", result.subject_name, "freezing", "stop", mod])
    events_csv = out_root / f"{stem}_events.csv"
    atomic_write_text(events_csv, ev_buf.getvalue(), encoding="utf-8")
    artifacts["events_csv"] = str(events_csv)

    # 4. Epoch summary CSV (when present)
    if result.epoch_summaries:
        ep_buf = io.StringIO()
        ep_keys = list(result.epoch_summaries[0].keys())
        epw = csv.DictWriter(ep_buf, fieldnames=ep_keys)
        epw.writeheader()
        for row in result.epoch_summaries:
            epw.writerow(row)
        epochs_csv = out_root / f"{stem}_epochs.csv"
        atomic_write_text(epochs_csv, ep_buf.getvalue(), encoding="utf-8")
        artifacts["epochs_csv"] = str(epochs_csv)

    # 5. Standalone SVG trace plot
    trace_svg = out_root / f"{stem}_trace.svg"
    render_freezing_trace_svg(result, output_path=trace_svg)
    artifacts["trace_svg"] = str(trace_svg)

    # 6. Optional stacked dual-view QA verification clip
    if write_qa_video:
        qa_mp4 = out_root / f"{stem}_qa.mp4"
        export_freezing_qa_video(
            result.video_path,
            result,
            qa_mp4,
            start_frame=qa_start_frame,
            end_frame=qa_end_frame,
            exclusion_mask=exclusion_mask,
            exclusion_polygons=exclusion_polygons,
            zone_file=zone_file,
        )
        artifacts["qa_video"] = str(qa_mp4)

    # 7. Structured JSON summary
    summary_json = out_root / f"{stem}_summary.json"
    payload = result.to_summary_dict()
    payload["artifacts"] = dict(artifacts)
    atomic_write_json(summary_json, payload, indent=2)
    artifacts["summary_json"] = str(summary_json)
    return artifacts
