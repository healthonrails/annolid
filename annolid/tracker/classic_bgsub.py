"""Training-free CPU single-animal background-subtraction location tracker (``classic_bgsub``).

Provides fast single-subject localization via median background modeling, signed
contrast polarity (``abs`` / ``dark`` / ``light``), morphological tether/wire
suppression with automatic fallback, exclusion polygon masking, soft spatial
prior weighting, named experimental epochs, and batch visual QC contact sheets.

Zero PyTorch, SciPy, Matplotlib, or eager Pandas dependencies — runs cleanly in
Annolid's lean ``annolid[gui]`` profile and frozen desktop bundles.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from annolid.core.media.timing import (
    FrameTimestamps,
    load_frame_timestamps_csv,
)
from annolid.domain.epochs import (
    parse_epoch_specs,
    resolve_epoch_bounds,
)
from annolid.postprocessing._video_frame_ops import (
    atomic_video_writer,
    crop_and_downsample_frame,
    normalize_crop_box,
    resolve_effective_fps,
)
from annolid.postprocessing.spatial_calibration import (
    PlanarCalibration,
    resolve_planar_calibration,
)
from annolid.postprocessing.spatial_qc_visuals import (
    BatchSpatialQCEntry,
    build_batch_spatial_qc_contact_sheet,
    compute_median_background,
    render_occupancy_heatmap,
    render_trajectory_on_background,
    save_image_atomically,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    load_zone_shapes,
    rasterize_exclusion_masks,
    zone_shape_covers_points_xy,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "ClassicBgSubError",
    "ClassicBgSubConfig",
    "ClassicFrameDetection",
    "ClassicPreviewSample",
    "ClassicTrackingResult",
    "locate_subject_in_frame",
    "preview_classic_bgsub_frames",
    "track_video_classic_bgsub",
    "summarize_classic_tracking_by_epochs",
    "write_classic_tracking_bundle",
    "run_batch_classic_bgsub",
]


class ClassicBgSubError(ValueError):
    """Raised when classic background-subtraction tracking inputs are invalid."""


@dataclass(frozen=True)
class ClassicBgSubConfig:
    """Configuration for training-free single-animal background-subtraction tracking."""

    polarity: str = "abs"  # "abs", "dark", or "light"
    percentile_threshold: float = 99.5
    peak_fraction: Optional[float] = None
    min_pixel_diff: float = 5.0
    keep_largest_component: bool = True
    use_window: bool = True
    window_size: int = 100
    window_weight: float = 0.9
    remove_wire: bool = False
    wire_kernel_size: int = 5
    blur_sigma: float = 0.0
    crop_box: Optional[Tuple[int, int, int, int]] = None
    downsample_scale: float = 1.0
    reference_num_frames: int = 50
    reference_frames: Optional[Tuple[int, ...]] = None
    reference_video: Optional[str] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    instance_name: str = "subject_1"
    fps_override: Optional[float] = None
    check_decode_preflight: bool = False

    def __post_init__(self) -> None:
        pol = str(self.polarity or "abs").strip().lower()
        if pol not in {"abs", "dark", "light"}:
            raise ClassicBgSubError(
                f"polarity must be 'abs', 'dark', or 'light', got {self.polarity!r}"
            )
        pct = float(self.percentile_threshold)
        if not math.isfinite(pct) or pct < 0.0 or pct >= 100.0:
            raise ClassicBgSubError(
                f"percentile_threshold must be in [0, 100), got {pct}"
            )
        if self.peak_fraction is not None:
            pf = float(self.peak_fraction)
            if not math.isfinite(pf) or pf <= 0.0 or pf >= 1.0:
                raise ClassicBgSubError(f"peak_fraction must be in (0, 1), got {pf}")
            object.__setattr__(self, "peak_fraction", pf)
        min_d = float(self.min_pixel_diff)
        if not math.isfinite(min_d) or min_d < 0.0:
            raise ClassicBgSubError(f"min_pixel_diff must be >= 0, got {min_d}")
        w_sz = max(4, int(self.window_size))
        w_wt = float(self.window_weight)
        if not math.isfinite(w_wt) or w_wt < 0.0 or w_wt > 1.0:
            raise ClassicBgSubError(f"window_weight must be in [0, 1], got {w_wt}")
        k_sz = max(1, int(self.wire_kernel_size))
        scale = float(self.downsample_scale)
        if not math.isfinite(scale) or scale <= 0.0 or scale > 1.0:
            raise ClassicBgSubError(f"downsample_scale must be in (0, 1], got {scale}")
        sigma = float(self.blur_sigma)
        if not math.isfinite(sigma) or sigma < 0.0:
            raise ClassicBgSubError(f"blur_sigma must be >= 0, got {sigma}")
        if int(self.start_frame) < 0:
            raise ClassicBgSubError(f"start_frame must be >= 0, got {self.start_frame}")
        if self.end_frame is not None and int(self.end_frame) <= int(self.start_frame):
            raise ClassicBgSubError(
                f"end_frame ({self.end_frame}) must be > start_frame ({self.start_frame})"
            )

        object.__setattr__(self, "polarity", pol)
        object.__setattr__(self, "percentile_threshold", pct)
        object.__setattr__(self, "min_pixel_diff", min_d)
        object.__setattr__(self, "window_size", w_sz)
        object.__setattr__(self, "window_weight", w_wt)
        object.__setattr__(self, "wire_kernel_size", k_sz)
        object.__setattr__(self, "downsample_scale", scale)
        object.__setattr__(self, "blur_sigma", sigma)
        if self.reference_frames is not None:
            object.__setattr__(
                self,
                "reference_frames",
                tuple(int(f) for f in self.reference_frames),
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "polarity": self.polarity,
            "percentile_threshold": self.percentile_threshold,
            "peak_fraction": self.peak_fraction,
            "min_pixel_diff": self.min_pixel_diff,
            "keep_largest_component": bool(self.keep_largest_component),
            "use_window": bool(self.use_window),
            "window_size": int(self.window_size),
            "window_weight": self.window_weight,
            "remove_wire": bool(self.remove_wire),
            "wire_kernel_size": int(self.wire_kernel_size),
            "blur_sigma": self.blur_sigma,
            "crop_box": list(self.crop_box) if self.crop_box is not None else None,
            "downsample_scale": self.downsample_scale,
            "reference_num_frames": int(self.reference_num_frames),
            "reference_frames": (
                list(self.reference_frames)
                if self.reference_frames is not None
                else None
            ),
            "reference_video": self.reference_video,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame) if self.end_frame is not None else None,
            "instance_name": self.instance_name,
            "fps_override": self.fps_override,
        }


@dataclass(frozen=True)
class ClassicFrameDetection:
    """Per-frame background-subtraction localization output in processed-frame coordinates."""

    cx: float
    cy: float
    bbox_xyxy: Tuple[float, float, float, float]
    area_px: float
    peak_diff: float
    wire_fallback: bool
    empty_signal: bool
    diff_map: np.ndarray


@dataclass(frozen=True)
class ClassicPreviewSample:
    """Single random-frame pre-run QA sample showing original + diff heatmap with centroid."""

    frame_index: int
    cx_full: float
    cy_full: float
    peak_diff: float
    wire_fallback: bool
    empty_signal: bool
    side_by_side_bgr: np.ndarray


@dataclass(frozen=True)
class ClassicTrackingResult:
    """Complete single-video result from training-free background-subtraction tracking."""

    video_path: str
    instance_name: str
    fps: float
    full_shape_hw: Tuple[int, int]
    processed_shape_hw: Tuple[int, int]
    crop_box: Optional[Tuple[int, int, int, int]]
    config: ClassicBgSubConfig
    reference_gray: np.ndarray
    reference_bgr: np.ndarray
    frame_indices: np.ndarray
    timestamps_s: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    bboxes_xyxy: np.ndarray
    areas_px: np.ndarray
    distance_px: np.ndarray
    distance_cm: Optional[np.ndarray]
    total_distance_px: float
    total_distance_cm: Optional[float]
    zone_membership: Dict[str, np.ndarray] = field(default_factory=dict)
    zone_labels: Tuple[str, ...] = ()
    epoch_summaries: Tuple[Dict[str, Any], ...] = ()
    wire_fallback_frames: int = 0
    empty_signal_frames: int = 0
    warnings: Tuple[str, ...] = ()

    @property
    def frame_count(self) -> int:
        return int(len(self.frame_indices))

    def trajectory_points(self) -> List[Tuple[int, float, float]]:
        out: List[Tuple[int, float, float]] = []
        for f, x, y in zip(
            self.frame_indices.tolist(),
            self.xs.tolist(),
            self.ys.tolist(),
        ):
            if math.isfinite(x) and math.isfinite(y):
                out.append((int(f), float(x), float(y)))
        return out

    def to_summary_dict(self) -> Dict[str, Any]:
        zone_pcts: Dict[str, float] = {}
        for z_lbl, mask in self.zone_membership.items():
            zone_pcts[z_lbl] = (
                round(float(np.mean(mask)) * 100.0, 4) if len(mask) > 0 else 0.0
            )
        return {
            "schema": "classic_bgsub_tracking/v1",
            "video_path": self.video_path,
            "instance_name": self.instance_name,
            "fps": round(float(self.fps), 4),
            "frame_count": self.frame_count,
            "full_height": int(self.full_shape_hw[0]),
            "full_width": int(self.full_shape_hw[1]),
            "processed_height": int(self.processed_shape_hw[0]),
            "processed_width": int(self.processed_shape_hw[1]),
            "crop_box": list(self.crop_box) if self.crop_box is not None else None,
            "total_distance_px": round(float(self.total_distance_px), 4),
            "total_distance_cm": (
                round(float(self.total_distance_cm), 4)
                if self.total_distance_cm is not None
                else None
            ),
            "zone_occupancy_percent": zone_pcts,
            "wire_fallback_frames": int(self.wire_fallback_frames),
            "empty_signal_frames": int(self.empty_signal_frames),
            "config": self.config.to_dict(),
            "epoch_summaries": list(self.epoch_summaries),
            "warnings": list(self.warnings),
        }


def _normalize_crop_box(
    crop_box: Optional[Sequence[int]],
    frame_hw: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    return normalize_crop_box(crop_box, frame_hw, error_cls=ClassicBgSubError)


def _preprocess_frame_gray(
    bgr: np.ndarray,
    *,
    crop_box: Optional[Tuple[int, int, int, int]],
    downsample_scale: float,
    blur_sigma: float,
) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gray = crop_and_downsample_frame(
        gray,
        crop_box=crop_box,
        downsample_scale=downsample_scale,
    )
    if blur_sigma > 0.0:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return gray


def _weighted_center_of_mass(weights: np.ndarray) -> Tuple[float, float]:
    """Pure-NumPy intensity-weighted center of mass returning ``(cx, cy)`` in O(H*W)."""
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        return (math.nan, math.nan)
    row_sums = weights.sum(axis=1, dtype=np.float64)
    col_sums = weights.sum(axis=0, dtype=np.float64)
    cy = float(np.dot(row_sums, np.arange(weights.shape[0], dtype=np.float64)) / total)
    cx = float(np.dot(col_sums, np.arange(weights.shape[1], dtype=np.float64)) / total)
    return (cx, cy)


def locate_subject_in_frame(
    gray_frame: np.ndarray,
    reference_gray: np.ndarray,
    config: ClassicBgSubConfig,
    *,
    prior_xy: Optional[Tuple[float, float]] = None,
    exclusion_mask: Optional[np.ndarray] = None,
) -> ClassicFrameDetection:
    """Localize a single subject in ``gray_frame`` relative to ``reference_gray``."""
    cur = gray_frame.astype(np.float32)
    ref = reference_gray.astype(np.float32)

    if config.polarity == "dark":
        dif = np.maximum(ref - cur, 0.0)
    elif config.polarity == "light":
        dif = np.maximum(cur - ref, 0.0)
    else:
        dif = np.abs(cur - ref)

    if exclusion_mask is not None and exclusion_mask.shape == dif.shape:
        dif = np.where(exclusion_mask, 0.0, dif)

    # Apply soft prior-location weighting window (downweights outside box by 1 - weight)
    if (
        config.use_window
        and prior_xy is not None
        and math.isfinite(prior_xy[0])
        and math.isfinite(prior_xy[1])
        and config.window_weight > 0.0
    ):
        half_w = max(2, int(round(config.window_size * config.downsample_scale * 0.5)))
        px = int(round(prior_xy[0]))
        py = int(round(prior_xy[1]))
        h, w = dif.shape
        x0 = max(0, px - half_w)
        x1 = min(w, px + half_w + 1)
        y0 = max(0, py - half_w)
        y1 = min(h, py + half_w + 1)
        outside_weight = float(1.0 - config.window_weight)
        weights = np.full(dif.shape, outside_weight, dtype=np.float32)
        if y1 > y0 and x1 > x0:
            weights[y0:y1, x0:x1] = 1.0
        dif = dif * weights

    peak_diff = float(dif.max()) if dif.size > 0 else 0.0
    if not math.isfinite(peak_diff) or peak_diff < config.min_pixel_diff:
        return ClassicFrameDetection(
            cx=math.nan,
            cy=math.nan,
            bbox_xyxy=(math.nan, math.nan, math.nan, math.nan),
            area_px=0.0,
            peak_diff=peak_diff,
            wire_fallback=False,
            empty_signal=True,
            diff_map=np.zeros_like(dif, dtype=np.float32),
        )

    if config.peak_fraction is not None:
        eff_cutoff = max(peak_diff * config.peak_fraction, config.min_pixel_diff)
    else:
        pct_cutoff = float(np.percentile(dif, config.percentile_threshold))
        eff_cutoff = max(pct_cutoff, config.min_pixel_diff)
    strict_mask = dif > eff_cutoff
    if np.any(strict_mask):
        thresh_dif = np.where(strict_mask, dif, 0.0).astype(np.float32)
    else:
        thresh_dif = np.where(dif >= eff_cutoff, dif, 0.0).astype(np.float32)

    wire_fallback = False
    if config.remove_wire and config.wire_kernel_size > 1:
        k_eff = max(1, int(round(config.wire_kernel_size * config.downsample_scale)))
        if k_eff > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_eff, k_eff))
            opened = cv2.morphologyEx(thresh_dif, cv2.MORPH_OPEN, kernel)
            if float(opened.sum()) > 0.0:
                thresh_dif = opened
            else:
                wire_fallback = True

    if config.keep_largest_component:
        bw = (thresh_dif > 0.0).astype(np.uint8)
        n_cc, cc_labels = cv2.connectedComponents(bw, connectivity=8)
        if n_cc > 2:
            masses = np.bincount(cc_labels.ravel(), weights=thresh_dif.ravel())
            masses[0] = -1.0
            best_cid = int(np.argmax(masses))
            thresh_dif = np.where(cc_labels == best_cid, thresh_dif, 0.0).astype(
                np.float32
            )

    nz_ys, nz_xs = np.nonzero(thresh_dif > 0.0)
    if len(nz_xs) == 0:
        return ClassicFrameDetection(
            cx=math.nan,
            cy=math.nan,
            bbox_xyxy=(math.nan, math.nan, math.nan, math.nan),
            area_px=0.0,
            peak_diff=peak_diff,
            wire_fallback=wire_fallback,
            empty_signal=True,
            diff_map=thresh_dif,
        )

    cx, cy = _weighted_center_of_mass(thresh_dif)
    bbox = (
        float(nz_xs.min()),
        float(nz_ys.min()),
        float(nz_xs.max()) + 1.0,
        float(nz_ys.max()) + 1.0,
    )
    return ClassicFrameDetection(
        cx=cx,
        cy=cy,
        bbox_xyxy=bbox,
        area_px=float(len(nz_xs)),
        peak_diff=peak_diff,
        wire_fallback=wire_fallback,
        empty_signal=False,
        diff_map=thresh_dif,
    )


def _proc_to_full_xy(
    x_proc: float,
    y_proc: float,
    *,
    crop_box: Optional[Tuple[int, int, int, int]],
    scale: float,
) -> Tuple[float, float]:
    if not (math.isfinite(x_proc) and math.isfinite(y_proc)):
        return (math.nan, math.nan)
    inv = 1.0 / scale if scale > 0.0 else 1.0
    cx0 = float(crop_box[0]) if crop_box is not None else 0.0
    cy0 = float(crop_box[1]) if crop_box is not None else 0.0
    return (cx0 + x_proc * inv, cy0 + y_proc * inv)


def _load_zones_and_exclusion(
    zone_file: Optional[Union[Path, str]],
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ],
    processed_hw: Tuple[int, int],
    *,
    crop_box: Optional[Tuple[int, int, int, int]],
    downsample_scale: float,
) -> Tuple[List[ZoneShapeSpec], Optional[np.ndarray]]:
    positive_zones: List[ZoneShapeSpec] = []
    excl_items: List[Union[ZoneShapeSpec, Sequence[Sequence[float]]]] = list(
        exclusion_polygons or []
    )
    if zone_file is not None:
        zf = Path(zone_file).expanduser().resolve()
        if zf.is_file():
            all_specs = load_zone_shapes(json.loads(zf.read_text(encoding="utf-8")))
            for sp in all_specs:
                if sp.is_exclusion_mask:
                    excl_items.append(sp)
                elif sp.is_zone:
                    positive_zones.append(sp)
    excl_mask = (
        rasterize_exclusion_masks(
            excl_items,
            processed_hw,
            crop_box=crop_box,
            downsample_scale=downsample_scale,
        )
        if excl_items
        else None
    )
    return positive_zones, excl_mask


def preview_classic_bgsub_frames(
    video_path: Union[Path, str],
    config: Optional[ClassicBgSubConfig] = None,
    *,
    num_examples: int = 4,
    seed: int = 0,
    zone_file: Optional[Union[Path, str]] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    output_png: Optional[Union[Path, str]] = None,
) -> List[ClassicPreviewSample]:
    """Evaluate classic bgsub localization on random frames for quick visual parameter QA."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    cfg = config if config is not None else ClassicBgSubConfig()

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {src}")
    try:
        ok0, f0 = cap.read()
        if not ok0 or f0 is None:
            raise ClassicBgSubError(f"Could not read frame 0 from {src}.")
        full_hw = (int(f0.shape[0]), int(f0.shape[1]))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        norm_crop = _normalize_crop_box(cfg.crop_box, full_hw)
        ref_source = (
            Path(cfg.reference_video).expanduser().resolve()
            if cfg.reference_video
            else src
        )
        use_external_ref = bool(cfg.reference_video) and ref_source != src
        ref_gray = compute_median_background(
            ref_source,
            num_frames=cfg.reference_num_frames,
            start_frame=0 if use_external_ref else cfg.start_frame,
            end_frame=None if use_external_ref else cfg.end_frame,
            frames=cfg.reference_frames,
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
            grayscale=True,
        )
        if cfg.blur_sigma > 0.0:
            ref_gray = cv2.GaussianBlur(
                ref_gray, (0, 0), sigmaX=cfg.blur_sigma, sigmaY=cfg.blur_sigma
            )

        _, excl_mask = _load_zones_and_exclusion(
            zone_file,
            exclusion_polygons,
            ref_gray.shape[:2],
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
        )

        s_idx = max(0, int(cfg.start_frame))
        e_idx = (
            min(total_frames, int(cfg.end_frame))
            if cfg.end_frame is not None
            else total_frames
        )
        if e_idx <= s_idx:
            e_idx = s_idx + 1
        rng = np.random.default_rng(int(seed))
        k = min(max(1, int(num_examples)), max(1, e_idx - s_idx))
        chosen = sorted(
            int(v) for v in rng.choice(np.arange(s_idx, e_idx), size=k, replace=False)
        )

        samples: List[ClassicPreviewSample] = []
        cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        for fidx in chosen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            gray = _preprocess_frame_gray(
                bgr,
                crop_box=norm_crop,
                downsample_scale=cfg.downsample_scale,
                blur_sigma=cfg.blur_sigma,
            )
            det = locate_subject_in_frame(
                gray, ref_gray, cfg, prior_xy=None, exclusion_mask=excl_mask
            )
            cx_full, cy_full = _proc_to_full_xy(
                det.cx, det.cy, crop_box=norm_crop, scale=cfg.downsample_scale
            )

            left = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            dmax = float(det.diff_map.max()) if det.diff_map.size else 0.0
            norm_d = (
                np.clip(np.rint((det.diff_map / dmax) * 255.0), 0, 255).astype(np.uint8)
                if dmax > 0.0
                else np.zeros_like(gray, dtype=np.uint8)
            )
            right = cv2.applyColorMap(norm_d, cmap)

            if math.isfinite(det.cx) and math.isfinite(det.cy):
                pt = (int(round(det.cx)), int(round(det.cy)))
                cv2.drawMarker(left, pt, (50, 50, 255), cv2.MARKER_CROSS, 16, 2)
                cv2.drawMarker(right, pt, (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(
                left,
                f"Frame {fidx}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                right,
                f"Diff (peak={det.peak_diff:.1f})",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            pair = np.hstack([left, right])
            samples.append(
                ClassicPreviewSample(
                    frame_index=fidx,
                    cx_full=cx_full,
                    cy_full=cy_full,
                    peak_diff=det.peak_diff,
                    wire_fallback=det.wire_fallback,
                    empty_signal=det.empty_signal,
                    side_by_side_bgr=pair,
                )
            )
    finally:
        cap.release()

    if output_png is not None and samples:
        grid = np.vstack([s.side_by_side_bgr for s in samples])
        save_image_atomically(grid, output_png)
    return samples


def summarize_classic_tracking_by_epochs(
    result: ClassicTrackingResult,
    epochs: Union[str, Path, Mapping[str, Any], Sequence[Any]],
    *,
    timestamps: Optional[FrameTimestamps] = None,
) -> List[Dict[str, Any]]:
    """Summarize distance traveled and zone occupancy proportion per named epoch."""
    specs = parse_epoch_specs(epochs)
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

    rows: List[Dict[str, Any]] = []
    for ep in resolved:
        mask = (result.frame_indices >= ep.start_frame) & (
            result.frame_indices < ep.end_frame
        )
        n_obs = int(np.count_nonzero(mask))
        dist_px = float(np.nansum(result.distance_px[mask])) if n_obs > 0 else 0.0
        dist_cm = (
            float(np.nansum(result.distance_cm[mask]))
            if (result.distance_cm is not None and n_obs > 0)
            else None
        )
        row: Dict[str, Any] = {
            "file": Path(result.video_path).name,
            "instance_name": result.instance_name,
            "epoch": ep.name,
            "start_frame": ep.start_frame,
            "end_frame": ep.end_frame,
            "start_s": round(ep.start_s, 6),
            "end_s": round(ep.end_s, 6),
            "observed_frames": n_obs,
            "distance_px": round(dist_px, 4),
            "distance_cm": round(dist_cm, 4) if dist_cm is not None else None,
        }
        for z_lbl in result.zone_labels:
            z_mask = result.zone_membership.get(z_lbl)
            if z_mask is not None and n_obs > 0:
                row[f"zone_pct__{z_lbl}"] = round(
                    float(np.mean(z_mask[mask])) * 100.0, 4
                )
            else:
                row[f"zone_pct__{z_lbl}"] = 0.0
        rows.append(row)
    return rows


def track_video_classic_bgsub(
    video_path: Union[Path, str],
    config: Optional[ClassicBgSubConfig] = None,
    *,
    zone_file: Optional[Union[Path, str]] = None,
    exclusion_polygons: Optional[
        Sequence[Union[ZoneShapeSpec, Sequence[Sequence[float]]]]
    ] = None,
    px_per_cm: Optional[float] = None,
    calibration: Optional[Union[PlanarCalibration, Path, str]] = None,
    timestamps: Optional[Union[FrameTimestamps, Path, str]] = None,
    epochs: Optional[Sequence[Any]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> ClassicTrackingResult:
    """Track a single animal across a video using median background subtraction (CPU-only)."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    cfg = config if config is not None else ClassicBgSubConfig()

    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None:
        ts_obj = load_frame_timestamps_csv(timestamps)

    plan_cal: Optional[PlanarCalibration] = None
    if isinstance(calibration, PlanarCalibration):
        plan_cal = calibration
    elif calibration is not None or px_per_cm is not None:
        plan_cal = resolve_planar_calibration(
            px_per_cm=px_per_cm,
            calibration=calibration,
        )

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

        ret0, first_bgr = cap.read()
        if not ret0 or first_bgr is None:
            raise ClassicBgSubError(
                f"Unable to read start frame {start_idx} from {src}."
            )
        full_hw = (int(first_bgr.shape[0]), int(first_bgr.shape[1]))
        norm_crop = _normalize_crop_box(cfg.crop_box, full_hw)

        # Build median reference (full BGR for visual QC + cropped/scaled gray for tracking)
        ref_src = (
            Path(cfg.reference_video).expanduser().resolve()
            if cfg.reference_video
            else src
        )
        use_external_ref = bool(cfg.reference_video) and ref_src != src
        ref_bgr_full = compute_median_background(
            ref_src,
            num_frames=cfg.reference_num_frames,
            start_frame=0 if use_external_ref else cfg.start_frame,
            end_frame=None if use_external_ref else cfg.end_frame,
            frames=cfg.reference_frames,
            crop_box=None,
            downsample_scale=1.0,
            grayscale=False,
        )
        if ref_bgr_full.shape[:2] != full_hw:
            raise ClassicBgSubError(
                f"Reference video resolution {ref_bgr_full.shape[:2]} does not match "
                f"target video resolution {full_hw}."
            )
        ref_gray = _preprocess_frame_gray(
            ref_bgr_full,
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
            blur_sigma=cfg.blur_sigma,
        )
        proc_hw = (int(ref_gray.shape[0]), int(ref_gray.shape[1]))

        positive_zones, excl_mask = _load_zones_and_exclusion(
            zone_file,
            exclusion_polygons,
            proc_hw,
            crop_box=norm_crop,
            downsample_scale=cfg.downsample_scale,
        )

        # Open a fresh capture for the sequential pass so codecs with unreliable
        # rewind-to-0 seeking start cleanly without skipping or duplicating frame 0.
        cap.release()
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to reopen video file for tracking: {src}")
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        frame_list: List[int] = []
        xs_full: List[float] = []
        ys_full: List[float] = []
        bboxes_full: List[Tuple[float, float, float, float]] = []
        areas_full: List[float] = []

        prior_proc: Optional[Tuple[float, float]] = None
        consecutive_empty = 0
        wire_fallback_frames = 0
        empty_signal_frames = 0
        est_total = (
            max(1, end_limit - start_idx)
            if end_limit is not None
            else max(1, total_reported - start_idx)
        )
        inv_scale = 1.0 / cfg.downsample_scale
        area_scale = inv_scale * inv_scale
        cur_idx = start_idx

        while True:
            if cancel_check is not None and cancel_check():
                warnings.append("Classic bgsub tracking cancelled before end of video.")
                break
            if end_limit is not None and cur_idx >= end_limit:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break

            gray = _preprocess_frame_gray(
                bgr,
                crop_box=norm_crop,
                downsample_scale=cfg.downsample_scale,
                blur_sigma=cfg.blur_sigma,
            )
            det = locate_subject_in_frame(
                gray,
                ref_gray,
                cfg,
                prior_xy=prior_proc,
                exclusion_mask=excl_mask,
            )
            if det.wire_fallback:
                wire_fallback_frames += 1
            if det.empty_signal:
                empty_signal_frames += 1
                consecutive_empty += 1
                # Release stale prior after prolonged disappearance so subject re-acquires cleanly
                if consecutive_empty >= 5:
                    prior_proc = None
            else:
                consecutive_empty = 0
                prior_proc = (det.cx, det.cy)

            cx_f, cy_f = _proc_to_full_xy(
                det.cx, det.cy, crop_box=norm_crop, scale=cfg.downsample_scale
            )
            x1_f, y1_f = _proc_to_full_xy(
                det.bbox_xyxy[0],
                det.bbox_xyxy[1],
                crop_box=norm_crop,
                scale=cfg.downsample_scale,
            )
            x2_f, y2_f = _proc_to_full_xy(
                det.bbox_xyxy[2],
                det.bbox_xyxy[3],
                crop_box=norm_crop,
                scale=cfg.downsample_scale,
            )
            frame_list.append(cur_idx)
            xs_full.append(cx_f)
            ys_full.append(cy_f)
            bboxes_full.append((x1_f, y1_f, x2_f, y2_f))
            areas_full.append(det.area_px * area_scale)
            cur_idx += 1

            if progress_callback is not None and (len(frame_list) % 25 == 0):
                progress_callback(
                    len(frame_list),
                    est_total,
                    f"Tracking classic bgsub ({len(frame_list)}/{est_total})",
                )
    finally:
        cap.release()

    if wire_fallback_frames > 0:
        warnings.append(
            f"wire_kernel_size={cfg.wire_kernel_size} eroded signal to zero on "
            f"{wire_fallback_frames} frame(s); fell back to un-opened difference map."
        )
    if empty_signal_frames > 0:
        warnings.append(
            f"{empty_signal_frames} frame(s) fell below min_pixel_diff={cfg.min_pixel_diff}."
        )

    frame_arr = np.asarray(frame_list, dtype=np.int64)
    xs_arr = np.asarray(xs_full, dtype=np.float64)
    ys_arr = np.asarray(ys_full, dtype=np.float64)
    bbox_arr = (
        np.asarray(bboxes_full, dtype=np.float64)
        if bboxes_full
        else np.empty((0, 4), dtype=np.float64)
    )
    area_arr = np.asarray(areas_full, dtype=np.float64)

    if ts_obj is not None:
        ts_arr = ts_obj.time_for_frames(frame_arr, fallback_fps=eff_fps)
    else:
        ts_arr = frame_arr.astype(np.float64) / eff_fps

    dist_px = np.zeros(len(frame_arr), dtype=np.float64)
    for i in range(1, len(frame_arr)):
        if (
            math.isfinite(xs_arr[i])
            and math.isfinite(ys_arr[i])
            and math.isfinite(xs_arr[i - 1])
            and math.isfinite(ys_arr[i - 1])
        ):
            dist_px[i] = math.hypot(
                xs_arr[i] - xs_arr[i - 1], ys_arr[i] - ys_arr[i - 1]
            )
    total_dist_px = float(np.nansum(dist_px))

    dist_cm: Optional[np.ndarray] = None
    total_dist_cm: Optional[float] = None
    if plan_cal is not None:
        valid_xy = np.isfinite(xs_arr) & np.isfinite(ys_arr)
        cm_x = np.full(len(frame_arr), np.nan, dtype=np.float64)
        cm_y = np.full(len(frame_arr), np.nan, dtype=np.float64)
        if np.any(valid_xy):
            px_cm_x, px_cm_y = plan_cal.project_points(
                xs_arr[valid_xy], ys_arr[valid_xy]
            )
            cm_x[valid_xy] = px_cm_x
            cm_y[valid_xy] = px_cm_y
        dist_cm = np.zeros(len(frame_arr), dtype=np.float64)
        for i in range(1, len(frame_arr)):
            if (
                math.isfinite(cm_x[i])
                and math.isfinite(cm_y[i])
                and math.isfinite(cm_x[i - 1])
                and math.isfinite(cm_y[i - 1])
            ):
                dist_cm[i] = math.hypot(cm_x[i] - cm_x[i - 1], cm_y[i] - cm_y[i - 1])
        total_dist_cm = float(np.nansum(dist_cm))

    zone_membership: Dict[str, np.ndarray] = {}
    zone_labels: List[str] = []
    for z_spec in positive_zones:
        z_lbl = z_spec.display_label
        zone_membership[z_lbl] = zone_shape_covers_points_xy(z_spec, xs_arr, ys_arr)
        zone_labels.append(z_lbl)

    prelim = ClassicTrackingResult(
        video_path=str(src),
        instance_name=cfg.instance_name,
        fps=eff_fps,
        full_shape_hw=full_hw,
        processed_shape_hw=proc_hw,
        crop_box=norm_crop,
        config=cfg,
        reference_gray=ref_gray,
        reference_bgr=ref_bgr_full,
        frame_indices=frame_arr,
        timestamps_s=ts_arr,
        xs=xs_arr,
        ys=ys_arr,
        bboxes_xyxy=bbox_arr,
        areas_px=area_arr,
        distance_px=dist_px,
        distance_cm=dist_cm,
        total_distance_px=total_dist_px,
        total_distance_cm=total_dist_cm,
        zone_membership=zone_membership,
        zone_labels=tuple(zone_labels),
        epoch_summaries=(),
        wire_fallback_frames=wire_fallback_frames,
        empty_signal_frames=empty_signal_frames,
        warnings=tuple(warnings),
    )

    if epochs:
        ep_rows = summarize_classic_tracking_by_epochs(
            prelim, epochs, timestamps=ts_obj
        )
        return ClassicTrackingResult(
            video_path=prelim.video_path,
            instance_name=prelim.instance_name,
            fps=prelim.fps,
            full_shape_hw=prelim.full_shape_hw,
            processed_shape_hw=prelim.processed_shape_hw,
            crop_box=prelim.crop_box,
            config=prelim.config,
            reference_gray=prelim.reference_gray,
            reference_bgr=prelim.reference_bgr,
            frame_indices=prelim.frame_indices,
            timestamps_s=prelim.timestamps_s,
            xs=prelim.xs,
            ys=prelim.ys,
            bboxes_xyxy=prelim.bboxes_xyxy,
            areas_px=prelim.areas_px,
            distance_px=prelim.distance_px,
            distance_cm=prelim.distance_cm,
            total_distance_px=prelim.total_distance_px,
            total_distance_cm=prelim.total_distance_cm,
            zone_membership=prelim.zone_membership,
            zone_labels=prelim.zone_labels,
            epoch_summaries=tuple(ep_rows),
            wire_fallback_frames=prelim.wire_fallback_frames,
            empty_signal_frames=prelim.empty_signal_frames,
            warnings=prelim.warnings,
        )
    return prelim


def write_classic_tracking_bundle(
    result: ClassicTrackingResult,
    output_dir: Union[Path, str],
    *,
    zone_file: Optional[Union[Path, str]] = None,
    write_qc_visuals: bool = True,
    write_qa_video: bool = False,
    qa_max_frames: int = 300,
) -> Dict[str, str]:
    """Write standard Annolid tracking CSV, JSON summary, optional epochs CSV, and visual QC PNGs."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(result.video_path).stem
    artifacts: Dict[str, str] = {}

    # 1. Standard Annolid-compatible tracking CSV
    csv_buf = io.StringIO()
    headers = [
        "frame_number",
        "timestamp_s",
        "instance_name",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "area",
        "distance_px",
    ]
    if result.distance_cm is not None:
        headers.append("distance_cm")
    for z_lbl in result.zone_labels:
        headers.append(z_lbl)

    writer = csv.writer(csv_buf)
    writer.writerow(headers)
    for i in range(result.frame_count):
        cx = float(result.xs[i])
        cy = float(result.ys[i])
        x1, y1, x2, y2 = (float(v) for v in result.bboxes_xyxy[i])
        row: List[Any] = [
            int(result.frame_indices[i]),
            f"{float(result.timestamps_s[i]):.6f}",
            result.instance_name,
            f"{x1:.2f}" if math.isfinite(x1) else "",
            f"{y1:.2f}" if math.isfinite(y1) else "",
            f"{x2:.2f}" if math.isfinite(x2) else "",
            f"{y2:.2f}" if math.isfinite(y2) else "",
            f"{cx:.3f}" if math.isfinite(cx) else "",
            f"{cy:.3f}" if math.isfinite(cy) else "",
            f"{float(result.areas_px[i]):.2f}",
            f"{float(result.distance_px[i]):.4f}",
        ]
        if result.distance_cm is not None:
            row.append(f"{float(result.distance_cm[i]):.4f}")
        for z_lbl in result.zone_labels:
            row.append(1 if bool(result.zone_membership[z_lbl][i]) else 0)
        writer.writerow(row)

    tracking_csv = out_root / f"{stem}_tracking.csv"
    atomic_write_text(tracking_csv, csv_buf.getvalue(), encoding="utf-8")
    artifacts["tracking_csv"] = str(tracking_csv)

    # 2. Epoch summary CSV
    if result.epoch_summaries:
        ep_buf = io.StringIO()
        ep_keys = list(result.epoch_summaries[0].keys())
        epw = csv.DictWriter(ep_buf, fieldnames=ep_keys)
        epw.writeheader()
        for r in result.epoch_summaries:
            epw.writerow(r)
        epochs_csv = out_root / f"{stem}_classic_epochs.csv"
        atomic_write_text(epochs_csv, ep_buf.getvalue(), encoding="utf-8")
        artifacts["epochs_csv"] = str(epochs_csv)

    # 3. Spatial QC visuals on median reference
    if write_qc_visuals:
        traj_map = {result.instance_name: result.trajectory_points()}
        trace_png = out_root / f"{stem}_trace_on_background.png"
        heat_png = out_root / f"{stem}_occupancy_heatmap.png"
        render_trajectory_on_background(
            result.reference_bgr,
            traj_map,
            zone_file=zone_file,
            title=f"{stem} — Classic BgSub Trace",
            output_path=trace_png,
        )
        render_occupancy_heatmap(
            result.reference_bgr.shape[:2],
            traj_map,
            background=result.reference_bgr,
            title=f"{stem} — Occupancy Heatmap",
            output_path=heat_png,
        )
        artifacts["trace_on_background_png"] = str(trace_png)
        artifacts["occupancy_heatmap_png"] = str(heat_png)

    # 4. Optional QA overlay clip
    if write_qa_video and result.frame_count > 0:
        qa_mp4 = out_root / f"{stem}_classic_qa.mp4"
        _export_classic_qa_clip(result, qa_mp4, max_frames=qa_max_frames)
        artifacts["qa_video"] = str(qa_mp4)

    # 5. Summary JSON
    summary_json = out_root / f"{stem}_classic_summary.json"
    payload = result.to_summary_dict()
    payload["artifacts"] = dict(artifacts)
    atomic_write_json(summary_json, payload, indent=2)
    artifacts["summary_json"] = str(summary_json)
    return artifacts


def _export_classic_qa_clip(
    result: ClassicTrackingResult,
    output_path: Path,
    *,
    max_frames: int = 300,
) -> Path:
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(result.video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open video for classic QA clip: {result.video_path}"
        )
    try:
        start_f = int(result.frame_indices[0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        h, w = result.full_shape_hw
        limit = min(result.frame_count, max(1, int(max_frames)))
        with atomic_video_writer(
            dst,
            fps=max(1.0, float(result.fps)),
            frame_size_wh=(w, h),
        ) as writer:
            for i in range(limit):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cx, cy = float(result.xs[i]), float(result.ys[i])
                if math.isfinite(cx) and math.isfinite(cy):
                    cv2.drawMarker(
                        frame,
                        (int(round(cx)), int(round(cy))),
                        (40, 220, 255),
                        cv2.MARKER_CROSS,
                        18,
                        2,
                    )
                cv2.putText(
                    frame,
                    f"f={int(result.frame_indices[i])} d={float(result.distance_px[i]):.1f}px",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(frame)
    finally:
        cap.release()
    return dst


def run_batch_classic_bgsub(
    video_paths: Sequence[Union[Path, str]],
    config: Optional[ClassicBgSubConfig] = None,
    output_dir: Union[Path, str] = ".",
    *,
    zone_file: Optional[Union[Path, str]] = None,
    px_per_cm: Optional[float] = None,
    calibration: Optional[Union[PlanarCalibration, Path, str]] = None,
    epochs: Optional[Sequence[Any]] = None,
    write_contact_sheet_png: bool = True,
) -> Dict[str, Any]:
    """Batch-track multiple videos with classic bgsub and build a unified CSV + visual QC contact sheet."""
    if not video_paths:
        raise ClassicBgSubError(
            "At least one video path is required for batch tracking."
        )
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = config if config is not None else ClassicBgSubConfig()

    session_summaries: List[Dict[str, Any]] = []
    batch_rows: List[Dict[str, Any]] = []
    qc_entries: List[BatchSpatialQCEntry] = []

    for vpath in video_paths:
        src = Path(vpath).expanduser().resolve()
        sub_dir = out_root / src.stem
        res = track_video_classic_bgsub(
            src,
            cfg,
            zone_file=zone_file,
            px_per_cm=px_per_cm,
            calibration=calibration,
            epochs=epochs,
        )
        arts = write_classic_tracking_bundle(
            res, sub_dir, zone_file=zone_file, write_qc_visuals=True
        )
        summary = res.to_summary_dict()
        summary["artifacts"] = arts
        session_summaries.append(summary)

        if res.epoch_summaries:
            batch_rows.extend(res.epoch_summaries)
        else:
            row: Dict[str, Any] = {
                "file": src.name,
                "instance_name": res.instance_name,
                "epoch": "all",
                "observed_frames": res.frame_count,
                "distance_px": round(res.total_distance_px, 4),
                "distance_cm": (
                    round(res.total_distance_cm, 4)
                    if res.total_distance_cm is not None
                    else None
                ),
            }
            for z_lbl in res.zone_labels:
                row[f"zone_pct__{z_lbl}"] = round(
                    float(np.mean(res.zone_membership[z_lbl])) * 100.0, 4
                )
            batch_rows.append(row)

        status = "WARN" if res.warnings else "PASS"
        metrics: Dict[str, Any] = {
            "Frames": res.frame_count,
            "Distance (px)": f"{res.total_distance_px:.1f}",
        }
        if res.total_distance_cm is not None:
            metrics["Distance (cm)"] = f"{res.total_distance_cm:.1f}"
        if res.wire_fallback_frames > 0:
            metrics["Wire Fallbacks"] = res.wire_fallback_frames
        qc_entries.append(
            BatchSpatialQCEntry(
                session_id=src.name,
                trace_image_path=arts["trace_on_background_png"],
                heatmap_image_path=arts["occupancy_heatmap_png"],
                status=status,
                metrics=metrics,
                warnings=res.warnings,
            )
        )

    batch_csv = out_root / "batch_classic_summary.csv"
    if batch_rows:
        all_keys: List[str] = []
        for row in batch_rows:
            for k in row.keys():
                if k not in all_keys:
                    all_keys.append(k)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=all_keys)
        writer.writeheader()
        for row in batch_rows:
            writer.writerow(row)
        atomic_write_text(batch_csv, buf.getvalue(), encoding="utf-8")

    sheet_arts = build_batch_spatial_qc_contact_sheet(
        qc_entries,
        out_root / "batch_qc_contact_sheet.html",
        title="Annolid Classic BgSub Batch Spatial QC Contact Sheet",
        output_png=(out_root / "batch_qc_contact_sheet.png")
        if write_contact_sheet_png
        else None,
    )

    manifest = {
        "schema": "classic_bgsub_batch/v1",
        "output_dir": str(out_root),
        "video_count": len(session_summaries),
        "batch_summary_csv": str(batch_csv),
        **sheet_arts,
        "sessions": session_summaries,
    }
    manifest_json = out_root / "batch_classic_manifest.json"
    atomic_write_json(manifest_json, manifest, indent=2)
    manifest["manifest_json"] = str(manifest_json)
    return manifest
