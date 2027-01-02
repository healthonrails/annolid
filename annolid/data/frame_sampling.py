"""Smart video frame extraction (uniform, k-means visual diversity) and active-learning pose outlier sampling.

Bridges the major frame-selection workflows from DeepLabCut (k-means clustering,
uniform extraction, outlier frame extraction) and SLEAP (visual diversity
sampling and human-in-the-loop refinement queues) cleanly into Annolid.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
from statistics import median
import tempfile
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import cv2
import numpy as np

from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.core.media.video import CV2Video, read_capture_frame_bgr
from annolid.datasets._utils import sanitize_filename_component
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.video_probe import open_video_capture, probe_capture_metadata

_ALLOWED_IMAGE_FORMATS = frozenset({"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"})


def _ensure_bgr_u8(frame: np.ndarray) -> Optional[np.ndarray]:
    """Normalize a non-empty 2D/3D frame into contiguous 3-channel uint8 BGR."""
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim not in (2, 3):
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(
            np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0), 0, 255
        ).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    ch = int(arr.shape[2])
    if ch == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if ch == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if ch >= 3:
        return np.ascontiguousarray(arr[:, :, :3])
    return None


def _atomic_imwrite_frame(out_path: Path, frame: np.ndarray) -> bool:
    """Atomically write an image frame to ``out_path`` via sibling temp file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix or ".png"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=f".tmp{suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        ok = bool(cv2.imwrite(str(tmp_path), frame))
        if not ok:
            return False
        os.replace(tmp_path, out_path)
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from annolid.annotation.pose_interop.model import PoseDataset, PoseFrame

__all__ = [
    "FrameExtractionResult",
    "OutlierFrameScore",
    "OutlierExtractionResult",
    "select_uniform_frame_indices",
    "select_kmeans_frame_indices",
    "select_farthest_point_indices",
    "select_hybrid_frame_indices",
    "select_flow_frame_indices",
    "select_keyframe_indices",
    "discover_labeled_frame_indices",
    "extract_frames_smart",
    "score_pose_outlier_frames",
    "select_diverse_outlier_frames",
    "extract_pose_outlier_frames",
]


@dataclass(frozen=True)
class FrameExtractionResult:
    """Summary of smart video frame extraction."""

    video_path: str
    output_dir: str
    algo: str
    total_video_frames: int
    selected_indices: Tuple[int, ...]
    saved_paths: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "algo": self.algo,
            "total_video_frames": int(self.total_video_frames),
            "num_extracted": len(self.saved_paths),
            "selected_indices": list(self.selected_indices),
            "saved_paths": list(self.saved_paths),
        }


@dataclass(frozen=True)
class OutlierFrameScore:
    """Ranked anomaly / uncertainty score for a single pose frame."""

    frame_index: int
    video_index: int
    total_score: float
    low_conf_count: int
    min_confidence: Optional[float]
    jump_count: int
    max_jump_px: float
    bone_outlier_count: int
    missing_keypoint_count: int
    instance_count: int
    reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "video_index": int(self.video_index),
            "total_score": round(float(self.total_score), 6),
            "low_conf_count": int(self.low_conf_count),
            "min_confidence": (
                round(float(self.min_confidence), 6)
                if self.min_confidence is not None
                else None
            ),
            "jump_count": int(self.jump_count),
            "max_jump_px": round(float(self.max_jump_px), 4),
            "bone_outlier_count": int(self.bone_outlier_count),
            "missing_keypoint_count": int(self.missing_keypoint_count),
            "instance_count": int(self.instance_count),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class OutlierExtractionResult:
    """Summary of active-learning outlier frame extraction."""

    source_path: str
    video_path: str
    output_dir: str
    frames_evaluated: int
    outliers_found: int
    frames_extracted: int
    selected_frames: Tuple[OutlierFrameScore, ...]
    saved_images: Tuple[str, ...]
    manifest_path: str
    pose_schema_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "frames_evaluated": int(self.frames_evaluated),
            "outliers_found": int(self.outliers_found),
            "frames_extracted": int(self.frames_extracted),
            "selected_frames": [item.to_dict() for item in self.selected_frames],
            "saved_images": list(self.saved_images),
            "manifest_path": self.manifest_path,
            "pose_schema_path": self.pose_schema_path,
        }


def select_uniform_frame_indices(
    total_frames: int,
    num_frames: int,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> List[int]:
    """Select ``num_frames`` evenly spaced frame indices in ``[start_frame, end_frame]``."""
    n_total = max(0, int(total_frames))
    if n_total == 0:
        return []
    raw_lo = int(start_frame)
    if raw_lo >= n_total:
        return []
    lo = max(0, raw_lo)
    if end_frame is None or int(end_frame) < 0:
        hi = n_total - 1
    else:
        raw_hi = min(int(end_frame), n_total - 1)
        if raw_hi < lo:
            return []
        hi = raw_hi
    span = hi - lo + 1
    if num_frames == -1 or num_frames >= span:
        return list(range(lo, hi + 1))
    k = int(num_frames)
    if k <= 0:
        return []
    if k == 1:
        return [(lo + hi) // 2]
    indices = [int(round(lo + i * (hi - lo) / float(k - 1))) for i in range(k)]
    # Deduplicate while preserving order.
    seen: set[int] = set()
    out: List[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _frame_visual_descriptor(
    frame_bgr: np.ndarray, *, resize_width: int = 48
) -> np.ndarray:
    """Compute a compact spatial appearance + edge descriptor for k-means diversity clustering."""
    bgr = _ensure_bgr_u8(frame_bgr)
    if bgr is None:
        return np.zeros((1,), dtype=np.float32)
    h, w = bgr.shape[:2]
    target_w = max(16, int(resize_width))
    target_h = max(16, int(round(h * (target_w / float(max(w, 1))))))
    small = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    feat = np.concatenate([lab.reshape(-1), (grad_mag * 1.5).reshape(-1)], axis=0)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-8:
        feat = feat / norm
    return feat


def _frame_quality_metrics(frame_bgr: np.ndarray) -> Tuple[float, float]:
    """Return ``(sharpness_laplacian_var, mean_luma_0_255)`` on a downsampled thumbnail."""
    bgr = _ensure_bgr_u8(frame_bgr)
    if bgr is None:
        return 0.0, 0.0
    h, w = bgr.shape[:2]
    scale_w = min(w, 160)
    if scale_w < w and w > 0:
        scale_h = max(16, int(round(h * (scale_w / float(w)))))
        thumb = cv2.resize(bgr, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    else:
        thumb = bgr
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(lap.var())
    mean_luma = float(np.mean(gray))
    return sharpness, mean_luma


def _compute_foreground_visual_features(
    thumbnails_bgr: Sequence[np.ndarray],
    *,
    foreground_weight: float = 1.5,
    appearance_weight: float = 0.85,
    edge_weight: float = 1.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute foreground-aware spatial LAB + edge descriptors and motion scores.

    Estimates a static median background across up to 40 evenly-spaced thumbnails
    so fixed-camera arena setups focus diversity on the moving animal(s) rather
    than static background pixels.
    """
    n = len(thumbnails_bgr)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    labs: List[np.ndarray] = []
    grays: List[np.ndarray] = []
    ref_shape: Optional[Tuple[int, int]] = None
    for thumb in thumbnails_bgr:
        bgr = _ensure_bgr_u8(thumb)
        if bgr is None:
            if ref_shape is None:
                bgr = np.zeros((32, 32, 3), dtype=np.uint8)
            else:
                bgr = np.zeros((ref_shape[0], ref_shape[1], 3), dtype=np.uint8)
        if ref_shape is None:
            ref_shape = (int(bgr.shape[0]), int(bgr.shape[1]))
        elif bgr.shape[:2] != ref_shape:
            bgr = cv2.resize(
                bgr, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_AREA
            )
        labs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0)
        grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)

    # Estimate static background from up to 40 evenly-spaced samples.
    bg_indices = select_uniform_frame_indices(n, min(n, 40))
    bg_stack = np.stack([labs[i] for i in bg_indices], axis=0)
    bg_lab = np.median(bg_stack, axis=0).astype(np.float32, copy=False)

    motion_scores = np.zeros((n,), dtype=np.float32)
    descriptors: List[np.ndarray] = []
    w_fg = max(0.0, float(foreground_weight))
    w_app = max(0.0, float(appearance_weight))
    w_edge = max(0.0, float(edge_weight))

    for i in range(n):
        lab = labs[i]
        gray = grays[i]
        if i > 0:
            motion_scores[i] = float(np.mean(np.abs(gray - grays[i - 1])))

        fg_diff = np.linalg.norm(lab - bg_lab, axis=2).reshape(-1)
        fg_norm = float(np.linalg.norm(fg_diff))
        if fg_norm > 1e-6:
            fg_diff = (fg_diff / fg_norm) * w_fg
        else:
            fg_diff = np.zeros_like(fg_diff)

        app_vec = lab.reshape(-1)
        app_norm = float(np.linalg.norm(app_vec))
        if app_norm > 1e-6:
            app_vec = (app_vec / app_norm) * w_app

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_vec = np.sqrt(gx * gx + gy * gy).reshape(-1)
        grad_norm = float(np.linalg.norm(grad_vec))
        if grad_norm > 1e-6:
            grad_vec = (grad_vec / grad_norm) * w_edge

        feat = np.concatenate([fg_diff, app_vec, grad_vec], axis=0).astype(
            np.float32, copy=False
        )
        total_norm = float(np.linalg.norm(feat))
        if total_norm > 1e-8:
            feat = feat / total_norm
        descriptors.append(feat)

    if n > 1:
        motion_scores[0] = motion_scores[1]
    return np.stack(descriptors, axis=0), motion_scores


def _normalize_feature_matrix(features: np.ndarray) -> np.ndarray:
    mat = np.asarray(features, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1) if mat.size > 0 else mat.reshape(0, 0)
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return mat
    if not np.isfinite(mat).all():
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    return (mat / safe_norms).astype(np.float32, copy=False)


def _kmeans_cluster_medoids(
    features: np.ndarray,
    k: int,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    min_frame_gap: int = 0,
    max_iter: int = 25,
    seed: int = 42,
    already_selected_rows: Sequence[int] = (),
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Deterministic k-means++ returning ``(medoid_rows, labels, centroids)``."""
    feat = np.asarray(features, dtype=np.float32)
    if feat.ndim != 2 or feat.shape[0] == 0 or k <= 0:
        return [], np.zeros((0,), dtype=np.int32), np.zeros((0, 0), dtype=np.float32)
    if not np.isfinite(feat).all():
        feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = int(feat.shape[0])
    if frame_indices is not None and len(frame_indices) != n_samples:
        raise ValueError(
            f"frame_indices length ({len(frame_indices)}) must match features rows ({n_samples})."
        )
    k_eff = min(int(k), n_samples)
    if k_eff >= n_samples:
        return (
            list(range(n_samples)),
            np.arange(n_samples, dtype=np.int32),
            feat.astype(np.float32, copy=True),
        )

    rng = np.random.default_rng(int(seed))
    centroids = np.empty((k_eff, feat.shape[1]), dtype=np.float32)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = feat[first_idx]
    min_sq_dist = np.sum((feat - centroids[0]) ** 2, axis=1)

    for c_idx in range(1, k_eff):
        total = float(np.sum(min_sq_dist))
        if not math.isfinite(total) or total <= 1e-12:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = np.clip(min_sq_dist, 0.0, None)
            psum = float(np.sum(probs))
            if not math.isfinite(psum) or psum <= 1e-12:
                next_idx = int(rng.integers(0, n_samples))
            else:
                next_idx = int(rng.choice(n_samples, p=probs / psum))
        centroids[c_idx] = feat[next_idx]
        d_new = np.sum((feat - centroids[c_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, d_new)

    labels = np.zeros(n_samples, dtype=np.int32)
    for _ in range(max(1, int(max_iter))):
        new_labels = np.empty(n_samples, dtype=np.int32)
        chunk = 256
        c_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
        for start in range(0, n_samples, chunk):
            end = min(start + chunk, n_samples)
            f_chunk = feat[start:end]
            f_sq = np.sum(f_chunk * f_chunk, axis=1, keepdims=True)
            dists = f_sq + c_sq - 2.0 * (f_chunk @ centroids.T)
            new_labels[start:end] = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        reassigned_rows: set[int] = set()
        for c_idx in range(k_eff):
            members = np.where(labels == c_idx)[0]
            if members.size > 0:
                centroids[c_idx] = np.mean(feat[members], axis=0)
            else:
                assigned_centroids = centroids[labels]
                err = np.sum((feat - assigned_centroids) ** 2, axis=1)
                if reassigned_rows:
                    for r_idx in reassigned_rows:
                        err[r_idx] = -1.0
                farthest = int(np.argmax(err))
                reassigned_rows.add(farthest)
                centroids[c_idx] = feat[farthest]
                labels[farthest] = c_idx

    gap = max(0, int(min_frame_gap))
    fidx_arr = (
        np.asarray(frame_indices, dtype=np.int64)
        if frame_indices is not None
        else np.arange(n_samples, dtype=np.int64)
    )

    preselected = {int(r) for r in already_selected_rows if 0 <= int(r) < n_samples}
    chosen: List[int] = []
    chosen_set: set[int] = set(preselected)
    gap_blocked = np.zeros(n_samples, dtype=bool)
    if gap > 0 and preselected:
        for r in preselected:
            gap_blocked |= np.abs(fidx_arr - fidx_arr[r]) < gap

    # Process larger clusters first so major modes claim their best medoids.
    cluster_order = sorted(
        range(k_eff),
        key=lambda c: -int(np.sum(labels == c)),
    )
    for c_idx in cluster_order:
        members = np.where(labels == c_idx)[0]
        if members.size == 0:
            continue
        dists = np.sum((feat[members] - centroids[c_idx]) ** 2, axis=1)
        ranked = members[np.argsort(dists)]
        picked: Optional[int] = None
        for row in ranked.tolist():
            if row in chosen_set:
                continue
            if gap > 0 and bool(gap_blocked[row]):
                continue
            picked = int(row)
            break
        if picked is None:
            for row in ranked.tolist():
                if row not in chosen_set:
                    picked = int(row)
                    break
        if picked is not None:
            chosen.append(picked)
            chosen_set.add(picked)
            if gap > 0:
                gap_blocked |= np.abs(fidx_arr - fidx_arr[picked]) < gap

    if len(chosen) < k_eff:
        for idx in range(n_samples):
            if idx in chosen_set:
                continue
            if gap > 0 and bool(gap_blocked[idx]):
                continue
            chosen.append(idx)
            chosen_set.add(idx)
            if gap > 0:
                gap_blocked |= np.abs(fidx_arr - fidx_arr[idx]) < gap
            if len(chosen) >= k_eff:
                break

    if len(chosen) < k_eff:
        for idx in range(n_samples):
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
                if len(chosen) >= k_eff:
                    break

    return sorted(chosen), labels, centroids


def _kmeans_medoid_indices(
    features: np.ndarray,
    k: int,
    *,
    max_iter: int = 25,
    seed: int = 42,
) -> List[int]:
    """Deterministic pure-NumPy k-means++ clustering returning closest-to-centroid medoid rows."""
    chosen, _labels, _centroids = _kmeans_cluster_medoids(
        features, k, max_iter=max_iter, seed=seed
    )
    return chosen


def select_farthest_point_indices(
    features: np.ndarray,
    k: int,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    seed_features: Optional[np.ndarray] = None,
    already_selected_rows: Sequence[int] = (),
    min_frame_gap: int = 0,
    relevance_scores: Optional[np.ndarray] = None,
    relevance_weight: float = 0.0,
) -> List[int]:
    """Select ``k`` rows via deterministic cosine Farthest-Point (k-center greedy) coreset.

    When ``seed_features`` (e.g., embeddings of already-labeled frames) or
    ``already_selected_rows`` are provided, each next pick maximizes minimum
    cosine distance to the already-covered set while respecting ``min_frame_gap``.
    """
    feat = _normalize_feature_matrix(features)
    n_samples = int(feat.shape[0])
    target = max(0, int(k))
    if n_samples == 0 or target == 0:
        return []

    gap = max(0, int(min_frame_gap))
    fidx_arr = (
        np.asarray(frame_indices, dtype=np.int64)
        if frame_indices is not None
        else np.arange(n_samples, dtype=np.int64)
    )
    excluded_rows = {int(r) for r in already_selected_rows if 0 <= int(r) < n_samples}
    covered_frames: List[int] = [int(fidx_arr[r]) for r in excluded_rows]

    rel_norm: Optional[np.ndarray] = None
    rel_w = float(np.clip(relevance_weight, 0.0, 0.85))
    if relevance_scores is not None and rel_w > 0.0:
        raw_rel = np.asarray(relevance_scores, dtype=np.float32).reshape(-1)
        if raw_rel.shape[0] == n_samples:
            finite_mask = np.isfinite(raw_rel)
            if np.any(finite_mask):
                finite_vals = raw_rel[finite_mask]
                rmin = float(np.min(finite_vals))
                rmax = float(np.max(finite_vals))
                safe_rel = np.where(finite_mask, raw_rel, rmin)
                if rmax - rmin > 1e-6:
                    rel_norm = (safe_rel - rmin) / (rmax - rmin)
                else:
                    rel_norm = np.zeros((n_samples,), dtype=np.float32)
            else:
                rel_norm = np.zeros((n_samples,), dtype=np.float32)

    # Initialize minimum cosine distance to already-covered embeddings.
    min_dist = np.full((n_samples,), np.inf, dtype=np.float32)
    seed_blocks: List[np.ndarray] = []
    if seed_features is not None:
        sf = _normalize_feature_matrix(seed_features)
        if sf.shape[0] > 0 and sf.shape[1] == feat.shape[1]:
            seed_blocks.append(sf)
    if excluded_rows:
        seed_blocks.append(feat[sorted(excluded_rows)])

    if seed_blocks:
        all_seeds = np.concatenate(seed_blocks, axis=0)
        chunk = 512
        for start in range(0, all_seeds.shape[0], chunk):
            s_chunk = all_seeds[start : start + chunk]
            dists = 1.0 - (feat @ s_chunk.T)
            min_dist = np.minimum(min_dist, np.min(dists, axis=1))
    else:
        # Pick a clean initial anchor closest to the global centroid (or highest relevance).
        if rel_norm is not None:
            first_row = int(np.argmax(rel_norm))
        else:
            centroid = np.mean(feat, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-8:
                centroid = centroid / c_norm
                first_row = int(np.argmax(feat @ centroid))
            else:
                first_row = 0
        min_dist = (1.0 - (feat @ feat[first_row])).astype(np.float32, copy=False)
        chosen: List[int] = [first_row]
        excluded_rows.add(first_row)
        covered_frames.append(int(fidx_arr[first_row]))
        if len(chosen) >= target:
            return chosen
        return chosen + _continue_farthest_greedy(
            feat=feat,
            fidx_arr=fidx_arr,
            min_dist=min_dist,
            excluded_rows=excluded_rows,
            covered_frames=covered_frames,
            remaining=target - len(chosen),
            gap=gap,
            rel_norm=rel_norm,
            rel_w=rel_w,
        )

    return _continue_farthest_greedy(
        feat=feat,
        fidx_arr=fidx_arr,
        min_dist=min_dist,
        excluded_rows=excluded_rows,
        covered_frames=covered_frames,
        remaining=target,
        gap=gap,
        rel_norm=rel_norm,
        rel_w=rel_w,
    )


def _continue_farthest_greedy(
    *,
    feat: np.ndarray,
    fidx_arr: np.ndarray,
    min_dist: np.ndarray,
    excluded_rows: set[int],
    covered_frames: List[int],
    remaining: int,
    gap: int,
    rel_norm: Optional[np.ndarray],
    rel_w: float,
) -> List[int]:
    n_samples = int(feat.shape[0])
    chosen: List[int] = []
    # Track temporal-gap mask dynamically.
    gap_blocked = np.zeros((n_samples,), dtype=bool)
    if gap > 0 and covered_frames:
        for cf in covered_frames:
            gap_blocked |= np.abs(fidx_arr - int(cf)) < gap

    taken = np.zeros((n_samples,), dtype=bool)
    for r in excluded_rows:
        taken[r] = True

    for _ in range(max(0, int(remaining))):
        eligible = (~taken) & (~gap_blocked)
        if not np.any(eligible):
            eligible = ~taken
        if not np.any(eligible):
            break

        cand_dists = np.where(eligible, min_dist, -np.inf)
        if rel_norm is not None and rel_w > 0.0:
            elig_vals = min_dist[eligible]
            d_max = float(np.max(elig_vals)) if elig_vals.size > 0 else 1.0
            d_scale = d_max if d_max > 1e-6 else 1.0
            combined = (1.0 - rel_w) * (min_dist / d_scale) + rel_w * rel_norm
            scores = np.where(eligible, combined, -np.inf)
            best_row = int(np.argmax(scores))
        else:
            best_row = int(np.argmax(cand_dists))

        chosen.append(best_row)
        taken[best_row] = True
        if gap > 0:
            gap_blocked |= np.abs(fidx_arr - int(fidx_arr[best_row])) < gap
        new_dists = 1.0 - (feat @ feat[best_row])
        min_dist = np.minimum(min_dist, new_dists)

    return chosen


def select_hybrid_frame_indices(
    features: np.ndarray,
    k: int,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    seed_features: Optional[np.ndarray] = None,
    min_frame_gap: int = 0,
    representative_ratio: float = 0.65,
    include_start_boundary: bool = False,
    relevance_scores: Optional[np.ndarray] = None,
    relevance_weight: float = 0.0,
    max_iter: int = 25,
    seed: int = 42,
) -> Tuple[List[int], Dict[int, str], np.ndarray]:
    """Combine K-Means++ medoids (representative coverage) + Farthest-Point coreset (rare states).

    Returns ``(chosen_rows_sorted, role_by_row, cluster_labels)``.
    """
    feat = _normalize_feature_matrix(features)
    n_samples = int(feat.shape[0])
    target = max(0, int(k))
    if n_samples == 0 or target == 0:
        return [], {}, np.zeros((0,), dtype=np.int32)

    if target >= n_samples:
        roles = {i: "representative" for i in range(n_samples)}
        return list(range(n_samples)), roles, np.arange(n_samples, dtype=np.int32)

    role_by_row: Dict[int, str] = {}
    chosen: List[int] = []
    chosen_set: set[int] = set()

    if include_start_boundary and n_samples > 0:
        chosen.append(0)
        chosen_set.add(0)
        role_by_row[0] = "boundary"

    remaining_total = max(0, target - len(chosen))
    ratio = float(np.clip(representative_ratio, 0.0, 1.0))
    k_rep = int(round(remaining_total * ratio))
    if remaining_total >= 2 and ratio > 0.0:
        k_rep = max(1, min(k_rep, remaining_total))

    cluster_labels = np.zeros((n_samples,), dtype=np.int32)
    if k_rep > 0:
        medoid_rows, cluster_labels, _centroids = _kmeans_cluster_medoids(
            feat,
            k_rep,
            frame_indices=frame_indices,
            min_frame_gap=min_frame_gap,
            max_iter=max_iter,
            seed=seed,
            already_selected_rows=chosen,
        )
        for row in medoid_rows:
            if row not in chosen_set:
                chosen.append(row)
                chosen_set.add(row)
                role_by_row[row] = "representative"

    still_needed = max(0, target - len(chosen))
    if still_needed > 0:
        extra_rows = select_farthest_point_indices(
            feat,
            still_needed,
            frame_indices=frame_indices,
            seed_features=seed_features,
            already_selected_rows=chosen,
            min_frame_gap=min_frame_gap,
            relevance_scores=relevance_scores,
            relevance_weight=relevance_weight,
        )
        for row in extra_rows:
            if len(chosen) >= target:
                break
            if row not in chosen_set:
                chosen.append(row)
                chosen_set.add(row)
                role_by_row[row] = "diverse_extreme"

    return sorted(chosen), role_by_row, cluster_labels


def select_flow_frame_indices(
    video_path: str | Path,
    num_frames: int,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    max_candidates: int = 1200,
    min_frame_gap: int = 5,
    resize_width: int = 160,
    backend: str = "farneback",
    exclude_frames: Optional[set[int]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    is_stopped: Optional[Callable[[], bool]] = None,
) -> Tuple[List[int], Dict[int, float]]:
    """Select top motion-energy frames via bounded-memory dense optical flow.

    Returns ``(selected_frame_indices, motion_score_by_frame)`` without holding
    full-resolution video frames in RAM. Supports ``backend="farneback"``
    (default) and ``backend="dis"`` (fast OpenCV DIS optical flow).
    """
    from annolid.motion.optical_flow import compute_optical_flow_field, to_grayscale

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    with open_video_capture(vpath, cv2_module=cv2) as cap:
        assert cap is not None
        meta = probe_capture_metadata(cap, vpath, cv2_module=cv2)
        total_frames = int(meta.frame_count)
        if total_frames <= 0:
            return [], {}
        lo = max(0, min(int(start_frame), total_frames - 1))
        hi = (
            total_frames - 1
            if (end_frame is None or int(end_frame) < 0)
            else max(lo, min(int(end_frame), total_frames - 1))
        )
        span = hi - lo + 1
        excluded = {int(f) for f in exclude_frames} if exclude_frames else set()
        if num_frames == -1 or num_frames >= span:
            all_in_range = list(range(lo, hi + 1))
            if excluded:
                filtered_all = [f for f in all_in_range if f not in excluded]
                if filtered_all:
                    all_in_range = filtered_all
            return all_in_range, {}
        k = max(0, int(num_frames))
        if k == 0:
            return [], {}

        cand_count = min(span, max(int(max_candidates), (k + len(excluded)) * 4))
        candidate_indices = select_uniform_frame_indices(
            total_frames, cand_count, start_frame=lo, end_frame=hi
        )

        scored: List[Tuple[float, int]] = []
        motion_by_frame: Dict[int, float] = {}
        prev_gray: Optional[np.ndarray] = None
        prev_fidx: Optional[int] = None
        next_expected: Optional[int] = 0
        grab_skip_disabled = False
        total_cand = max(1, len(candidate_indices))
        target_w = max(48, int(resize_width))

        def _downscale_gray(raw_frame: np.ndarray) -> Optional[np.ndarray]:
            bgr = _ensure_bgr_u8(raw_frame)
            if bgr is None:
                return None
            h, w = bgr.shape[:2]
            target_h = max(32, int(round(h * (target_w / float(max(w, 1))))))
            small = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return to_grayscale(small)

        for i, fidx in enumerate(candidate_indices):
            if is_stopped is not None and is_stopped():
                break
            # When consecutive candidates are more than 1 frame apart, read the
            # immediate predecessor (fidx - 1) so dense optical flow measures true
            # single-step motion instead of breaking down across multi-second gaps.
            if prev_fidx != fidx - 1 and fidx > lo:
                ret_p, prev_raw, next_expected, grab_skip_disabled = (
                    read_capture_frame_bgr(
                        cap,
                        fidx - 1,
                        expected_next=next_expected,
                        max_forward_grab_skip=CV2Video._MAX_FORWARD_GRAB_SKIP,
                        grab_skip_disabled=grab_skip_disabled,
                        should_cancel=is_stopped,
                    )
                )
                if ret_p and prev_raw is not None:
                    prev_gray = _downscale_gray(prev_raw)
                    prev_fidx = fidx - 1

            ret, frame, next_expected, grab_skip_disabled = read_capture_frame_bgr(
                cap,
                fidx,
                expected_next=next_expected,
                max_forward_grab_skip=CV2Video._MAX_FORWARD_GRAB_SKIP,
                grab_skip_disabled=grab_skip_disabled,
                should_cancel=is_stopped,
            )
            if not ret or frame is None:
                continue
            gray = _downscale_gray(frame)
            if gray is None:
                continue
            if prev_gray is not None and prev_gray.shape == gray.shape:
                flow = compute_optical_flow_field(
                    prev_gray,
                    gray,
                    backend=backend,
                    prefer_cuda=False,
                    use_umat=False,
                    farneback_pyr_scale=0.5,
                    farneback_levels=3,
                    farneback_winsize=13,
                    farneback_iterations=2,
                    farneback_poly_n=5,
                    farneback_poly_sigma=1.1,
                )
                mag = np.hypot(flow[..., 0], flow[..., 1])
                finite_mag = mag[np.isfinite(mag)]
                score = float(np.mean(finite_mag)) if finite_mag.size > 0 else 0.0
            else:
                score = 0.0
            prev_gray = gray
            prev_fidx = int(fidx)
            scored.append((score, int(fidx)))
            motion_by_frame[int(fidx)] = score
            if progress_callback is not None and (i % 20 == 0 or i == total_cand - 1):
                pct = 80.0 * (i + 1) / float(total_cand)
                progress_callback(
                    pct,
                    f"Computing optical flow motion ({i + 1}/{total_cand} frames)...",
                )

        if not scored:
            return [], {}
        if excluded:
            unlabeled_scored = [item for item in scored if item[1] not in excluded]
            if unlabeled_scored:
                scored = unlabeled_scored
        scored.sort(key=lambda item: (-item[0], item[1]))
        gap = max(0, int(min_frame_gap))
        selected: List[int] = []
        for _score, fidx in scored:
            if gap > 0 and any(abs(fidx - prev) < gap for prev in selected):
                continue
            selected.append(fidx)
            if len(selected) >= k:
                break
        if len(selected) < k:
            selected_set = set(selected)
            for _score, fidx in scored:
                if fidx not in selected_set:
                    selected.append(fidx)
                    selected_set.add(fidx)
                    if len(selected) >= k:
                        break
        return sorted(selected), motion_by_frame


def select_keyframe_indices(
    video_path: str | Path,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    max_frames: Optional[int] = None,
) -> List[int]:
    """Return video I-frame (keyframe) indices within ``[start_frame, end_frame]``."""
    from annolid.core.media.video import get_keyframe_timestamps

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    if max_frames is not None and int(max_frames) <= 0:
        return []

    with open_video_capture(vpath, cv2_module=cv2) as cap:
        assert cap is not None
        meta = probe_capture_metadata(cap, vpath, cv2_module=cv2)
        total_frames = int(meta.frame_count)
        fps = float(meta.fps)

    if total_frames <= 0:
        return []
    lo = max(0, min(int(start_frame), total_frames - 1))
    hi = (
        total_frames - 1
        if end_frame is None or int(end_frame) < 0
        else max(lo, min(int(end_frame), total_frames - 1))
    )

    indices: List[int] = []
    try:
        times = get_keyframe_timestamps(str(vpath))
    except Exception:
        times = []

    if times and fps > 0.0:
        seen: set[int] = set()
        for ts in times:
            if not math.isfinite(float(ts)) or float(ts) < 0.0:
                continue
            fidx = int(round(float(ts) * fps))
            if lo <= fidx <= hi and fidx not in seen:
                seen.add(fidx)
                indices.append(fidx)
        indices.sort()
    else:
        step = max(int(round(fps)) if fps > 0.0 else 30, 1)
        indices = list(range(lo, hi + 1, step))
        if indices and indices[-1] != hi:
            indices.append(hi)

    if (
        max_frames is not None
        and int(max_frames) > 0
        and len(indices) > int(max_frames)
    ):
        sub_pos = select_uniform_frame_indices(len(indices), int(max_frames))
        indices = [indices[p] for p in sub_pos]
    return indices


_IGNORED_JSON_NAMES = frozenset(
    {
        "pose_schema.json",
        "project_schema.json",
        "frame_selection_queue.json",
        "frame_selection_manifest.json",
        "outlier_frames_manifest.json",
    }
)


def discover_labeled_frame_indices(
    annotation_dir: Optional[str | Path],
    *,
    require_shapes: bool = True,
    include_negative: bool = True,
) -> set[int]:
    """Discover already-labeled frame indices across both per-frame JSONs and AnnotationStore.

    Frames explicitly marked as negative (background) examples count as labeled
    when ``include_negative`` is True.
    """
    if annotation_dir is None:
        return set()
    folder = Path(annotation_dir).expanduser()
    if not folder.is_dir():
        return set()

    from annolid.annotation.negative_frames import is_labeled_frame_payload
    from annolid.datasets.labelme_collection import is_non_labelme_json
    from annolid.infrastructure import AnnotationStore, load_labelme_json
    from annolid.utils.annotation_store import iter_annotation_stores_in_dir

    labeled: set[int] = set()
    disk_frame_indices: set[int] = set()

    # 1. Per-frame disk LabelMe JSONs (disk seeds always take precedence over NDJSON).
    for json_path in sorted(folder.glob("*.json")):
        if not json_path.is_file():
            continue
        name_lower = json_path.name.lower()
        if name_lower in _IGNORED_JSON_NAMES or is_non_labelme_json(json_path):
            continue
        fidx = AnnotationStore.frame_number_from_path(json_path)
        if fidx is None:
            continue
        disk_frame_indices.add(int(fidx))
        if not require_shapes:
            labeled.add(int(fidx))
            continue
        try:
            payload = load_labelme_json(json_path)
            if is_labeled_frame_payload(payload, include_negative=include_negative):
                labeled.add(int(fidx))
        except Exception:
            continue

    # 2. All NDJSON AnnotationStores (`*_annotations.ndjson`) in one single-pass scan per store.
    for store_path in iter_annotation_stores_in_dir(folder):
        try:
            store = AnnotationStore(store_path)
            if not require_shapes and hasattr(store, "iter_frame_numbers_fast"):
                for fidx in store.iter_frame_numbers_fast():
                    if int(fidx) not in disk_frame_indices:
                        labeled.add(int(fidx))
                continue
            for fidx, record in store.iter_records().items():
                if int(fidx) in disk_frame_indices:
                    continue
                if not require_shapes:
                    labeled.add(int(fidx))
                    continue
                if is_labeled_frame_payload(record, include_negative=include_negative):
                    labeled.add(int(fidx))
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Failed to read NDJSON AnnotationStore %s",
                store_path,
                exc_info=True,
            )

    return labeled


def select_kmeans_frame_indices(
    video_path: str | Path,
    num_frames: int,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    max_candidates: int = 1200,
    resize_width: int = 48,
    max_iter: int = 25,
    seed: int = 42,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    is_stopped: Optional[Callable[[], bool]] = None,
) -> List[int]:
    """Select visually diverse frames from a video via k-means++ clustering."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    with open_video_capture(vpath, cv2_module=cv2) as cap:
        assert cap is not None
        meta = probe_capture_metadata(cap, vpath, cv2_module=cv2)
        total_frames = int(meta.frame_count)
        if total_frames <= 0:
            return []
        lo = max(0, min(int(start_frame), total_frames - 1))
        hi = (
            total_frames - 1
            if end_frame is None or int(end_frame) < 0
            else max(lo, min(int(end_frame), total_frames - 1))
        )
        span = hi - lo + 1
        if num_frames == -1 or num_frames >= span:
            return list(range(lo, hi + 1))
        k = max(0, int(num_frames))
        if k == 0:
            return []
        if k == 1:
            return [(lo + hi) // 2]

        cand_count = min(span, max(int(max_candidates), k * 4))
        candidate_indices = select_uniform_frame_indices(
            total_frames, cand_count, start_frame=lo, end_frame=hi
        )

        descriptors: List[np.ndarray] = []
        valid_indices: List[int] = []
        next_expected: Optional[int] = 0
        grab_skip_disabled = False
        total_cand = max(1, len(candidate_indices))
        for i, fidx in enumerate(candidate_indices):
            if is_stopped is not None and is_stopped():
                break
            ret, frame, next_expected, grab_skip_disabled = read_capture_frame_bgr(
                cap,
                fidx,
                expected_next=next_expected,
                max_forward_grab_skip=CV2Video._MAX_FORWARD_GRAB_SKIP,
                grab_skip_disabled=grab_skip_disabled,
                should_cancel=is_stopped,
            )
            if not ret or frame is None:
                continue
            descriptors.append(
                _frame_visual_descriptor(frame, resize_width=resize_width)
            )
            valid_indices.append(int(fidx))
            if progress_callback is not None and (i % 20 == 0 or i == total_cand - 1):
                pct = 75.0 * (i + 1) / float(total_cand)
                progress_callback(
                    pct,
                    f"Extracting visual features ({i + 1}/{total_cand} candidate frames)...",
                )

        if not descriptors:
            return []
        if len(valid_indices) <= k:
            return sorted(valid_indices)

        if progress_callback is not None:
            progress_callback(
                82.0,
                f"Clustering {len(valid_indices)} frames into {k} diverse poses...",
            )

        feat_matrix = np.stack(descriptors, axis=0)
        medoid_rows = _kmeans_medoid_indices(
            feat_matrix, k, max_iter=max_iter, seed=seed
        )
        return sorted(valid_indices[r] for r in medoid_rows)


def _resolve_frame_bounds(
    cap: cv2.VideoCapture,
    *,
    start_seconds: Optional[float],
    end_seconds: Optional[float],
) -> Tuple[int, int, int]:
    meta = probe_capture_metadata(cap, "", cv2_module=cv2)
    total_frames = int(meta.frame_count)
    fps = float(meta.fps)
    if total_frames <= 0:
        return 0, 0, 0
    lo = 0
    hi = total_frames - 1
    if fps > 0.0:
        if start_seconds is not None:
            s_val = float(start_seconds)
            if not math.isfinite(s_val):
                raise ValueError(
                    f"start_seconds must be finite, got {start_seconds!r}."
                )
            lo = max(0, min(int(round(s_val * fps)), total_frames - 1))
        if end_seconds is not None:
            e_val = float(end_seconds)
            if not math.isfinite(e_val):
                raise ValueError(f"end_seconds must be finite, got {end_seconds!r}.")
            hi = max(lo, min(int(round(e_val * fps)), total_frames - 1))
    elif start_seconds is not None or end_seconds is not None:
        logger.warning(
            "Video FPS is unavailable (<=0); ignoring start_seconds/end_seconds bounds."
        )
    return total_frames, lo, hi


def _write_selected_frames(
    video_path: Path,
    output_dir: Path,
    indices: Sequence[int],
    *,
    image_format: str = "png",
    filename_prefix: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    progress_start: float = 0.0,
    is_stopped: Optional[Callable[[], bool]] = None,
    overwrite: bool = True,
) -> Tuple[List[int], List[str]]:
    out_root = output_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    raw_prefix = (filename_prefix or video_path.stem).replace(" ", "_")
    prefix = sanitize_filename_component(raw_prefix, fallback="frame")
    ext = str(image_format or "png").strip().lstrip(".").lower() or "png"
    if ext not in _ALLOWED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image_format {image_format!r}. "
            f"Expected one of: {', '.join(sorted(_ALLOWED_IMAGE_FORMATS))}."
        )

    saved_indices: List[int] = []
    saved_paths: List[str] = []
    with open_video_capture(video_path, cv2_module=cv2) as cap:
        assert cap is not None
        next_expected: Optional[int] = 0
        grab_skip_disabled = False
        sorted_indices = sorted({int(i) for i in indices if int(i) >= 0})
        total = max(1, len(sorted_indices))
        for i, idx in enumerate(sorted_indices):
            if is_stopped is not None and is_stopped():
                break
            out_path = (out_root / f"{prefix}_{idx:09d}.{ext}").resolve()
            if out_path == out_root or out_root not in out_path.parents:
                raise ValueError(
                    f"Output frame path escapes target directory: {out_path}"
                )
            if not overwrite and out_path.is_file():
                saved_indices.append(idx)
                saved_paths.append(str(out_path))
                if progress_callback is not None:
                    pct = progress_start + (100.0 - progress_start) * (i + 1) / float(
                        total
                    )
                    progress_callback(
                        pct, f"Kept existing frame {idx} ({i + 1}/{total})"
                    )
                continue
            ret, frame, next_expected, grab_skip_disabled = read_capture_frame_bgr(
                cap,
                idx,
                expected_next=next_expected,
                max_forward_grab_skip=CV2Video._MAX_FORWARD_GRAB_SKIP,
                grab_skip_disabled=grab_skip_disabled,
                should_cancel=is_stopped,
            )
            if not ret or frame is None:
                continue
            if _atomic_imwrite_frame(out_path, frame):
                saved_indices.append(idx)
                saved_paths.append(str(out_path))
            if progress_callback is not None:
                pct = progress_start + (100.0 - progress_start) * (i + 1) / float(total)
                progress_callback(pct, f"Saved frame {idx} ({i + 1}/{total})")
    return saved_indices, saved_paths


def extract_frames_smart(
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    *,
    algo: str = "kmeans",
    num_frames: int = 50,
    start_seconds: Optional[float] = None,
    end_seconds: Optional[float] = None,
    image_format: str = "png",
    max_candidates: int = 1200,
    seed: int = 42,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> FrameExtractionResult:
    """Extract training frames using ``hybrid``, ``kmeans``, ``farthest``, ``uniform``, ``random``, ``flow``, or ``keyframes``."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    algo_norm = str(algo or "kmeans").strip().lower()
    supported = {
        "hybrid",
        "kmeans",
        "farthest",
        "uniform",
        "random",
        "flow",
        "keyframes",
    }
    if algo_norm not in supported:
        raise ValueError(
            f"Unsupported frame extraction algorithm {algo!r}. "
            f"Choose one of: {', '.join(sorted(supported))}."
        )

    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else vpath.parent / f"{vpath.stem.replace(' ', '_')}_{algo_norm}"
    )

    if algo_norm in {"hybrid", "farthest"}:
        from annolid.services.frame_selection import (
            FrameSelectionConfig,
            select_frames_for_labeling,
        )

        sel = select_frames_for_labeling(
            vpath,
            config=FrameSelectionConfig(
                task="general",
                algo=algo_norm,
                num_frames=int(num_frames),
                feature_backend="visual_fg",
                extract_images=True,
                output_dir=str(out_root),
                image_format=str(image_format or "png"),
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                max_candidates=int(max_candidates),
                exclude_labeled=False,
                seed_from_labeled=False,
                filter_blur=False,
                include_boundaries=False,
                seed=int(seed),
            ),
            progress_callback=progress_callback,
        )
        return FrameExtractionResult(
            video_path=sel.video_path,
            output_dir=str(sel.output_dir or out_root),
            algo=algo_norm,
            total_video_frames=sel.total_video_frames,
            selected_indices=sel.selected_indices,
            saved_paths=sel.saved_paths,
        )

    with open_video_capture(vpath, cv2_module=cv2) as cap:
        assert cap is not None
        total_frames, lo, hi = _resolve_frame_bounds(
            cap, start_seconds=start_seconds, end_seconds=end_seconds
        )

    if total_frames <= 0:
        return FrameExtractionResult(
            video_path=str(vpath),
            output_dir=str(out_root),
            algo=algo_norm,
            total_video_frames=0,
            selected_indices=(),
            saved_paths=(),
        )

    if algo_norm == "uniform":
        indices = select_uniform_frame_indices(
            total_frames, num_frames, start_frame=lo, end_frame=hi
        )
        saved_idx, saved_paths = _write_selected_frames(
            vpath,
            out_root,
            indices,
            image_format=image_format,
            progress_callback=progress_callback,
            progress_start=10.0,
        )
        return FrameExtractionResult(
            video_path=str(vpath),
            output_dir=str(out_root),
            algo=algo_norm,
            total_video_frames=total_frames,
            selected_indices=tuple(saved_idx),
            saved_paths=tuple(saved_paths),
        )

    if algo_norm == "kmeans":
        indices = select_kmeans_frame_indices(
            vpath,
            num_frames,
            start_frame=lo,
            end_frame=hi,
            max_candidates=max_candidates,
            seed=seed,
            progress_callback=progress_callback,
        )
        saved_idx, saved_paths = _write_selected_frames(
            vpath,
            out_root,
            indices,
            image_format=image_format,
            progress_callback=progress_callback,
            progress_start=85.0,
        )
        return FrameExtractionResult(
            video_path=str(vpath),
            output_dir=str(out_root),
            algo=algo_norm,
            total_video_frames=total_frames,
            selected_indices=tuple(saved_idx),
            saved_paths=tuple(saved_paths),
        )

    if algo_norm == "random":
        rng = np.random.default_rng(int(seed))
        span_indices = list(range(lo, hi + 1))
        if num_frames == -1 or num_frames >= len(span_indices):
            indices = span_indices
        else:
            k = max(0, int(num_frames))
            indices = (
                sorted(int(v) for v in rng.choice(span_indices, size=k, replace=False))
                if k > 0
                else []
            )
        saved_idx, saved_paths = _write_selected_frames(
            vpath,
            out_root,
            indices,
            image_format=image_format,
            progress_callback=progress_callback,
            progress_start=10.0,
        )
        return FrameExtractionResult(
            video_path=str(vpath),
            output_dir=str(out_root),
            algo=algo_norm,
            total_video_frames=total_frames,
            selected_indices=tuple(saved_idx),
            saved_paths=tuple(saved_paths),
        )

    if algo_norm == "flow":
        indices, _motion = select_flow_frame_indices(
            vpath,
            num_frames,
            start_frame=lo,
            end_frame=hi,
            max_candidates=max_candidates,
            progress_callback=progress_callback,
        )
        saved_idx, saved_paths = _write_selected_frames(
            vpath,
            out_root,
            indices,
            image_format=image_format,
            progress_callback=progress_callback,
            progress_start=85.0,
        )
        return FrameExtractionResult(
            video_path=str(vpath),
            output_dir=str(out_root),
            algo=algo_norm,
            total_video_frames=total_frames,
            selected_indices=tuple(saved_idx),
            saved_paths=tuple(saved_paths),
        )

    # keyframes
    max_kf = None if int(num_frames) == -1 else max(0, int(num_frames))
    indices = select_keyframe_indices(
        vpath, start_frame=lo, end_frame=hi, max_frames=max_kf
    )
    saved_idx, saved_paths = _write_selected_frames(
        vpath,
        out_root,
        indices,
        image_format=image_format,
        progress_callback=progress_callback,
        progress_start=20.0,
    )
    return FrameExtractionResult(
        video_path=str(vpath),
        output_dir=str(out_root),
        algo=algo_norm,
        total_video_frames=total_frames,
        selected_indices=tuple(saved_idx),
        saved_paths=tuple(saved_paths),
    )


def _resolve_pose_schema_for_dataset(
    dataset: PoseDataset,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    source_path: Optional[Path] = None,
) -> PoseSchema:
    if isinstance(pose_schema, PoseSchema):
        return pose_schema
    if pose_schema is not None:
        return PoseSchema.load(pose_schema)
    if source_path is not None:
        found = find_pose_schema_in_dir(source_path, search_parent=True)
        if found is not None:
            return PoseSchema.load(found)
    return dataset.to_pose_schema(preset="auto")


def score_pose_outlier_frames(
    dataset: PoseDataset,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    min_confidence: float = 0.6,
    jump_threshold_px: Optional[float] = None,
    jump_mad_multiplier: float = 5.0,
    max_edge_stretch_ratio: float = 1.8,
    min_edge_shrink_ratio: float = 0.35,
    expected_instances: Optional[int] = None,
) -> List[OutlierFrameScore]:
    """Score every frame in a ``PoseDataset`` for active-learning outlier refinement.

    Combines four complementary signals used by DeepLabCut and SLEAP:
    1. Low-confidence keypoints (``score < min_confidence``),
    2. Per-keypoint sudden displacement/jump spikes (fixed pixel or adaptive MAD threshold),
    3. Anatomical skeleton bone stretch or collapse vs. per-bone median length,
    4. Missing keypoints / incomplete skeletons or unexpected instance counts.
    """
    if not dataset.frames:
        return []

    schema = _resolve_pose_schema_for_dataset(dataset, pose_schema)
    expected_kps = list(schema.keypoints or dataset.resolved_keypoints())
    edges = list(schema.base_edges())
    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )

    if not math.isfinite(float(min_confidence)):
        raise ValueError(f"min_confidence must be finite, got {min_confidence!r}.")
    if jump_threshold_px is not None and (
        not math.isfinite(float(jump_threshold_px)) or float(jump_threshold_px) < 0.0
    ):
        raise ValueError(
            f"jump_threshold_px must be a finite non-negative number, got {jump_threshold_px!r}."
        )
    if (
        not math.isfinite(float(jump_mad_multiplier))
        or float(jump_mad_multiplier) < 0.0
    ):
        raise ValueError(
            f"jump_mad_multiplier must be finite and non-negative, got {jump_mad_multiplier!r}."
        )
    if not (
        math.isfinite(float(max_edge_stretch_ratio))
        and math.isfinite(float(min_edge_shrink_ratio))
    ):
        raise ValueError("Edge stretch/shrink ratios must be finite numbers.")

    # Pass 1: Collect per-(video, instance, keypoint) trajectories and per-edge lengths.
    # Disambiguate repeated instance names within the same frame by occurrence index so
    # multiple animals sharing a label never fabricate cross-animal jump spikes.
    kp_series: Dict[Tuple[int, str, int, str], List[Tuple[int, float, float]]] = (
        defaultdict(list)
    )
    edge_lengths: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for frame in sorted_frames:
        vid = int(frame.video_index)
        fidx = int(frame.frame_index)
        name_occ_counter: Dict[str, int] = defaultdict(int)
        for inst_i, inst in enumerate(frame.instances):
            inst_key = str(inst.instance_name or f"instance_{inst_i}")
            occ = name_occ_counter[inst_key]
            name_occ_counter[inst_key] = occ + 1
            for kp_name, pt in inst.keypoints.items():
                if pt.is_valid and int(pt.visibility) > 0:
                    kp_series[(vid, inst_key, occ, kp_name)].append(
                        (fidx, float(pt.x), float(pt.y))
                    )
            for a, b in edges:
                pa = inst.keypoints.get(a)
                pb = inst.keypoints.get(b)
                if (
                    pa is not None
                    and pb is not None
                    and pa.is_valid
                    and pb.is_valid
                    and int(pa.visibility) > 0
                    and int(pb.visibility) > 0
                ):
                    edge_lengths[(a, b)].append(
                        math.hypot(float(pb.x) - float(pa.x), float(pb.y) - float(pa.y))
                    )

    median_edge_len: Dict[Tuple[str, str], float] = {
        edge: float(median(vals))
        for edge, vals in edge_lengths.items()
        if len(vals) >= 3 and float(median(vals)) > 1e-3
    }

    # Compute per-frame keypoint jumps.
    frame_jumps: Dict[Tuple[int, int], List[Tuple[str, float]]] = defaultdict(list)
    for (vid, inst_key, _occ, kp_name), pts in kp_series.items():
        if len(pts) < 2:
            continue
        speeds: List[Tuple[int, float]] = []
        for idx in range(1, len(pts)):
            f0, x0, y0 = pts[idx - 1]
            f1, x1, y1 = pts[idx]
            if int(f1) <= int(f0):
                # Skip duplicate same-frame instances sharing an instance name.
                continue
            df = int(f1) - int(f0)
            step = math.hypot(x1 - x0, y1 - y0) / float(df)
            speeds.append((int(f1), float(step)))
        if not speeds:
            continue
        if jump_threshold_px is not None:
            thr = float(jump_threshold_px)
        else:
            vals = [s for _, s in speeds]
            med = float(median(vals))
            mad = float(median([abs(v - med) for v in vals]))
            # Robust floor of 15px so stationary segments do not flag sub-pixel jitter.
            thr = max(15.0, med + float(jump_mad_multiplier) * max(1.4826 * mad, 2.0))
        for f1, step in speeds:
            if step > thr:
                frame_jumps[(vid, f1)].append((f"{inst_key}:{kp_name}", step))

    # Infer expected instance count if not provided.
    exp_inst = expected_instances
    if exp_inst is None:
        counts = [len(f.instances) for f in sorted_frames if f.instances]
        if counts:
            exp_inst = int(round(median(counts)))

    scored: List[OutlierFrameScore] = []
    for frame in sorted_frames:
        vid = int(frame.video_index)
        fidx = int(frame.frame_index)
        low_conf_count = 0
        min_conf_seen: Optional[float] = None
        bone_outliers = 0
        missing_kps = 0
        reasons: List[str] = []

        expected_kps_set = set(expected_kps) if expected_kps else None
        for inst in frame.instances:
            present = 0
            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid or int(pt.visibility) <= 0:
                    continue
                if expected_kps_set is None or kp_name in expected_kps_set:
                    present += 1
                if pt.score is not None and math.isfinite(float(pt.score)):
                    sc = float(pt.score)
                    if min_conf_seen is None or sc < min_conf_seen:
                        min_conf_seen = sc
                    if sc < float(min_confidence):
                        low_conf_count += 1
            if expected_kps:
                missing_kps += max(0, len(expected_kps) - present)

            for a, b in edges:
                med_len = median_edge_len.get((a, b))
                if med_len is None:
                    continue
                pa = inst.keypoints.get(a)
                pb = inst.keypoints.get(b)
                if (
                    pa is None
                    or pb is None
                    or not pa.is_valid
                    or not pb.is_valid
                    or int(pa.visibility) <= 0
                    or int(pb.visibility) <= 0
                ):
                    continue
                dist = math.hypot(float(pb.x) - float(pa.x), float(pb.y) - float(pa.y))
                ratio = dist / med_len
                if ratio >= float(max_edge_stretch_ratio) or ratio <= float(
                    min_edge_shrink_ratio
                ):
                    bone_outliers += 1

        jumps = frame_jumps.get((vid, fidx), [])
        jump_count = len(jumps)
        max_jump = max((d for _, d in jumps), default=0.0)

        inst_mismatch = 0
        if exp_inst is not None and len(frame.instances) != int(exp_inst):
            inst_mismatch = abs(len(frame.instances) - int(exp_inst))

        # Weighted active-learning priority score.
        score = (
            3.0 * float(bone_outliers)
            + 2.5 * float(jump_count)
            + 1.5 * float(low_conf_count)
            + 2.0 * float(inst_mismatch)
            + 0.75 * float(missing_kps)
        )
        if min_conf_seen is not None and min_conf_seen < float(min_confidence):
            score += float(min_confidence) - min_conf_seen
        if max_jump > 0.0:
            score += min(5.0, max_jump / 50.0)

        if bone_outliers > 0:
            reasons.append(f"bone_outliers={bone_outliers}")
        if jump_count > 0:
            reasons.append(f"jumps={jump_count} (max={max_jump:.1f}px)")
        if low_conf_count > 0:
            reasons.append(
                f"low_conf={low_conf_count} (min={min_conf_seen:.2f})"
                if min_conf_seen is not None
                else f"low_conf={low_conf_count}"
            )
        if missing_kps > 0:
            reasons.append(f"missing_kps={missing_kps}")
        if inst_mismatch > 0:
            reasons.append(
                f"instance_count={len(frame.instances)} (expected={exp_inst})"
            )

        scored.append(
            OutlierFrameScore(
                frame_index=fidx,
                video_index=vid,
                total_score=float(score),
                low_conf_count=low_conf_count,
                min_confidence=min_conf_seen,
                jump_count=jump_count,
                max_jump_px=float(max_jump),
                bone_outlier_count=bone_outliers,
                missing_keypoint_count=missing_kps,
                instance_count=len(frame.instances),
                reasons=tuple(reasons),
            )
        )

    scored.sort(
        key=lambda item: (-item.total_score, item.video_index, item.frame_index)
    )
    return scored


def select_diverse_outlier_frames(
    scored_frames: Sequence[OutlierFrameScore],
    *,
    num_frames: int = 20,
    min_frame_gap: int = 10,
    min_score: float = 0.01,
) -> List[OutlierFrameScore]:
    """Select up to ``num_frames`` highest-scoring outlier frames spaced by ``min_frame_gap``."""
    k = max(0, int(num_frames))
    if k == 0:
        return []
    gap = max(0, int(min_frame_gap))
    ranked = sorted(
        scored_frames,
        key=lambda item: (-item.total_score, item.video_index, item.frame_index),
    )
    selected: List[OutlierFrameScore] = []
    for item in ranked:
        if item.total_score < float(min_score):
            continue
        if any(
            prev.video_index == item.video_index
            and abs(prev.frame_index - item.frame_index) < gap
            for prev in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= k:
            break
    selected.sort(key=lambda item: (item.video_index, item.frame_index))
    return selected


def extract_pose_outlier_frames(
    source: str | Path | PoseDataset,
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    *,
    source_format: str = "auto",
    pose_schema: Optional[PoseSchema | str | Path] = None,
    num_frames: int = 20,
    min_frame_gap: int = 10,
    min_confidence: float = 0.6,
    jump_threshold_px: Optional[float] = None,
    jump_mad_multiplier: float = 5.0,
    max_edge_stretch_ratio: float = 1.8,
    min_edge_shrink_ratio: float = 0.35,
    expected_instances: Optional[int] = None,
    include_predictions: bool = True,
    overwrite: bool = True,
    extract_images: bool = True,
) -> OutlierExtractionResult:
    """Select (and optionally extract) highest-risk pose outlier frames for active learning.

    When ``extract_images=False``, scores and selects the diverse outlier frames
    without writing PNG or LabelMe JSON copies to disk (for direct in-video
    labeling via the Label Queue).
    """
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    if output_dir is not None and str(output_dir).strip():
        out_root = Path(output_dir).expanduser().resolve()
    elif extract_images:
        out_root = vpath.parent / f"{vpath.stem.replace(' ', '_')}_outliers"
    else:
        out_root = vpath.with_suffix("")
    if extract_images:
        out_root.mkdir(parents=True, exist_ok=True)

    from annolid.annotation.pose_interop.converters import read_pose_dataset
    from annolid.annotation.pose_interop.labelme import write_pose_to_labelme_dir
    from annolid.annotation.pose_interop.model import PoseDataset, PoseFrame

    if isinstance(source, PoseDataset):
        dataset = source
        src_path_obj: Optional[Path] = None
        src_str = "<PoseDataset>"
    else:
        src_path_obj = Path(source).expanduser().resolve()
        src_str = str(src_path_obj)
        dataset = read_pose_dataset(
            src_path_obj,
            source_format=source_format,
            video_path=vpath,
            pose_schema=pose_schema,
        )

    # Filter multi-video pose datasets to the single video_index matching ``vpath``
    # so frames from other videos are never paired with ``vpath`` pixels.
    video_indices_present = sorted({int(f.video_index) for f in dataset.frames})
    if len(video_indices_present) > 1:
        target_vid_idx = video_indices_present[0]
        for v_idx, raw_vp in dict(dataset.video_paths or {}).items():
            try:
                if (
                    Path(raw_vp).expanduser().resolve() == vpath
                    or Path(raw_vp).name == vpath.name
                ):
                    target_vid_idx = int(v_idx)
                    break
            except OSError:
                continue
        logger.warning(
            "Pose dataset contains %d videos; restricting outlier extraction to video_index=%d (%s).",
            len(video_indices_present),
            target_vid_idx,
            vpath.name,
        )
        dataset = PoseDataset(
            frames=[f for f in dataset.frames if int(f.video_index) == target_vid_idx],
            keypoints=list(dataset.keypoints),
            edges=list(dataset.edges),
            symmetry_pairs=list(dataset.symmetry_pairs),
            instances=list(dataset.instances),
            scorer=dataset.scorer,
            multi_animal=dataset.multi_animal,
            source_format=dataset.source_format,
            video_paths={target_vid_idx: str(vpath)},
        )

    schema = _resolve_pose_schema_for_dataset(dataset, pose_schema, src_path_obj)
    scored = score_pose_outlier_frames(
        dataset,
        pose_schema=schema,
        min_confidence=min_confidence,
        jump_threshold_px=jump_threshold_px,
        jump_mad_multiplier=jump_mad_multiplier,
        max_edge_stretch_ratio=max_edge_stretch_ratio,
        min_edge_shrink_ratio=min_edge_shrink_ratio,
        expected_instances=expected_instances,
    )
    outliers_found = sum(1 for s in scored if s.total_score >= 0.01)
    selected = select_diverse_outlier_frames(
        scored, num_frames=num_frames, min_frame_gap=min_frame_gap
    )

    # Fallback: if no anomalies triggered (e.g., clean video), pick lowest-confidence / highest-score frames.
    if not selected and scored:
        selected = select_diverse_outlier_frames(
            scored, num_frames=num_frames, min_frame_gap=min_frame_gap, min_score=0.0
        )

    if not extract_images:
        return OutlierExtractionResult(
            source_path=src_str,
            video_path=str(vpath),
            output_dir=str(out_root),
            frames_evaluated=len(scored),
            outliers_found=outliers_found,
            frames_extracted=0,
            selected_frames=tuple(selected),
            saved_images=(),
            manifest_path="",
            pose_schema_path=None,
        )

    selected_indices = [item.frame_index for item in selected]

    saved_idx, saved_images = _write_selected_frames(
        vpath,
        out_root,
        selected_indices,
        image_format="png",
        filename_prefix=vpath.stem,
        overwrite=overwrite,
    )
    saved_idx_set = set(saved_idx)
    saved_img_by_idx = {
        idx: Path(path).name for idx, path in zip(saved_idx, saved_images)
    }
    selected = [item for item in selected if int(item.frame_index) in saved_idx_set]
    selected_keys = {(item.video_index, item.frame_index) for item in selected}

    frame_to_image: Dict[Tuple[int, int], str] = {}
    frame_to_wh: Dict[Tuple[int, int], Tuple[int, int]] = {}
    with open_video_capture(vpath, cv2_module=cv2) as cap:
        assert cap is not None
        meta = probe_capture_metadata(cap, vpath, cv2_module=cv2)
        vid_w = int(meta.width)
        vid_h = int(meta.height)

    subset_frames: List[PoseFrame] = []
    for frame in dataset.frames:
        key = (int(frame.video_index), int(frame.frame_index))
        if key not in selected_keys:
            continue
        img_name = saved_img_by_idx.get(int(frame.frame_index))
        if not img_name:
            continue
        frame_to_image[key] = img_name
        frame_to_wh[key] = (
            int(frame.image_width or vid_w),
            int(frame.image_height or vid_h),
        )
        subset_frames.append(
            PoseFrame(
                frame_index=frame.frame_index,
                instances=list(frame.instances) if include_predictions else [],
                image_path=img_name,
                image_width=int(frame.image_width or vid_w) or None,
                image_height=int(frame.image_height or vid_h) or None,
                video_index=frame.video_index,
                video_name=vpath.stem,
            )
        )

    schema_out: Optional[str] = None
    if subset_frames:
        subset_ds = PoseDataset(
            frames=subset_frames,
            keypoints=list(schema.keypoints or dataset.resolved_keypoints()),
            edges=list(schema.base_edges()),
            symmetry_pairs=list(schema.base_symmetry_pairs()),
            instances=list(dataset.resolved_instances()),
            scorer=dataset.scorer,
            multi_animal=dataset.is_multi_animal(),
            source_format=dataset.source_format,
            video_paths={0: str(vpath)},
        )
        write_summary = write_pose_to_labelme_dir(
            subset_ds,
            out_root,
            overwrite=overwrite,
            write_pose_schema=True,
            filename_prefix=vpath.stem.replace(" ", "_"),
            frame_to_image=frame_to_image or None,
            frame_to_wh=frame_to_wh or None,
        )
        schema_out = write_summary.get("pose_schema")

    manifest_path = out_root / "outlier_frames_manifest.json"
    result = OutlierExtractionResult(
        source_path=src_str,
        video_path=str(vpath),
        output_dir=str(out_root),
        frames_evaluated=len(scored),
        outliers_found=outliers_found,
        frames_extracted=len(saved_images),
        selected_frames=tuple(selected),
        saved_images=tuple(saved_images),
        manifest_path=str(manifest_path),
        pose_schema_path=schema_out,
    )
    if overwrite or not manifest_path.exists():
        atomic_write_json(manifest_path, result.to_dict(), indent=2)
    return result
