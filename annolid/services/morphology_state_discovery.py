"""Deterministic invariant shape-dynamics manifold and morphological state discovery.

Discovers temporal morphological and deformation states for tracked animals or
arena objects directly from polygons, bounding boxes, or masks — using pure
NumPy / stdlib geometry (lean-install safe, zero optional ML or UMAP deps).

Key design properties:
1. Rotation- and scale-invariant 10-D shape-dynamics descriptors (normalized
   area, area rate, convex-hull solidity, circularity, aspect ratio,
   eccentricity, perimeter/sqrt(area), radial roughness, normalized centroid
   speed, and temporal shape churn) split across non-contiguous frame gaps.
2. Exact SVD PCA manifold with canonical sign orientation (100% deterministic).
3. Statistical static-null gate BEFORE clustering so unchanging rigid objects
   deterministically yield a single ``uniform_static`` state at zero VLM cost.
4. Automatic state-count selection via BIC + Silhouette validation followed by
   minimum-dwell temporal hysteresis smoothing to suppress single-frame flicker.
5. Physics-grounded medoid descriptions offline, with an optional single-call
   VLM semantic consolidation hook.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from annolid.domain.behavior_agent import MorphologyStateSummary, TrackArtifact
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

_FRAME_NUM_RE = re.compile(r"(\d+)")

VLMMorphologyConsolidator = Callable[
    [str, list[dict[str, Any]]],
    Mapping[int | str, str],
]

FEATURE_NAMES: tuple[str, ...] = (
    "norm_area",
    "area_rate",
    "solidity",
    "circularity",
    "aspect_ratio",
    "eccentricity",
    "perimeter_area_ratio",
    "radial_roughness",
    "centroid_speed",
    "shape_churn",
)


@dataclass(frozen=True)
class EntityFrameObservation:
    """Single-frame geometric observation of a tracked subject or arena object."""

    entity_id: str
    frame_index: int
    polygon: tuple[tuple[float, float], ...] = ()
    bbox_xyxy: tuple[float, float, float, float] | None = None
    optical_flow_magnitude: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameShapeDescriptor:
    frame_index: int
    centroid_xy: tuple[float, float]
    area: float
    perimeter: float
    solidity: float
    circularity: float
    aspect_ratio: float
    eccentricity: float
    perimeter_area_ratio: float
    radial_roughness: float
    bbox_xyxy: tuple[float, float, float, float]
    optical_flow_magnitude: float | None = None


def _polygon_area_and_perimeter(pts: np.ndarray) -> tuple[float, float]:
    if pts.shape[0] < 3:
        return 0.0, 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    diffs = np.roll(pts, -1, axis=0) - pts
    perimeter = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    return area, perimeter


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Exact 2D convex hull via Andrew's monotone chain (pure Python/NumPy)."""
    if pts.shape[0] <= 2:
        return pts
    unique_pts = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(unique_pts) <= 2:
        return np.asarray(unique_pts, dtype=np.float64)

    def _cross(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in unique_pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(unique_pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return np.asarray(unique_pts, dtype=np.float64)
    return np.asarray(hull, dtype=np.float64)


def _polygon_from_observation(obs: EntityFrameObservation) -> np.ndarray:
    if obs.polygon and len(obs.polygon) >= 3:
        arr = np.asarray(obs.polygon, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    if obs.bbox_xyxy is not None and len(obs.bbox_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in obs.bbox_xyxy]
        x_lo, x_hi = (x1, x2) if x1 <= x2 else (x2, x1)
        y_lo, y_hi = (y1, y2) if y1 <= y2 else (y2, y1)
        return np.asarray(
            [
                [x_lo, y_lo],
                [x_hi, y_lo],
                [x_hi, y_hi],
                [x_lo, y_hi],
            ],
            dtype=np.float64,
        )
    return np.zeros((0, 2), dtype=np.float64)


def _resample_closed_contour(pts: np.ndarray, *, num_samples: int = 48) -> np.ndarray:
    """Uniformly resample a closed polygon perimeter for vertex-count invariance."""
    if pts.shape[0] < 3:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    segs = np.diff(closed, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len <= 1e-9:
        return pts
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, num=max(8, int(num_samples)), endpoint=False)
    out = np.empty((len(targets), 2), dtype=np.float64)
    for i, dist in enumerate(targets):
        idx = int(np.searchsorted(cum, dist, side="right")) - 1
        idx = max(0, min(idx, len(seg_lens) - 1))
        seg_l = seg_lens[idx]
        frac = (dist - cum[idx]) / seg_l if seg_l > 1e-12 else 0.0
        out[i] = closed[idx] + frac * segs[idx]
    return out


def compute_frame_shape_descriptor(
    obs: EntityFrameObservation,
) -> FrameShapeDescriptor | None:
    """Compute invariant geometric descriptors for one frame observation."""
    pts = _polygon_from_observation(obs)
    if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return None
    area, perimeter = _polygon_area_and_perimeter(pts)
    if not (math.isfinite(area) and math.isfinite(perimeter)):
        return None
    if area <= 1e-9 or perimeter <= 1e-9:
        return None

    flow_mag = obs.optical_flow_magnitude
    if flow_mag is not None:
        try:
            fval = float(flow_mag)
            flow_mag = fval if math.isfinite(fval) else None
        except Exception:
            flow_mag = None

    hull = _convex_hull_2d(pts)
    hull_area, _ = _polygon_area_and_perimeter(hull)
    solidity = float(min(1.0, max(0.0, area / max(hull_area, 1e-9))))
    circularity = float(
        min(1.0, max(0.0, (4.0 * math.pi * area) / max(perimeter * perimeter, 1e-9)))
    )
    perimeter_area_ratio = float(perimeter / math.sqrt(max(area, 1e-9)))

    resampled = _resample_closed_contour(pts, num_samples=48)
    centroid = np.mean(resampled, axis=0)
    centered = resampled - centroid

    radii = np.hypot(centered[:, 0], centered[:, 1])
    mean_r = float(np.mean(radii))
    radial_roughness = float(np.std(radii) / max(mean_r, 1e-9))

    cov = np.cov(centered.T) if centered.shape[0] >= 3 else np.eye(2)
    eigvals = np.linalg.eigvalsh(cov)
    lam_min = max(0.0, float(eigvals[0]))
    lam_max = max(lam_min, float(eigvals[1]))
    if lam_max <= 1e-12:
        aspect_ratio = 1.0
        eccentricity = 0.0
    else:
        aspect_ratio = float(math.sqrt((lam_max + 1e-9) / (lam_min + 1e-9)))
        aspect_ratio = min(aspect_ratio, 20.0)
        eccentricity = float(math.sqrt(max(0.0, 1.0 - lam_min / (lam_max + 1e-9))))

    xs = pts[:, 0]
    ys = pts[:, 1]
    bbox = (float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys)))

    return FrameShapeDescriptor(
        frame_index=int(obs.frame_index),
        centroid_xy=(float(centroid[0]), float(centroid[1])),
        area=float(area),
        perimeter=float(perimeter),
        solidity=solidity,
        circularity=circularity,
        aspect_ratio=aspect_ratio,
        eccentricity=eccentricity,
        perimeter_area_ratio=perimeter_area_ratio,
        radial_roughness=radial_roughness,
        bbox_xyxy=bbox,
        optical_flow_magnitude=flow_mag,
    )


def _bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 1.0
    return float(max(0.0, min(1.0, inter / union)))


def build_shape_dynamics_matrix(
    descriptors: Sequence[FrameShapeDescriptor],
    *,
    max_gap_frames: int = 5,
) -> tuple[np.ndarray, list[int]]:
    """Convert ordered frame descriptors into a 10-D shape-dynamics feature matrix.

    Deduplicates repeated entries on the same ``frame_index`` by keeping the
    largest-area observation so frame indices remain strictly increasing.
    """
    by_frame: dict[int, FrameShapeDescriptor] = {}
    for desc in descriptors:
        fidx = int(desc.frame_index)
        existing = by_frame.get(fidx)
        if existing is None or desc.area > existing.area:
            by_frame[fidx] = desc
    ordered = [by_frame[fidx] for fidx in sorted(by_frame.keys())]
    n = len(ordered)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64), []

    areas = np.asarray([d.area for d in ordered], dtype=np.float64)
    med_area = float(np.median(areas))
    scale_len = math.sqrt(max(med_area, 1.0))

    mat = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    gap_lim = max(1, int(max_gap_frames))

    for idx, desc in enumerate(ordered):
        norm_area = desc.area / max(med_area, 1e-9)
        area_rate = 0.0
        centroid_speed = 0.0
        shape_churn = 0.0

        if idx > 0:
            prev = ordered[idx - 1]
            dt = int(desc.frame_index - prev.frame_index)
            if 0 < dt <= gap_lim:
                area_rate = (desc.area - prev.area) / (max(med_area, 1e-9) * float(dt))
                dx = desc.centroid_xy[0] - prev.centroid_xy[0]
                dy = desc.centroid_xy[1] - prev.centroid_xy[1]
                centroid_speed = math.hypot(dx, dy) / (scale_len * float(dt))
                iou_churn = 1.0 - _bbox_iou(desc.bbox_xyxy, prev.bbox_xyxy)
                contour_churn = abs(desc.solidity - prev.solidity) + abs(
                    desc.radial_roughness - prev.radial_roughness
                )
                shape_churn = iou_churn + contour_churn
        if desc.optical_flow_magnitude is not None:
            shape_churn += max(0.0, float(desc.optical_flow_magnitude)) / max(
                scale_len, 1.0
            )

        mat[idx] = [
            norm_area,
            area_rate,
            desc.solidity,
            desc.circularity,
            desc.aspect_ratio,
            desc.eccentricity,
            desc.perimeter_area_ratio,
            desc.radial_roughness,
            centroid_speed,
            shape_churn,
        ]

    return mat, [int(d.frame_index) for d in ordered]


def compute_pca_manifold(
    features: np.ndarray,
    *,
    n_components: int = 2,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Deterministic standardized SVD PCA projection with canonical sign."""
    n, d = features.shape
    if n == 0:
        return np.zeros((0, n_components), dtype=np.float64), [], features.copy()

    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    safe_std = np.where(std > 1e-8, std, 1.0)
    standardized = (features - mean) / safe_std
    # Zero out constant columns cleanly.
    standardized[:, std <= 1e-8] = 0.0

    k = max(1, min(int(n_components), n, d))
    u, s, vt = np.linalg.svd(standardized, full_matrices=False)
    coords = u[:, :k] * s[:k]
    # Canonical sign: largest-magnitude entry per component is non-negative.
    for comp in range(k):
        if coords.shape[0] > 0:
            max_idx = int(np.argmax(np.abs(coords[:, comp])))
            if coords[max_idx, comp] < 0.0:
                coords[:, comp] *= -1.0

    total_var = float(np.sum(s * s))
    explained = (
        [round(float((s[i] * s[i]) / total_var), 4) for i in range(k)]
        if total_var > 1e-12
        else [0.0] * k
    )
    if k < n_components:
        pad = np.zeros((n, n_components - k), dtype=np.float64)
        coords = np.hstack([coords, pad])
    return coords, explained, standardized


def _compute_static_null_dispersion(raw_features: np.ndarray) -> float:
    """Scale-free morphological dispersion statistic for the static-null gate.

    Combines robust spread (90th - 10th percentile) across key geometric
    invariants and dynamic churn so minor segmentation jitter does not trigger
    spurious multi-state splitting.
    """
    if raw_features.shape[0] < 4:
        return 0.0
    # Indices: 0 norm_area, 2 solidity, 3 circularity, 4 aspect_ratio,
    # 7 radial_roughness, 8 centroid_speed, 9 shape_churn
    p90 = np.percentile(raw_features, 90, axis=0)
    p10 = np.percentile(raw_features, 10, axis=0)
    spread = p90 - p10

    area_spread = float(spread[0])
    solidity_spread = float(spread[2]) * 2.0
    circ_spread = float(spread[3]) * 1.5
    aspect_spread = float(spread[4]) * 0.5
    rough_spread = float(spread[7]) * 2.0
    speed_p90 = float(p90[8]) * 0.5
    churn_p90 = float(p90[9]) * 0.5

    return float(
        max(
            area_spread,
            solidity_spread,
            circ_spread,
            aspect_spread,
            rough_spread,
            speed_p90,
            churn_p90,
        )
    )


def _kmeans_pp_deterministic(
    x: np.ndarray,
    *,
    k: int,
    seed: int = 42,
    n_init: int = 5,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy deterministic K-Means++ returning (labels, centroids, inertia)."""
    n, d = x.shape
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=np.int64)
    best_centroids = np.zeros((k, d), dtype=np.float64)

    for restart in range(max(1, int(n_init))):
        rng = np.random.default_rng(int(seed) + restart * 997)
        centroids = np.empty((k, d), dtype=np.float64)
        first_idx = int(rng.integers(0, n))
        centroids[0] = x[first_idx]
        min_sq_dist = np.sum((x - centroids[0]) ** 2, axis=1)

        for c_idx in range(1, k):
            total_w = float(np.sum(min_sq_dist))
            if total_w <= 1e-12:
                next_idx = int(c_idx % n)
            else:
                probs = min_sq_dist / total_w
                next_idx = int(rng.choice(n, p=probs))
            centroids[c_idx] = x[next_idx]
            sq_dist = np.sum((x - centroids[c_idx]) ** 2, axis=1)
            min_sq_dist = np.minimum(min_sq_dist, sq_dist)

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(max(1, int(max_iter))):
            dists = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_idx in range(k):
                mask = labels == c_idx
                if np.any(mask):
                    centroids[c_idx] = np.mean(x[mask], axis=0)
                else:
                    # Re-seed empty cluster at farthest point.
                    far_idx = int(np.argmax(np.min(dists, axis=1)))
                    centroids[c_idx] = x[far_idx]

        final_dists = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(final_dists, axis=1)
        inertia = float(np.sum(final_dists[np.arange(n), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centroids = centroids.copy()

    return best_labels, best_centroids, best_inertia


def _silhouette_score_numpy(x: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy mean silhouette score with deterministic subsampling for large N."""
    n = x.shape[0]
    unique_labels = np.unique(labels)
    if n < 3 or unique_labels.size < 2 or unique_labels.size >= n:
        return -1.0

    if n > 400:
        idx = np.linspace(0, n - 1, num=400).astype(int)
        x_eval = x[idx]
        lbl_eval = labels[idx]
    else:
        x_eval = x
        lbl_eval = labels

    m = x_eval.shape[0]
    diff = x_eval[:, None, :] - x_eval[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))
    scores = np.zeros(m, dtype=np.float64)
    uniq = np.unique(lbl_eval)
    if uniq.size < 2:
        return -1.0

    for i in range(m):
        own = lbl_eval[i]
        own_mask = lbl_eval == own
        own_count = int(np.sum(own_mask))
        if own_count <= 1:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dist_mat[i, own_mask]) / float(own_count - 1))
        b_i = float("inf")
        for other in uniq:
            if other == own:
                continue
            other_mask = lbl_eval == other
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_mat[i, other_mask])))
        denom = max(a_i, b_i, 1e-12)
        scores[i] = (b_i - a_i) / denom
    return float(np.mean(scores))


def _gaussian_bic(inertia: float, *, n: int, d: int, k: int) -> float:
    """Spherical Gaussian BIC (higher is better) for state-count model selection."""
    if n <= k:
        return float("-inf")
    variance = max(inertia / float(max(1, n * d)), 1e-8)
    log_lik = -0.5 * n * d * (math.log(2.0 * math.pi * variance) + 1.0)
    num_params = k * d + k
    return float(log_lik - 0.5 * num_params * math.log(max(n, 2)))


def _smooth_state_sequence(
    labels: np.ndarray,
    frame_indices: Sequence[int],
    *,
    min_dwell_frames: int = 3,
    max_gap_frames: int = 5,
) -> np.ndarray:
    """Remove transient flicker shorter than ``min_dwell_frames`` within contiguous runs."""
    n = len(labels)
    if n == 0 or min_dwell_frames <= 1:
        return labels.copy()

    out = labels.copy()
    dwell = max(1, int(min_dwell_frames))
    gap_lim = max(1, int(max_gap_frames))

    # Split into contiguous temporal chunks across frame gaps.
    chunks: list[tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if int(frame_indices[i]) - int(frame_indices[i - 1]) > gap_lim:
            chunks.append((start, i))
            start = i
    chunks.append((start, n))

    for lo, hi in chunks:
        sub = out[lo:hi].copy()
        if sub.size < dwell + 1:
            continue
        max_passes = max(3, int(sub.size))
        for _ in range(max_passes):
            runs: list[list[int]] = []
            r_start = 0
            for idx in range(1, sub.size):
                if sub[idx] != sub[r_start]:
                    runs.append([r_start, idx, int(sub[r_start])])
                    r_start = idx
            runs.append([r_start, sub.size, int(sub[r_start])])

            if len(runs) <= 1:
                break
            changed = False
            for r_idx, (a, b, _lbl) in enumerate(runs):
                if (b - a) >= dwell:
                    continue
                prev_len = (
                    (runs[r_idx - 1][1] - runs[r_idx - 1][0]) if r_idx > 0 else -1
                )
                next_len = (
                    (runs[r_idx + 1][1] - runs[r_idx + 1][0])
                    if r_idx + 1 < len(runs)
                    else -1
                )
                replacement = (
                    runs[r_idx - 1][2] if prev_len >= next_len else runs[r_idx + 1][2]
                )
                sub[a:b] = replacement
                changed = True
                break
            if not changed:
                break
        out[lo:hi] = sub
    return out


def _physics_state_label(
    state_means: Mapping[str, float],
    global_medians: Mapping[str, float],
) -> tuple[str, dict[str, float]]:
    """Assign an interpretable physics-grounded label from descriptor deltas."""
    d_sol = float(state_means["solidity"] - global_medians["solidity"])
    d_ar = float(state_means["aspect_ratio"] - global_medians["aspect_ratio"])
    d_area = float(state_means["norm_area"] - global_medians["norm_area"])
    d_rough = float(
        state_means["radial_roughness"] - global_medians["radial_roughness"]
    )
    d_speed = float(state_means["centroid_speed"] - global_medians["centroid_speed"])
    d_churn = float(state_means["shape_churn"] - global_medians["shape_churn"])

    deltas = {
        "solidity_delta": round(d_sol, 4),
        "aspect_ratio_delta": round(d_ar, 4),
        "norm_area_delta": round(d_area, 4),
        "radial_roughness_delta": round(d_rough, 4),
        "centroid_speed_delta": round(d_speed, 4),
        "shape_churn_delta": round(d_churn, 4),
    }

    if d_sol <= -0.05 or d_rough >= 0.05:
        base = "indented_deformed"
    elif d_ar >= 0.25 and d_speed >= 0.05:
        base = "elongated_active"
    elif d_ar >= 0.25:
        base = "elongated_posture"
    elif d_area >= 0.15:
        base = "expanded_morph"
    elif d_area <= -0.15:
        base = "contracted_morph"
    elif d_speed >= 0.08 or d_churn >= 0.15:
        base = "translating_active"
    else:
        base = "compact_baseline"
    return base, deltas


def _build_timeline_and_transitions(
    frame_indices: Sequence[int],
    state_labels: Sequence[str],
    *,
    max_gap_frames: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    if not frame_indices or not state_labels:
        return [], {}

    segments: list[dict[str, Any]] = []
    transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gap_lim = max(1, int(max_gap_frames))

    seg_start = int(frame_indices[0])
    seg_end = int(frame_indices[0])
    seg_label = str(state_labels[0])
    seg_count = 1

    for idx in range(1, len(frame_indices)):
        fidx = int(frame_indices[idx])
        lbl = str(state_labels[idx])
        prev_f = int(frame_indices[idx - 1])
        if lbl == seg_label and (fidx - prev_f) <= gap_lim:
            seg_end = fidx
            seg_count += 1
        else:
            segments.append(
                {
                    "state": seg_label,
                    "start_frame": seg_start,
                    "end_frame": seg_end,
                    "frame_count": seg_count,
                }
            )
            if (fidx - prev_f) <= gap_lim and lbl != seg_label:
                transitions[seg_label][lbl] += 1
            seg_start = fidx
            seg_end = fidx
            seg_label = lbl
            seg_count = 1

    segments.append(
        {
            "state": seg_label,
            "start_frame": seg_start,
            "end_frame": seg_end,
            "frame_count": seg_count,
        }
    )

    clean_transitions = {
        src: dict(sorted(dsts.items())) for src, dsts in sorted(transitions.items())
    }
    return segments, clean_transitions


def discover_morphology_states(
    observations: Sequence[EntityFrameObservation],
    *,
    entity_id: str | None = None,
    max_states: int = 6,
    min_cluster_frames: int = 3,
    static_null_threshold: float = 0.08,
    min_silhouette: float = 0.22,
    min_dwell_frames: int = 3,
    max_gap_frames: int = 5,
    seed: int = 42,
    vlm_consolidator: VLMMorphologyConsolidator | None = None,
) -> MorphologyStateSummary:
    """Discover temporal morphological states for one tracked entity.

    Runs an explicit static-null dispersion gate first, then BIC + Silhouette
    model-order selection over standardized 10-D shape-dynamics descriptors,
    followed by minimum-dwell smoothing and optional VLM semantic consolidation.
    """
    resolved_entity = (
        str(entity_id)
        if entity_id
        else (str(observations[0].entity_id) if observations else "entity")
    )
    descriptors = [
        desc
        for obs in observations
        if (desc := compute_frame_shape_descriptor(obs)) is not None
    ]
    if not descriptors:
        return MorphologyStateSummary(
            entity_id=resolved_entity,
            frame_count=0,
            state_count=0,
            state_change_detected=False,
            null_gate_metric=0.0,
            selection_criterion="empty_input",
        )

    raw_mat, frame_indices = build_shape_dynamics_matrix(
        descriptors, max_gap_frames=max_gap_frames
    )
    n = raw_mat.shape[0]
    pca_coords, explained_var, std_mat = compute_pca_manifold(raw_mat, n_components=2)
    null_metric = round(_compute_static_null_dispersion(raw_mat), 5)

    global_medians = {
        name: float(np.median(raw_mat[:, col]))
        for col, name in enumerate(FEATURE_NAMES)
    }

    # Gate 1: Statistical static-null rejection before clustering.
    max_feasible_k = min(
        max(1, int(max_states)),
        n // max(2, int(min_cluster_frames)),
    )
    if null_metric < float(static_null_threshold) or max_feasible_k < 2:
        medoid_pos = int(np.argmin(np.sum(std_mat * std_mat, axis=1)))
        mean_map = {
            name: round(float(np.mean(raw_mat[:, col])), 4)
            for col, name in enumerate(FEATURE_NAMES)
        }
        state_entry = {
            "state_id": 0,
            "label": "uniform_static",
            "frame_count": int(n),
            "fraction": 1.0,
            "medoid_frame": int(frame_indices[medoid_pos]),
            "pca_centroid": [
                round(float(np.mean(pca_coords[:, 0])), 4),
                round(float(np.mean(pca_coords[:, 1])), 4),
            ],
            "mean_descriptors": mean_map,
            "physical_deltas": {
                "solidity_delta": 0.0,
                "aspect_ratio_delta": 0.0,
                "norm_area_delta": 0.0,
                "radial_roughness_delta": 0.0,
                "centroid_speed_delta": 0.0,
                "shape_churn_delta": 0.0,
            },
            "pca_explained_variance": explained_var,
        }
        segments, transitions = _build_timeline_and_transitions(
            frame_indices, ["uniform_static"] * n, max_gap_frames=max_gap_frames
        )
        return MorphologyStateSummary(
            entity_id=resolved_entity,
            frame_count=int(n),
            state_count=1,
            state_change_detected=False,
            null_gate_metric=null_metric,
            selection_criterion=(
                "static_null_gate"
                if null_metric < float(static_null_threshold)
                else "insufficient_frames_for_split"
            ),
            silhouette_score=None,
            states=[state_entry],
            timeline_segments=segments,
            transition_matrix=transitions,
        )

    # Gate 2: Deterministic K-Means++ sweep with BIC + Silhouette selection.
    active_cols = np.where(np.std(std_mat, axis=0) > 1e-8)[0]
    x_cluster = std_mat[:, active_cols] if active_cols.size > 0 else std_mat
    d_eff = max(1, int(x_cluster.shape[1]))

    best_choice: tuple[float, int, np.ndarray, np.ndarray, float] | None = None
    best_silhouette = -1.0

    for cand_k in range(2, max_feasible_k + 1):
        cand_labels, cand_centroids, inertia = _kmeans_pp_deterministic(
            x_cluster, k=cand_k, seed=seed, n_init=5
        )
        counts = np.bincount(cand_labels, minlength=cand_k)
        if int(np.min(counts)) < max(2, int(min_cluster_frames)):
            continue
        sil = _silhouette_score_numpy(x_cluster, cand_labels)
        best_silhouette = max(best_silhouette, sil)
        if sil < float(min_silhouette):
            continue
        bic = _gaussian_bic(inertia, n=n, d=d_eff, k=cand_k)
        # Combined objective favors parsimonious BIC weighted by cluster separation.
        combined_score = bic + 0.15 * float(n) * sil
        if best_choice is None or combined_score > best_choice[0]:
            best_choice = (combined_score, cand_k, cand_labels, cand_centroids, sil)

    if best_choice is None:
        medoid_pos = int(np.argmin(np.sum(std_mat * std_mat, axis=1)))
        mean_map = {
            name: round(float(np.mean(raw_mat[:, col])), 4)
            for col, name in enumerate(FEATURE_NAMES)
        }
        segments, transitions = _build_timeline_and_transitions(
            frame_indices, ["uniform_static"] * n, max_gap_frames=max_gap_frames
        )
        return MorphologyStateSummary(
            entity_id=resolved_entity,
            frame_count=int(n),
            state_count=1,
            state_change_detected=False,
            null_gate_metric=null_metric,
            selection_criterion="silhouette_null_rejection",
            silhouette_score=(
                round(best_silhouette, 4) if best_silhouette > -1.0 else None
            ),
            physical_deltas={
                "area_delta_pct": 0.0,
                "aspect_delta_pct": 0.0,
                "solidity_delta": 0.0,
                "centroid_shift_px": 0.0,
                "centroid_shift_body_lengths": 0.0,
            },
            states=[
                {
                    "state_id": 0,
                    "label": "uniform_static",
                    "frame_count": int(n),
                    "fraction": 1.0,
                    "medoid_frame": int(frame_indices[medoid_pos]),
                    "pca_centroid": [
                        round(float(np.mean(pca_coords[:, 0])), 4),
                        round(float(np.mean(pca_coords[:, 1])), 4),
                    ],
                    "mean_descriptors": mean_map,
                    "pca_explained_variance": explained_var,
                }
            ],
            timeline_segments=segments,
            transition_matrix=transitions,
        )

    _, chosen_k, raw_labels, _, chosen_sil = best_choice
    smoothed_labels = _smooth_state_sequence(
        raw_labels,
        frame_indices,
        min_dwell_frames=min_dwell_frames,
        max_gap_frames=max_gap_frames,
    )

    # Re-index surviving states deterministically by first occurrence frame.
    surviving = sorted(
        set(int(v) for v in smoothed_labels.tolist()),
        key=lambda cid: int(np.argmax(smoothed_labels == cid)),
    )
    if len(surviving) <= 1:
        medoid_pos = int(np.argmin(np.sum(std_mat * std_mat, axis=1)))
        mean_map = {
            name: round(float(np.mean(raw_mat[:, col])), 4)
            for col, name in enumerate(FEATURE_NAMES)
        }
        segments, transitions = _build_timeline_and_transitions(
            frame_indices, ["uniform_static"] * n, max_gap_frames=max_gap_frames
        )
        return MorphologyStateSummary(
            entity_id=resolved_entity,
            frame_count=int(n),
            state_count=1,
            state_change_detected=False,
            null_gate_metric=null_metric,
            selection_criterion="hysteresis_dwell_collapse",
            silhouette_score=None,
            states=[
                {
                    "state_id": 0,
                    "label": "uniform_static",
                    "frame_count": int(n),
                    "fraction": 1.0,
                    "medoid_frame": int(frame_indices[medoid_pos]),
                    "pca_centroid": [
                        round(float(np.mean(pca_coords[:, 0])), 4),
                        round(float(np.mean(pca_coords[:, 1])), 4),
                    ],
                    "mean_descriptors": mean_map,
                    "physical_deltas": {
                        "solidity_delta": 0.0,
                        "aspect_ratio_delta": 0.0,
                        "norm_area_delta": 0.0,
                        "radial_roughness_delta": 0.0,
                        "centroid_speed_delta": 0.0,
                        "shape_churn_delta": 0.0,
                    },
                    "pca_explained_variance": explained_var,
                }
            ],
            timeline_segments=segments,
            transition_matrix=transitions,
        )

    remap = {old_id: new_id for new_id, old_id in enumerate(surviving)}
    final_ids = np.asarray([remap[int(v)] for v in smoothed_labels], dtype=np.int64)

    preliminary_states: list[dict[str, Any]] = []
    used_names: dict[str, int] = defaultdict(int)
    id_to_label: dict[int, str] = {}

    for sid in range(len(surviving)):
        mask = final_ids == sid
        idxs = np.where(mask)[0]
        sub_raw = raw_mat[mask]
        sub_std = x_cluster[mask]
        center = np.mean(sub_std, axis=0)
        dists = np.sum((sub_std - center) ** 2, axis=1)
        medoid_local = int(np.argmin(dists))
        medoid_global = int(idxs[medoid_local])

        mean_map = {
            name: round(float(np.mean(sub_raw[:, col])), 4)
            for col, name in enumerate(FEATURE_NAMES)
        }
        base_lbl, deltas = _physics_state_label(mean_map, global_medians)
        used_names[base_lbl] += 1
        final_lbl = (
            base_lbl
            if used_names[base_lbl] == 1
            else f"{base_lbl}_{used_names[base_lbl]}"
        )
        id_to_label[sid] = final_lbl
        preliminary_states.append(
            {
                "state_id": int(sid),
                "label": final_lbl,
                "frame_count": int(idxs.size),
                "fraction": round(float(idxs.size) / float(n), 4),
                "medoid_frame": int(frame_indices[medoid_global]),
                "pca_centroid": [
                    round(float(np.mean(pca_coords[mask, 0])), 4),
                    round(float(np.mean(pca_coords[mask, 1])), 4),
                ],
                "mean_descriptors": mean_map,
                "physical_deltas": deltas,
                "pca_explained_variance": explained_var,
            }
        )

    # Optional single-call VLM medoid inspection & consolidation.
    selection_criterion = "bic_silhouette"
    if vlm_consolidator is not None and len(preliminary_states) >= 2:
        try:
            mapping = vlm_consolidator(resolved_entity, list(preliminary_states))
            if isinstance(mapping, Mapping) and mapping:
                for sid in list(id_to_label.keys()):
                    cand = mapping.get(sid, mapping.get(str(sid)))
                    if cand is not None and str(cand).strip():
                        id_to_label[sid] = str(cand).strip()
                selection_criterion = "bic_silhouette_vlm_consolidated"
        except Exception:
            logger.debug(
                "VLM morphology state consolidator failed; keeping unsupervised state labels.",
                exc_info=True,
            )

    # Recompute exact pooled descriptors, PCA centroids, and medoids over merged clusters.
    frame_labels = [id_to_label[int(sid)] for sid in final_ids]
    grouped_cluster_ids: dict[str, list[int]] = defaultdict(list)
    for entry in preliminary_states:
        sid_int = int(entry["state_id"])
        grouped_cluster_ids[id_to_label[sid_int]].append(sid_int)

    final_states: list[dict[str, Any]] = []
    for new_sid, (lbl, source_sids) in enumerate(grouped_cluster_ids.items()):
        merged_mask = np.isin(final_ids, source_sids)
        idxs = np.where(merged_mask)[0]
        sub_raw = raw_mat[merged_mask]
        sub_std = x_cluster[merged_mask]
        center = np.mean(sub_std, axis=0)
        dists = np.sum((sub_std - center) ** 2, axis=1)
        medoid_global = int(idxs[int(np.argmin(dists))])
        pooled_means = {
            name: round(float(np.mean(sub_raw[:, col])), 4)
            for col, name in enumerate(FEATURE_NAMES)
        }
        _, pooled_deltas = _physics_state_label(pooled_means, global_medians)
        final_states.append(
            {
                "state_id": new_sid,
                "label": lbl,
                "frame_count": int(idxs.size),
                "fraction": round(float(idxs.size) / float(n), 4),
                "medoid_frame": int(frame_indices[medoid_global]),
                "pca_centroid": [
                    round(float(np.mean(pca_coords[merged_mask, 0])), 4),
                    round(float(np.mean(pca_coords[merged_mask, 1])), 4),
                ],
                "mean_descriptors": pooled_means,
                "physical_deltas": pooled_deltas,
                "merged_source_cluster_ids": list(source_sids),
                "pca_explained_variance": explained_var,
            }
        )

    segments, transitions = _build_timeline_and_transitions(
        frame_indices, frame_labels, max_gap_frames=max_gap_frames
    )
    return MorphologyStateSummary(
        entity_id=resolved_entity,
        frame_count=int(n),
        state_count=len(final_states),
        state_change_detected=len(final_states) > 1,
        null_gate_metric=null_metric,
        selection_criterion=selection_criterion,
        silhouette_score=round(float(chosen_sil), 4),
        states=final_states,
        timeline_segments=segments,
        transition_matrix=transitions,
    )


def observations_from_track_artifacts(
    artifacts: Sequence[TrackArtifact],
) -> dict[str, list[EntityFrameObservation]]:
    """Group :class:`TrackArtifact` instances into per-entity geometric observations."""
    grouped: dict[str, list[EntityFrameObservation]] = defaultdict(list)
    for art in artifacts:
        entity_id = str(art.track_id or art.label or "entity").strip() or "entity"
        poly: tuple[tuple[float, float], ...] = ()
        flow_mag: float | None = None
        if isinstance(art.meta, dict):
            raw_poly = art.meta.get("polygon") or art.meta.get("points")
            if isinstance(raw_poly, list) and len(raw_poly) >= 3:
                parsed_pts: list[tuple[float, float]] = []
                for pt in raw_poly:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        try:
                            parsed_pts.append((float(pt[0]), float(pt[1])))
                        except Exception:
                            continue
                if len(parsed_pts) >= 3:
                    poly = tuple(parsed_pts)
            raw_flow = art.meta.get("optical_flow_magnitude")
            if raw_flow is None:
                raw_flow = art.meta.get("motion_index")
            if raw_flow is not None and not isinstance(raw_flow, bool):
                try:
                    cand_flow = float(raw_flow)
                    if math.isfinite(cand_flow) and cand_flow >= 0.0:
                        flow_mag = cand_flow
                except Exception:
                    flow_mag = None
        bbox = (
            (
                float(art.bbox_xyxy[0]),
                float(art.bbox_xyxy[1]),
                float(art.bbox_xyxy[2]),
                float(art.bbox_xyxy[3]),
            )
            if art.bbox_xyxy and len(art.bbox_xyxy) == 4
            else None
        )
        if not poly and bbox is None:
            continue
        grouped[entity_id].append(
            EntityFrameObservation(
                entity_id=entity_id,
                frame_index=int(art.frame_index),
                polygon=poly,
                bbox_xyxy=bbox,
                optical_flow_magnitude=flow_mag,
                meta=dict(art.meta) if isinstance(art.meta, dict) else {},
            )
        )
    return {
        k: sorted(v, key=lambda o: o.frame_index) for k, v in sorted(grouped.items())
    }


def load_entity_observations_from_source(
    source_path: str | Path,
    *,
    include_zones: bool = False,
) -> dict[str, list[EntityFrameObservation]]:
    """Load per-entity polygon/bbox observations from LabelMe dir, NDJSON store, or tracks NDJSON.

    Handles Annolid's dual annotation storage consistently: when reading a
    directory, merges both disk ``*.json`` frames and any ``*_annotations.ndjson``
    store (honoring append-only delete tombstones) without double-counting frames,
    and excludes static arena zone shapes unless ``include_zones=True``.
    """
    path = Path(source_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Annotation or track source not found: {source_path}")

    frame_records: dict[int, list[dict[str, Any]]] = {}

    if path.is_file():
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("shapes"), list):
                fidx = _extract_frame_number(path.stem, fallback=0)
                frame_records[fidx] = list(payload["shapes"])
        else:
            # NDJSON: either AnnotationStore (*_annotations.ndjson) or TrackArtifact NDJSON.
            return _load_observations_from_ndjson_file(
                path, include_zones=include_zones
            )
    elif path.is_dir():
        # 1. Load NDJSON AnnotationStore(s) first, then let disk .json override (seed priority).
        for ndjson_file in sorted(path.glob("*_annotations.ndjson")):
            _merge_annotation_store_file(ndjson_file, frame_records)
        for json_file in sorted(path.glob("*.json")):
            fname_low = json_file.name.lower()
            if (
                fname_low.endswith("_zones.json")
                or fname_low.endswith("_tracking_stats.json")
                or fname_low.endswith("_manifest.json")
                or fname_low.endswith("_calibration.json")
            ):
                continue
            try:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict) or not isinstance(
                payload.get("shapes"), list
            ):
                continue
            img_path_val = payload.get("imagePath")
            # Skip non-frame JSONs (e.g., zone definition files) that carry no imagePath
            # and do not match a trailing frame number pattern.
            if not img_path_val and not re.search(r"(?:^|[_-])\d+$", json_file.stem):
                continue
            fidx = _extract_frame_number(
                str(img_path_val or json_file.stem),
                fallback=_extract_frame_number(json_file.stem, fallback=-1),
            )
            if fidx < 0:
                continue
            frame_records[fidx] = list(payload["shapes"])

    return _shapes_by_frame_to_observations(frame_records, include_zones=include_zones)


def _merge_annotation_store_file(
    ndjson_path: Path,
    frame_records: dict[int, list[dict[str, Any]]],
) -> None:
    with ndjson_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            fidx = row.get("frame", row.get("frame_index"))
            if fidx is None:
                fidx = _extract_frame_number(
                    str(row.get("imagePath") or ""), fallback=idx
                )
            try:
                frame_num = int(fidx)
            except Exception:
                continue
            # Honor append-only AnnotationStore tombstones by removing prior frame records.
            if row.get("_deleted") or row.get("deleted"):
                frame_records.pop(frame_num, None)
                continue
            shapes = row.get("shapes")
            if not isinstance(shapes, list):
                continue
            frame_records[frame_num] = list(shapes)


def _load_observations_from_ndjson_file(
    ndjson_path: Path,
    *,
    include_zones: bool = False,
) -> dict[str, list[EntityFrameObservation]]:
    frame_records: dict[int, list[dict[str, Any]]] = {}
    saw_shape_rows = False
    artifacts: list[TrackArtifact] = []
    with ndjson_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            if str(row.get("version") or "").strip().lower() == "opticalflow":
                continue
            if (
                isinstance(row.get("shapes"), list)
                or row.get("_deleted")
                or row.get("deleted")
            ):
                saw_shape_rows = True
                fidx = row.get("frame", row.get("frame_index"))
                if fidx is None:
                    fidx = _extract_frame_number(
                        str(row.get("imagePath") or ""), fallback=line_no - 1
                    )
                try:
                    frame_num = int(fidx)
                except Exception:
                    continue
                if row.get("_deleted") or row.get("deleted"):
                    frame_records.pop(frame_num, None)
                    continue
                frame_records[frame_num] = list(row["shapes"])
            else:
                fidx = row.get("frame_index", row.get("frame", row.get("frame_id")))
                if fidx is None:
                    continue
                try:
                    frame_num = int(fidx)
                except Exception:
                    continue
                bbox = row.get("bbox_xyxy")
                bbox_list = None
                if isinstance(bbox, list) and len(bbox) == 4:
                    try:
                        parsed_bbox = [
                            float(bbox[0]),
                            float(bbox[1]),
                            float(bbox[2]),
                            float(bbox[3]),
                        ]
                        if all(math.isfinite(v) for v in parsed_bbox):
                            bbox_list = parsed_bbox
                    except (TypeError, ValueError):
                        bbox_list = None
                meta = (
                    dict(row.get("meta") or {})
                    if isinstance(row.get("meta"), dict)
                    else {}
                )
                if isinstance(row.get("polygon"), list) and "polygon" not in meta:
                    meta["polygon"] = row["polygon"]
                if isinstance(row.get("points"), list) and "points" not in meta:
                    meta["points"] = row["points"]
                if (
                    row.get("optical_flow_magnitude") is not None
                    and "optical_flow_magnitude" not in meta
                ):
                    meta["optical_flow_magnitude"] = row["optical_flow_magnitude"]
                if row.get("motion_index") is not None and "motion_index" not in meta:
                    meta["motion_index"] = row["motion_index"]
                artifacts.append(
                    TrackArtifact(
                        artifact_id=str(row.get("artifact_id") or f"row_{line_no}"),
                        frame_index=frame_num,
                        track_id=(
                            str(row.get("track_id")) if row.get("track_id") else None
                        ),
                        label=(str(row.get("label")) if row.get("label") else None),
                        bbox_xyxy=bbox_list,
                        source="ndjson",
                        meta=meta,
                    )
                )

    if saw_shape_rows:
        return _shapes_by_frame_to_observations(
            frame_records, include_zones=include_zones
        )
    return observations_from_track_artifacts(artifacts)


def _shapes_by_frame_to_observations(
    frame_records: Mapping[int, Sequence[dict[str, Any]]],
    *,
    include_zones: bool = False,
) -> dict[str, list[EntityFrameObservation]]:
    grouped: dict[str, list[EntityFrameObservation]] = defaultdict(list)
    for fidx in sorted(frame_records.keys()):
        for shape in frame_records[fidx]:
            if not isinstance(shape, dict):
                continue
            if not include_zones and is_zone_shape_payload(shape):
                continue
            label = str(shape.get("label") or "").strip()
            if not label:
                continue
            shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
            if shape_type in {"point", "line", "linestrip"}:
                continue
            raw_pts = shape.get("points")
            if not isinstance(raw_pts, list) or len(raw_pts) < 2:
                continue
            pts: list[tuple[float, float]] = []
            for p in raw_pts:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        pts.append((float(p[0]), float(p[1])))
                    except Exception:
                        continue
            group_id = shape.get("group_id")
            entity_id = f"{label}#{group_id}" if group_id not in (None, "") else label
            shape_flow_mag: float | None = None
            raw_flow_val = shape.get("optical_flow_magnitude")
            if raw_flow_val is None:
                raw_flow_val = shape.get("motion_index")
            if raw_flow_val is not None and not isinstance(raw_flow_val, bool):
                try:
                    parsed_flow = float(raw_flow_val)
                    if math.isfinite(parsed_flow) and parsed_flow >= 0.0:
                        shape_flow_mag = parsed_flow
                except (TypeError, ValueError):
                    shape_flow_mag = None
            if shape_type == "rectangle" and len(pts) >= 2:
                bbox = (
                    min(pts[0][0], pts[1][0]),
                    min(pts[0][1], pts[1][1]),
                    max(pts[0][0], pts[1][0]),
                    max(pts[0][1], pts[1][1]),
                )
                grouped[entity_id].append(
                    EntityFrameObservation(
                        entity_id=entity_id,
                        frame_index=int(fidx),
                        bbox_xyxy=bbox,
                        optical_flow_magnitude=shape_flow_mag,
                    )
                )
            elif len(pts) >= 3:
                grouped[entity_id].append(
                    EntityFrameObservation(
                        entity_id=entity_id,
                        frame_index=int(fidx),
                        polygon=tuple(pts),
                        optical_flow_magnitude=shape_flow_mag,
                    )
                )
    return {
        k: sorted(v, key=lambda o: o.frame_index) for k, v in sorted(grouped.items())
    }


def _extract_frame_number(text: str, *, fallback: int = 0) -> int:
    raw = str(text or "").strip()
    if raw:
        # Strip file extension (e.g. '.jp2', '.mp4') so extension digits are never
        # mistaken for the frame number.
        p = Path(raw)
        if p.suffix and re.fullmatch(r"\.[A-Za-z0-9]{1,5}", p.suffix):
            raw = p.stem
    matches = _FRAME_NUM_RE.findall(raw)
    if not matches:
        return int(fallback)
    return int(matches[-1])


def discover_morphology_states_multi(
    observations_by_entity: Mapping[str, Sequence[EntityFrameObservation]],
    *,
    max_states: int = 6,
    min_cluster_frames: int = 3,
    static_null_threshold: float = 0.08,
    min_silhouette: float = 0.22,
    min_dwell_frames: int = 3,
    max_gap_frames: int = 5,
    seed: int = 42,
    vlm_consolidator: VLMMorphologyConsolidator | None = None,
) -> dict[str, MorphologyStateSummary]:
    """Run morphological state discovery across all entities in a recording."""
    return {
        entity_id: discover_morphology_states(
            obs_list,
            entity_id=entity_id,
            max_states=max_states,
            min_cluster_frames=min_cluster_frames,
            static_null_threshold=static_null_threshold,
            min_silhouette=min_silhouette,
            min_dwell_frames=min_dwell_frames,
            max_gap_frames=max_gap_frames,
            seed=seed,
            vlm_consolidator=vlm_consolidator,
        )
        for entity_id, obs_list in sorted(observations_by_entity.items())
    }


__all__ = [
    "EntityFrameObservation",
    "FEATURE_NAMES",
    "FrameShapeDescriptor",
    "VLMMorphologyConsolidator",
    "build_shape_dynamics_matrix",
    "compute_frame_shape_descriptor",
    "compute_pca_manifold",
    "discover_morphology_states",
    "discover_morphology_states_multi",
    "load_entity_observations_from_source",
    "observations_from_track_artifacts",
]
