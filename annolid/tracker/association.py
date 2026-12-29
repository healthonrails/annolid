"""Unified data-association, distance-metric, and gating engine for Annolid trackers.

Consolidates the overlapping assignment, cosine/Euclidean/IoU distance,
Mahalanobis gating, score fusion, and cascade matching algorithms previously
duplicated across DeepSORT (``match.py``) and BoT-SORT (``matching.py``).

Dependency invariant:
    Only NumPy is imported at module level. SciPy (``linear_sum_assignment``)
    and optional ``lap`` are imported lazily inside the solver so lean installs
    can import tracking types without pulling in optional extras.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from annolid.utils.bbox import pairwise_iou_tlbr, pairwise_iou_tlwh

__all__ = [
    "AssignmentResult",
    "CHI2_INV_95",
    "INF_COST",
    "NearestNeighborDistanceMetric",
    "cosine_distance",
    "fuse_detection_scores",
    "fuse_iou_and_appearance",
    "gate_cost_matrix_kalman",
    "iou_cost_matrix_tlbr",
    "iou_cost_matrix_tlwh",
    "matching_cascade",
    "merge_match_chains",
    "nearest_neighbor_cosine",
    "nearest_neighbor_euclidean",
    "solve_linear_assignment",
    "squared_euclidean_distance",
]

INF_COST: float = 1e6

# 0.95 quantile of the chi-square distribution for degrees of freedom 1..9,
# used as Mahalanobis distance gating thresholds (2 DoF position-only, 4 DoF full).
CHI2_INV_95: dict[int, float] = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


@dataclass(frozen=True, slots=True)
class AssignmentResult:
    """Result of solving a 2D linear assignment problem."""

    matches: np.ndarray  # shape (K, 2), dtype int
    unmatched_rows: np.ndarray  # shape (U_r,), dtype int
    unmatched_cols: np.ndarray  # shape (U_c,), dtype int


def solve_linear_assignment(
    cost_matrix: np.ndarray,
    max_cost: float | None = None,
    *,
    prefer_lap: bool = False,
) -> AssignmentResult:
    """Solve minimum-cost linear assignment with optional threshold rejection.

    Non-finite entries (``inf``/``nan``) are replaced safely before calling
    ``scipy.optimize.linear_sum_assignment`` so infeasible rows never raise.
    """
    cost_arr = np.asarray(cost_matrix, dtype=np.float64)
    if cost_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D cost matrix for linear assignment, got shape {cost_arr.shape}"
        )

    n_rows, n_cols = cost_arr.shape
    if n_rows == 0 or n_cols == 0:
        return AssignmentResult(
            matches=np.empty((0, 2), dtype=int),
            unmatched_rows=np.arange(n_rows, dtype=int),
            unmatched_cols=np.arange(n_cols, dtype=int),
        )

    if prefer_lap and max_cost is not None:
        try:
            import lap

            _cost, x, y = lap.lapjv(
                cost_arr, extend_cost=True, cost_limit=float(max_cost)
            )
            matched_pairs = [[ix, int(mx)] for ix, mx in enumerate(x) if mx >= 0]
            matches = (
                np.asarray(matched_pairs, dtype=int)
                if matched_pairs
                else np.empty((0, 2), dtype=int)
            )
            return AssignmentResult(
                matches=matches,
                unmatched_rows=np.where(x < 0)[0].astype(int, copy=False),
                unmatched_cols=np.where(y < 0)[0].astype(int, copy=False),
            )
        except ImportError:
            pass

    finite_vals = cost_arr[np.isfinite(cost_arr)]
    max_finite = float(np.max(finite_vals)) if finite_vals.size else 1.0
    if max_cost is not None:
        threshold = float(max_cost)
        sentinel = max(threshold + 1.0, max_finite + 1.0)
        safe_cost = np.where(
            np.isfinite(cost_arr) & (cost_arr <= threshold),
            cost_arr,
            sentinel,
        )
    else:
        sentinel = max_finite + 1.0
        safe_cost = np.where(np.isfinite(cost_arr), cost_arr, sentinel)

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(safe_cost)
        candidate_pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
    except ImportError:
        from annolid.utils.assignment import (
            solve_linear_assignment as _pure_linear_assignment,
        )

        candidate_pairs = _pure_linear_assignment(safe_cost, use_scipy=False)

    matched_pairs = []
    for r, c in candidate_pairs:
        val = cost_arr[r, c]
        if not np.isfinite(val):
            continue
        if max_cost is not None and val > float(max_cost):
            continue
        matched_pairs.append([int(r), int(c)])

    matched_rows = {pair[0] for pair in matched_pairs}
    matched_cols = {pair[1] for pair in matched_pairs}
    unmatched_rows = np.asarray(
        [r for r in range(n_rows) if r not in matched_rows], dtype=int
    )
    unmatched_cols = np.asarray(
        [c for c in range(n_cols) if c not in matched_cols], dtype=int
    )
    matches = (
        np.asarray(matched_pairs, dtype=int)
        if matched_pairs
        else np.empty((0, 2), dtype=int)
    )
    return AssignmentResult(
        matches=matches,
        unmatched_rows=unmatched_rows,
        unmatched_cols=unmatched_cols,
    )


def squared_euclidean_distance(a: Any, b: Any) -> np.ndarray:
    """Compute pairwise squared Euclidean distances between row vectors."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if len(a_arr) == 0 or len(b_arr) == 0:
        return np.zeros((len(a_arr), len(b_arr)), dtype=np.float64)
    a2 = np.square(a_arr).sum(axis=1)
    b2 = np.square(b_arr).sum(axis=1)
    r2 = -2.0 * np.dot(a_arr, b_arr.T) + a2[:, None] + b2[None, :]
    return np.clip(r2, 0.0, float(np.inf))


def cosine_distance(a: Any, b: Any, *, normalized: bool = False) -> np.ndarray:
    """Compute pairwise cosine distance ``1 - cos(a, b)`` safely.

    Zero-norm vectors are guarded via a ``1e-12`` floor so outputs stay finite.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if len(a_arr) == 0 or len(b_arr) == 0:
        return np.zeros((len(a_arr), len(b_arr)), dtype=np.float64)
    if not normalized:
        a_norms = np.maximum(np.linalg.norm(a_arr, axis=1, keepdims=True), 1e-12)
        b_norms = np.maximum(np.linalg.norm(b_arr, axis=1, keepdims=True), 1e-12)
        a_arr = a_arr / a_norms
        b_arr = b_arr / b_norms
    return np.maximum(0.0, 1.0 - np.dot(a_arr, b_arr.T))


def nearest_neighbor_euclidean(x: Any, y: Any) -> np.ndarray:
    """Minimum squared Euclidean distance from each sample in ``y`` to set ``x``."""
    distances = squared_euclidean_distance(x, y)
    return np.maximum(0.0, distances.min(axis=0))


def nearest_neighbor_cosine(x: Any, y: Any) -> np.ndarray:
    """Minimum cosine distance from each sample in ``y`` to set ``x``."""
    distances = cosine_distance(x, y)
    return distances.min(axis=0)


class NearestNeighborDistanceMetric:
    """Per-target appearance gallery with nearest-neighbor cosine or Euclidean distance."""

    def __init__(
        self,
        metric: str,
        matching_threshold: float,
        budget: int | None = None,
    ) -> None:
        if metric == "euclidean":
            self.metric: Callable[[Any, Any], np.ndarray] = nearest_neighbor_euclidean
        elif metric == "cosine":
            self.metric = nearest_neighbor_cosine
        else:
            raise ValueError(f"Invalid metric: {metric!r}")
        self.matching_threshold = float(matching_threshold)
        self.budget = budget
        self.samples: dict[Any, list[np.ndarray]] = {}

    def partial_fit(
        self,
        features: Iterable[Any],
        targets: Iterable[Any],
        active_targets: Iterable[Any],
    ) -> None:
        """Append observed features and prune inactive targets."""
        for feature, target in zip(features, targets):
            gallery = self.samples.setdefault(target, [])
            gallery.append(np.asarray(feature))
            if self.budget is not None:
                self.samples[target] = gallery[-self.budget :]
        self.samples = {k: self.samples[k] for k in active_targets if k in self.samples}

    def distance(self, features: Any, targets: Sequence[Any]) -> np.ndarray:
        """Compute ``(len(targets), len(features))`` nearest-neighbor distance matrix."""
        feat_arr = np.asarray(features)
        n_targets = len(targets)
        n_features = len(feat_arr)
        cost_matrix = np.zeros((n_targets, n_features), dtype=np.float64)
        if n_targets == 0 or n_features == 0:
            return cost_matrix
        for i, target in enumerate(targets):
            gallery = self.samples.get(target)
            if not gallery:
                cost_matrix[i, :] = 1.0
            else:
                cost_matrix[i, :] = self.metric(gallery, feat_arr)
        return cost_matrix


def iou_cost_matrix_tlbr(boxes_a: Any, boxes_b: Any) -> np.ndarray:
    """Compute IoU distance matrix ``1 - IoU`` for ``(x1, y1, x2, y2)`` boxes."""
    return 1.0 - pairwise_iou_tlbr(boxes_a, boxes_b)


def iou_cost_matrix_tlwh(boxes_a: Any, boxes_b: Any) -> np.ndarray:
    """Compute IoU distance matrix ``1 - IoU`` for ``(x1, y1, w, h)`` boxes."""
    return 1.0 - pairwise_iou_tlwh(boxes_a, boxes_b)


def gate_cost_matrix_kalman(
    kf: Any,
    cost_matrix: np.ndarray,
    tracks: Sequence[Any],
    measurements: np.ndarray,
    *,
    only_position: bool = False,
    gated_cost: float = np.inf,
    lambda_: float | None = None,
) -> np.ndarray:
    """Gate unlikely track-detection pairs by Mahalanobis distance.

    When ``lambda_`` is provided, also blends gating distance into the cost:
    ``cost = lambda_ * cost + (1 - lambda_) * gating_distance``.
    """
    if cost_matrix.size == 0:
        return cost_matrix

    gating_dim = 2 if only_position else 4
    gating_threshold = CHI2_INV_95[gating_dim]
    meas_arr = np.asarray(measurements, dtype=np.float64)

    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, meas_arr, only_position=only_position
        )
        cost_matrix[row, gating_distance > gating_threshold] = gated_cost
        if lambda_ is not None:
            lam = float(lambda_)
            cost_matrix[row] = lam * cost_matrix[row] + (1.0 - lam) * gating_distance
    return cost_matrix


def fuse_detection_scores(
    cost_matrix: np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Weight IoU similarity ``(1 - cost)`` by detection confidence scores."""
    if cost_matrix.size == 0:
        return cost_matrix
    det_scores = np.asarray(scores, dtype=np.float64)[None, :]
    iou_sim = 1.0 - cost_matrix
    return 1.0 - (iou_sim * det_scores)


def fuse_iou_and_appearance(
    appearance_cost: np.ndarray,
    iou_cost: np.ndarray,
) -> np.ndarray:
    """Combine appearance cost and IoU cost using mean similarity modulation."""
    if appearance_cost.size == 0:
        return appearance_cost
    reid_sim = 1.0 - appearance_cost
    iou_sim = 1.0 - iou_cost
    return 1.0 - (reid_sim * (1.0 + iou_sim) / 2.0)


def matching_cascade(
    distance_metric: Callable[
        [Sequence[Any], Sequence[Any], list[int], list[int]], np.ndarray
    ],
    max_distance: float,
    cascade_depth: int,
    tracks: Sequence[Any],
    detections: Sequence[Any],
    track_indices: Sequence[int] | None = None,
    detection_indices: Sequence[int] | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Recency-prioritized DeepSORT matching cascade."""
    resolved_tracks = (
        list(range(len(tracks))) if track_indices is None else list(track_indices)
    )
    unmatched_detections = (
        list(range(len(detections)))
        if detection_indices is None
        else list(detection_indices)
    )
    matches: list[tuple[int, int]] = []

    for level in range(int(cascade_depth)):
        if not unmatched_detections:
            break

        level_tracks = [
            idx for idx in resolved_tracks if tracks[idx].time_since_update == 1 + level
        ]
        if not level_tracks:
            continue

        cost_matrix = distance_metric(
            tracks, detections, level_tracks, unmatched_detections
        )
        res = solve_linear_assignment(cost_matrix, max_cost=max_distance)
        for row, col in res.matches.tolist():
            matches.append((level_tracks[row], unmatched_detections[col]))
        unmatched_detections = [
            unmatched_detections[col] for col in res.unmatched_cols.tolist()
        ]

    matched_track_set = {track_idx for track_idx, _ in matches}
    unmatched_tracks = [idx for idx in resolved_tracks if idx not in matched_track_set]
    return matches, unmatched_tracks, unmatched_detections


def merge_match_chains(
    m1: Sequence[tuple[int, int]] | np.ndarray,
    m2: Sequence[tuple[int, int]] | np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[list[tuple[int, int]], tuple[int, ...], tuple[int, ...]]:
    """Compose two index-pair matchings ``(O -> P)`` and ``(P -> Q)`` into ``(O -> Q)``."""
    num_o, _num_p, num_q = shape
    right_by_mid: dict[int, list[int]] = {}
    for mid, q_idx in m2:
        right_by_mid.setdefault(int(mid), []).append(int(q_idx))

    merged_set: set[tuple[int, int]] = set()
    for o_idx, mid in m1:
        for q_idx in right_by_mid.get(int(mid), ()):
            merged_set.add((int(o_idx), q_idx))

    matches = sorted(merged_set)
    matched_o = {o for o, _ in matches}
    matched_q = {q for _, q in matches}
    unmatched_o = tuple(i for i in range(num_o) if i not in matched_o)
    unmatched_q = tuple(j for j in range(num_q) if j not in matched_q)
    return matches, unmatched_o, unmatched_q
