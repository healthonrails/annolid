"""BoT-SORT-compatible matching facade backed by Annolid's shared tracker primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from annolid.tracker.association import (
    cosine_distance,
    fuse_detection_scores,
    fuse_iou_and_appearance,
    gate_cost_matrix_kalman,
    merge_match_chains,
    solve_linear_assignment,
)
from annolid.utils.bbox import expand_tlbr, pairwise_iou_tlbr

__all__ = [
    "_bbox_ious_numpy",
    "_indices_to_matches",
    "embedding_distance",
    "fuse_iou",
    "fuse_motion",
    "fuse_score",
    "gate_cost_matrix",
    "iou_distance",
    "ious",
    "linear_assignment",
    "merge_matches",
    "tlbr_expand",
    "v_iou_distance",
]


def merge_matches(
    m1: Sequence[tuple[int, int]] | np.ndarray,
    m2: Sequence[tuple[int, int]] | np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[list[tuple[int, int]], tuple[int, ...], tuple[int, ...]]:
    """Compose two index-pair matchings across three sequences of lengths ``(O, P, Q)``."""
    return merge_match_chains(m1, m2, shape)


def _indices_to_matches(
    cost_matrix: np.ndarray,
    indices: Sequence[tuple[int, int]] | np.ndarray,
    thresh: float,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    """Filter candidate ``(row, col)`` index pairs by ``cost_matrix <= thresh``."""
    idx_arr = np.asarray(indices, dtype=int)
    if idx_arr.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_matrix.shape[0])),
            tuple(range(cost_matrix.shape[1])),
        )
    idx_arr = idx_arr.reshape(-1, 2)
    matched_cost = cost_matrix[idx_arr[:, 0], idx_arr[:, 1]]
    matches = idx_arr[matched_cost <= thresh]
    matched_a = set(matches[:, 0].tolist()) if matches.size else set()
    matched_b = set(matches[:, 1].tolist()) if matches.size else set()
    unmatched_a = tuple(i for i in range(cost_matrix.shape[0]) if i not in matched_a)
    unmatched_b = tuple(j for j in range(cost_matrix.shape[1]) if j not in matched_b)
    return matches, unmatched_a, unmatched_b


def linear_assignment(
    cost_matrix: np.ndarray,
    thresh: float,
) -> tuple[np.ndarray, Any, Any]:
    """Solve linear assignment with upper cost limit ``thresh``."""
    cost_arr = np.asarray(cost_matrix, dtype=np.float64)
    if cost_arr.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            tuple(range(cost_arr.shape[0])),
            tuple(range(cost_arr.shape[1])),
        )
    result = solve_linear_assignment(cost_arr, max_cost=thresh, prefer_lap=True)
    return result.matches, result.unmatched_rows, result.unmatched_cols


def _bbox_ious_numpy(atlbrs: Any, btlbrs: Any) -> np.ndarray:
    """Compute pairwise IoU matrix for ``(x1, y1, x2, y2)`` boxes in pure NumPy."""
    return pairwise_iou_tlbr(atlbrs, btlbrs)


def ious(atlbrs: Any, btlbrs: Any) -> np.ndarray:
    """Compute pairwise IoU for all pairs of ``tlbr`` bounding boxes."""
    if len(atlbrs) == 0 or len(btlbrs) == 0:
        return np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float64)

    a_arr = np.ascontiguousarray(atlbrs, dtype=np.float64)
    b_arr = np.ascontiguousarray(btlbrs, dtype=np.float64)
    try:
        from cython_bbox import bbox_overlaps as bbox_ious

        return bbox_ious(a_arr, b_arr)
    except ImportError:
        return pairwise_iou_tlbr(a_arr, b_arr)


def tlbr_expand(tlbr: np.ndarray, scale: float = 1.2) -> np.ndarray:
    """Expand a ``(x1, y1, x2, y2)`` box symmetrically by ``scale``."""
    return expand_tlbr(tlbr, scale=scale, copy=True)


def _extract_tlbrs(items: Sequence[Any], *, use_pred_bbox: bool = False) -> Any:
    if len(items) > 0 and isinstance(items[0], np.ndarray):
        return items
    if use_pred_bbox:
        return [track.tlwh_to_tlbr(track.pred_bbox) for track in items]
    return [track.tlbr for track in items]


def iou_distance(atracks: Sequence[Any], btracks: Sequence[Any]) -> np.ndarray:
    """Compute ``1 - IoU`` distance matrix between two track/box sequences."""
    atlbrs = _extract_tlbrs(atracks)
    btlbrs = _extract_tlbrs(btracks)
    return 1.0 - ious(atlbrs, btlbrs)


def v_iou_distance(atracks: Sequence[Any], btracks: Sequence[Any]) -> np.ndarray:
    """Compute ``1 - IoU`` distance matrix using predicted ``pred_bbox`` fields."""
    atlbrs = _extract_tlbrs(atracks, use_pred_bbox=True)
    btlbrs = _extract_tlbrs(btracks, use_pred_bbox=True)
    return 1.0 - ious(atlbrs, btlbrs)


def embedding_distance(
    tracks: Sequence[Any],
    detections: Sequence[Any],
    metric: str = "cosine",
) -> np.ndarray:
    """Compute pairwise appearance embedding distance between tracks and detections."""
    if not tracks or not detections:
        return np.zeros((len(tracks), len(detections)), dtype=np.float64)

    track_features = np.asarray(
        [track.smooth_feat for track in tracks], dtype=np.float64
    )
    det_features = np.asarray([det.curr_feat for det in detections], dtype=np.float64)
    if metric == "cosine":
        return cosine_distance(track_features, det_features, normalized=False)

    from scipy.spatial.distance import cdist

    return np.maximum(0.0, cdist(track_features, det_features, metric))


def gate_cost_matrix(
    kf: Any,
    cost_matrix: np.ndarray,
    tracks: Sequence[Any],
    detections: Sequence[Any],
    only_position: bool = False,
) -> np.ndarray:
    """Gate unlikely track-detection associations using Mahalanobis distance."""
    if cost_matrix.size == 0:
        return cost_matrix
    measurements = np.asarray([det.to_xywh() for det in detections], dtype=np.float64)
    return gate_cost_matrix_kalman(
        kf,
        cost_matrix,
        tracks,
        measurements,
        only_position=only_position,
        gated_cost=np.inf,
    )


def fuse_motion(
    kf: Any,
    cost_matrix: np.ndarray,
    tracks: Sequence[Any],
    detections: Sequence[Any],
    only_position: bool = False,
    lambda_: float = 0.98,
) -> np.ndarray:
    """Gate by Mahalanobis distance and blend motion cost into ``cost_matrix``."""
    if cost_matrix.size == 0:
        return cost_matrix
    measurements = np.asarray([det.to_xywh() for det in detections], dtype=np.float64)
    return gate_cost_matrix_kalman(
        kf,
        cost_matrix,
        tracks,
        measurements,
        only_position=only_position,
        gated_cost=np.inf,
        lambda_=lambda_,
    )


def fuse_iou(
    cost_matrix: np.ndarray,
    tracks: Sequence[Any],
    detections: Sequence[Any],
) -> np.ndarray:
    """Fuse appearance cost with IoU distance between tracks and detections."""
    if cost_matrix.size == 0:
        return cost_matrix
    return fuse_iou_and_appearance(cost_matrix, iou_distance(tracks, detections))


def fuse_score(
    cost_matrix: np.ndarray,
    detections: Sequence[Any],
) -> np.ndarray:
    """Weight IoU similarity by detection confidence scores."""
    if cost_matrix.size == 0:
        return cost_matrix
    return fuse_detection_scores(cost_matrix, [det.score for det in detections])
