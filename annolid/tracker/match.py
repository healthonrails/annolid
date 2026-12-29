"""DeepSORT-compatible matching facade backed by Annolid's shared tracker primitives."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from annolid.tracker.association import (
    CHI2_INV_95 as CHI2INV95,
    INF_COST,
    NearestNeighborDistanceMetric,
    cosine_distance as _cosine,
    gate_cost_matrix_kalman,
    matching_cascade,
    nearest_neighbor_cosine as _nn_cosine,
    nearest_neighbor_euclidean as _nn_euclidean,
    solve_linear_assignment,
    squared_euclidean_distance as _pair_wise,
)
from annolid.utils.bbox import nms_tlwh, pairwise_iou_tlwh

__all__ = [
    "CHI2INV95",
    "INF_COST",
    "NearestNeighborDistanceMetric",
    "_cosine",
    "_nn_cosine",
    "_nn_euclidean",
    "_pair_wise",
    "gate_cost_matrix",
    "iou",
    "iou_cost",
    "matching_cascade",
    "min_cost_matching",
    "non_max_suppression",
]


def iou(bbox: Any, candidates: Any) -> np.ndarray:
    """Compute IoU between one ``tlwh`` bounding box and ``(N, 4)`` candidate boxes."""
    return pairwise_iou_tlwh(bbox, candidates)[0]


def iou_cost(
    tracks: Sequence[Any],
    detections: Sequence[Any],
    track_indices: Sequence[int] | None = None,
    detection_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Compute IoU distance matrix ``1 - IoU`` for tracks and detections."""
    resolved_tracks = (
        list(range(len(tracks))) if track_indices is None else list(track_indices)
    )
    resolved_dets = (
        list(range(len(detections)))
        if detection_indices is None
        else list(detection_indices)
    )
    cost_matrix = np.zeros((len(resolved_tracks), len(resolved_dets)), dtype=np.float64)
    if cost_matrix.size == 0:
        return cost_matrix

    candidates = np.asarray(
        [detections[i].tlwh for i in resolved_dets], dtype=np.float64
    )
    for row, track_idx in enumerate(resolved_tracks):
        if tracks[track_idx].time_since_update > 1:
            cost_matrix[row, :] = INF_COST
            continue
        cost_matrix[row, :] = 1.0 - iou(tracks[track_idx].to_tlwh(), candidates)
    return cost_matrix


def gate_cost_matrix(
    kf: Any,
    cost_matrix: np.ndarray,
    tracks: Sequence[Any],
    detections: Sequence[Any],
    track_indices: Sequence[int],
    detection_indices: Sequence[int],
    gated_cost: float = INF_COST,
    only_position: bool = False,
) -> np.ndarray:
    """Invalidate infeasible track-detection pairs via Mahalanobis distance gating."""
    if cost_matrix.size == 0:
        return cost_matrix
    selected_tracks = [tracks[i] for i in track_indices]
    measurements = np.asarray(
        [detections[i].to_xyah() for i in detection_indices], dtype=np.float64
    )
    return gate_cost_matrix_kalman(
        kf,
        cost_matrix,
        selected_tracks,
        measurements,
        only_position=only_position,
        gated_cost=gated_cost,
    )


def min_cost_matching(
    distance_metric: Callable[
        [Sequence[Any], Sequence[Any], list[int], list[int]], np.ndarray
    ],
    max_distance: float,
    tracks: Sequence[Any],
    detections: Sequence[Any],
    track_indices: Sequence[int] | None = None,
    detection_indices: Sequence[int] | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve minimum-cost linear assignment and reject pairs exceeding ``max_distance``."""
    resolved_tracks = (
        list(range(len(tracks))) if track_indices is None else list(track_indices)
    )
    resolved_dets = (
        list(range(len(detections)))
        if detection_indices is None
        else list(detection_indices)
    )
    if not resolved_tracks or not resolved_dets:
        return [], resolved_tracks, resolved_dets

    cost_matrix = distance_metric(tracks, detections, resolved_tracks, resolved_dets)
    result = solve_linear_assignment(cost_matrix, max_cost=max_distance)
    matches = [
        (resolved_tracks[row], resolved_dets[col])
        for row, col in result.matches.tolist()
    ]
    unmatched_tracks = [resolved_tracks[row] for row in result.unmatched_rows.tolist()]
    unmatched_detections = [
        resolved_dets[col] for col in result.unmatched_cols.tolist()
    ]
    return matches, unmatched_tracks, unmatched_detections


def non_max_suppression(
    boxes: Any,
    max_bbox_overlap: float,
    scores: Any = None,
) -> list[int]:
    """Suppress overlapping ``(x, y, w, h)`` detections using greedy NMS."""
    return nms_tlwh(boxes, max_bbox_overlap, scores=scores, pixel_inclusive=True)
