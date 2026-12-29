"""DeepSORT track state, detection record, and cascade multi-object tracker."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from typing import Any

import numpy as np

from annolid.tracker import kalman_filter, match
from annolid.utils.bbox import tlwh_to_tlbr, tlwh_to_xyah, xyah_to_tlwh

__all__ = ["Detection", "Track", "TrackState", "Tracker"]


class Detection:
    """Single-frame bounding-box detection with confidence score and feature vector."""

    def __init__(self, tlwh: Any, confidence: float, feature: Any) -> None:
        self.tlwh = np.asarray(tlwh, dtype=np.float64)
        self.confidence = float(confidence)
        self.feature = np.asarray(feature, dtype=np.float32)

    def to_tlbr(self) -> np.ndarray:
        """Convert bounding box to ``(min x, min y, max x, max y)`` format."""
        return tlwh_to_tlbr(self.tlwh)

    def to_xyah(self) -> np.ndarray:
        """Convert bounding box to ``(cx, cy, aspect_ratio, h)`` format."""
        return tlwh_to_xyah(self.tlwh)


class TrackState(IntEnum):
    """Lifecycle states for DeepSORT single-target tracks."""

    Tentative = 1
    Confirmed = 2
    Deleted = 3


class Track:
    """Single-target track with ``(cx, cy, aspect_ratio, h)`` Kalman state."""

    def __init__(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        track_id: int,
        n_init: int,
        max_age: int,
        feature: Any = None,
    ) -> None:
        self.mean = mean
        self.covariance = covariance
        self.track_id = int(track_id)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.state = TrackState.Tentative
        self.features: list[np.ndarray] = []
        if feature is not None:
            self.features.append(np.asarray(feature))

        self._n_init = int(n_init)
        self._max_age = int(max_age)

    def to_tlwh(self) -> np.ndarray:
        """Return current position in ``(top-left x, top-left y, w, h)`` format."""
        return xyah_to_tlwh(self.mean[:4])

    def to_tlbr(self) -> np.ndarray:
        """Return current position in ``(min x, min y, max x, max y)`` format."""
        return tlwh_to_tlbr(self.to_tlwh())

    def predict(self, kf: kalman_filter.KalmanFilter) -> None:
        """Propagate track state forward one step via ``kf``."""
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf: kalman_filter.KalmanFilter, detection: Detection) -> None:
        """Apply Kalman correction step and append the detection feature."""
        self.mean, self.covariance = kf.update(
            self.mean, self.covariance, detection.to_xyah()
        )
        self.features.append(detection.feature)
        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self) -> None:
        """Mark track as unmatched on the current frame."""
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_tentative(self) -> bool:
        return self.state == TrackState.Tentative

    def is_confirmed(self) -> bool:
        return self.state == TrackState.Confirmed

    def is_deleted(self) -> bool:
        return self.state == TrackState.Deleted


class Tracker:
    """DeepSORT multi-object tracker using appearance cascade and IoU fallback."""

    def __init__(
        self,
        metric: Any,
        max_iou_distance: float = 0.7,
        max_age: int = 100,
        n_init: int = 3,
    ) -> None:
        self.metric = metric
        self.max_iou_distance = float(max_iou_distance)
        self.max_age = int(max_age)
        self.n_init = int(n_init)

        self.kf = kalman_filter.KalmanFilter(state_format="xyah")
        self.tracks: list[Track] = []
        self.next_id = 1

    def predict(self) -> None:
        """Advance all active track Kalman states by one frame."""
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections: Sequence[Detection]) -> None:
        """Associate detections, update tracks, prune deleted tracks, and update gallery."""
        matches, unmatched_tracks, unmatched_detections = self.match(detections)

        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(self.kf, detections[detection_idx])
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            self.init_track(detections[detection_idx])

        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features: list[np.ndarray] = []
        targets: list[int] = []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features.extend(track.features)
            targets.extend([track.track_id] * len(track.features))
            track.features = []

        self.metric.partial_fit(
            np.asarray(features), np.asarray(targets), active_targets
        )

    def match(
        self,
        detections: Sequence[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Run appearance matching cascade followed by IoU matching on recent tracks."""

        def gated_metric(
            tracks: Sequence[Track],
            dets: Sequence[Detection],
            track_indices: Sequence[int],
            detection_indices: Sequence[int],
        ) -> np.ndarray:
            features = np.asarray(
                [dets[i].feature for i in detection_indices], dtype=np.float64
            )
            targets = np.asarray([tracks[i].track_id for i in track_indices])
            cost_matrix = self.metric.distance(features, targets)
            return match.gate_cost_matrix(
                self.kf,
                cost_matrix,
                tracks,
                dets,
                track_indices,
                detection_indices,
            )

        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()
        ]

        matches_a, unmatched_tracks_a, unmatched_detections = match.matching_cascade(
            gated_metric,
            self.metric.matching_threshold,
            self.max_age,
            self.tracks,
            detections,
            confirmed_tracks,
        )

        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update == 1
        ]
        remaining_unmatched_a = [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update != 1
        ]

        matches_b, unmatched_tracks_b, unmatched_detections = match.min_cost_matching(
            match.iou_cost,
            self.max_iou_distance,
            self.tracks,
            detections,
            iou_track_candidates,
            unmatched_detections,
        )

        matches = matches_a + matches_b
        unmatched_tracks = list(set(remaining_unmatched_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def init_track(self, detection: Detection) -> None:
        """Create a new tentative track from an unmatched detection."""
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(
            Track(
                mean,
                covariance,
                self.next_id,
                self.n_init,
                self.max_age,
                detection.feature,
            )
        )
        self.next_id += 1
