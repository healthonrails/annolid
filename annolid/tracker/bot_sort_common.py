"""Shared track model, association helpers, and unified engine for BoT-SORT trackers."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from annolid.tracker import matching
from annolid.tracker.basetrack import BaseTrack, TrackIdGenerator, TrackState
from annolid.tracker.gmc import GMC
from annolid.tracker.kalman_filter import KalmanFilter
from annolid.utils.bbox import (
    tlbr_to_tlwh as _tlbr_to_tlwh,
    tlwh_to_tlbr as _tlwh_to_tlbr,
    tlwh_to_xyah as _tlwh_to_xyah,
    tlwh_to_xywh as _tlwh_to_xywh,
)

__all__ = [
    "BaseBoTSORT",
    "BaseBoTSORTTrack",
    "BoTSORTConfig",
    "apply_track_matches",
    "finalize_strack_state",
    "joint_stracks",
    "remove_duplicate_stracks",
    "split_confirmed_stracks",
    "sub_stracks",
]


@dataclass(frozen=True)
class BoTSORTConfig:
    """Typed configuration for BoT-SORT trackers."""

    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.3
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    cmc_method: str = "sparseOptFlow"
    frame_rate: float = 30.0
    lambda_: float = 0.985
    with_reid: bool = False
    mot20: bool = False
    name: str | None = None
    ablation: bool = False


class BaseBoTSORTTrack(BaseTrack):
    """Shared Kalman state, ReID EMA feature buffer, and bbox math for BoT-SORT tracks."""

    shared_kalman = KalmanFilter(state_format="xywh")

    def __init__(
        self,
        tlwh: Any,
        score: float,
        feat: Any = None,
        feat_history: int = 50,
    ) -> None:
        super().__init__()
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter: KalmanFilter | None = None
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None
        self.is_activated = False

        self.score = float(score)
        self.tracklet_len = 0

        self.smooth_feat: np.ndarray | None = None
        self.curr_feat: np.ndarray | None = None
        self.features: deque[np.ndarray] = deque([], maxlen=feat_history)
        self.alpha = 0.9
        if feat is not None:
            self.update_features(feat)

    def update_features(self, feat: Any) -> None:
        feat_arr = np.asarray(feat, dtype=np.float64).copy()
        norm = float(np.linalg.norm(feat_arr))
        if norm <= 0.0 or not np.isfinite(norm):
            return
        feat_arr /= norm
        self.curr_feat = feat_arr
        if self.smooth_feat is None:
            self.smooth_feat = feat_arr.copy()
        else:
            self.smooth_feat = (
                self.alpha * self.smooth_feat + (1.0 - self.alpha) * feat_arr
            )
        self.features.append(feat_arr)
        smooth_norm = float(np.linalg.norm(self.smooth_feat))
        if smooth_norm > 0.0 and np.isfinite(smooth_norm):
            self.smooth_feat /= smooth_norm

    def predict(self) -> None:
        if self.mean is None or self.covariance is None or self.kalman_filter is None:
            return
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0.0
            mean_state[7] = 0.0
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    @classmethod
    def multi_predict(cls, stracks: Sequence[BaseBoTSORTTrack]) -> None:
        if not stracks:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks], dtype=np.float64)
        multi_covariance = np.asarray(
            [st.covariance for st in stracks], dtype=np.float64
        )
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i, 6] = 0.0
                multi_mean[i, 7] = 0.0
        multi_mean, multi_covariance = cls.shared_kalman.multi_predict(
            multi_mean, multi_covariance
        )
        for st, mean, cov in zip(stracks, multi_mean, multi_covariance):
            st.mean = mean
            st.covariance = cov

    @staticmethod
    def multi_gmc(
        stracks: Sequence[BaseBoTSORTTrack],
        H: np.ndarray | None = None,
    ) -> None:
        if not stracks:
            return
        warp = (
            np.eye(2, 3, dtype=np.float64)
            if H is None
            else np.asarray(H, dtype=np.float64)
        )
        rot = warp[:2, :2]
        rot_8x8 = np.kron(np.eye(4, dtype=np.float64), rot)
        trans = warp[:2, 2]

        for st in stracks:
            if st.mean is None or st.covariance is None:
                continue
            mean = rot_8x8 @ st.mean.copy()
            mean[:2] += trans
            cov = rot_8x8 @ st.covariance @ rot_8x8.T
            st.mean = mean
            st.covariance = cov

    def activate(
        self,
        kalman_filter: KalmanFilter,
        frame_id: int,
        *,
        id_generator: TrackIdGenerator | None = None,
    ) -> None:
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = (
            id_generator.next_id() if id_generator is not None else self.next_id()
        )
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xywh(self._tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(
        self,
        new_track: BaseBoTSORTTrack,
        frame_id: int,
        new_id: bool = False,
        *,
        id_generator: TrackIdGenerator | None = None,
    ) -> None:
        if (
            self.kalman_filter is not None
            and self.mean is not None
            and self.covariance is not None
        ):
            self.mean, self.covariance = self.kalman_filter.update(
                self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh)
            )
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = (
                id_generator.next_id() if id_generator is not None else self.next_id()
            )
        self.score = new_track.score

    def update(self, new_track: BaseBoTSORTTrack, frame_id: int) -> None:
        """Update a matched track with a new detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1
        if (
            self.kalman_filter is not None
            and self.mean is not None
            and self.covariance is not None
        ):
            self.mean, self.covariance = self.kalman_filter.update(
                self.mean, self.covariance, self.tlwh_to_xywh(new_track.tlwh)
            )
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score

    @property
    def tlwh(self) -> np.ndarray:
        """Current position in ``(top-left x, top-left y, width, height)`` format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2.0
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        """Current position in ``(min x, min y, max x, max y)`` format."""
        return _tlwh_to_tlbr(self.tlwh)

    @property
    def xywh(self) -> np.ndarray:
        """Current position in ``(center x, center y, width, height)`` format."""
        return _tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlwh_to_xyah(tlwh: Any) -> np.ndarray:
        """Convert ``(x, y, w, h)`` to ``(cx, cy, aspect_ratio, h)``."""
        return _tlwh_to_xyah(tlwh)

    @staticmethod
    def tlwh_to_xywh(tlwh: Any) -> np.ndarray:
        """Convert ``(x, y, w, h)`` to ``(cx, cy, w, h)``."""
        return _tlwh_to_xywh(tlwh)

    def to_xywh(self) -> np.ndarray:
        return self.tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr: Any) -> np.ndarray:
        return _tlbr_to_tlwh(tlbr)

    @staticmethod
    def tlwh_to_tlbr(tlwh: Any) -> np.ndarray:
        return _tlwh_to_tlbr(tlwh)

    def __repr__(self) -> str:
        return f"OT_{self.track_id}_({self.start_frame}-{self.end_frame})"


class BaseBoTSORT:
    """Unified two-stage BYTE/BoT-SORT association engine for single- and multi-class tracking."""

    track_cls: type[BaseBoTSORTTrack] = BaseBoTSORTTrack

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.3,
        proximity_thresh: float = 0.5,
        appearance_thresh: float = 0.25,
        cmc_method: str = "sparseOptFlow",
        frame_rate: float = 30.0,
        lambda_: float = 0.985,
        gmc_verbose: Any = None,
    ) -> None:
        self.tracked_stracks: list[Any] = []
        self.lost_stracks: list[Any] = []
        self.removed_stracks: list[Any] = []
        self._id_generator = TrackIdGenerator()

        self.frame_id = 0
        self.lambda_ = float(lambda_)
        self.match_thresh = float(match_thresh)
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)

        self.buffer_size = int(float(frame_rate) / 30.0 * int(track_buffer))
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter(state_format="xywh")

        self.proximity_thresh = float(proximity_thresh)
        self.appearance_thresh = float(appearance_thresh)
        self.gmc = GMC(
            method=cmc_method,
            verbose=[None, False] if gmc_verbose is None else gmc_verbose,
        )

    def close(self) -> None:
        """Release any resources held by the underlying GMC estimator."""
        gmc = getattr(self, "gmc", None)
        if gmc is not None and hasattr(gmc, "close"):
            gmc.close()

    def __enter__(self) -> BaseBoTSORT:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _effective_match_thresh(self) -> float:
        return self.match_thresh

    def _parse_detections(
        self,
        output_results: Any,
        img: np.ndarray,
    ) -> tuple[Any, list[Any], list[Any]]:
        """Parse detector outputs into ``(high_boxes_tlbr, high_tracks, low_tracks)``."""
        del img
        if len(output_results) == 0:
            return [], [], []

        arr = np.asarray(output_results)
        bboxes = arr[:, :4]
        scores = arr[:, 4] if arr.shape[1] == 5 else arr[:, 4] * arr[:, 5]

        valid_mask = scores > self.track_low_thresh
        bboxes = bboxes[valid_mask]
        scores = scores[valid_mask]

        high_mask = scores >= self.track_high_thresh
        low_mask = ~high_mask

        dets_high = bboxes[high_mask]
        scores_high = scores[high_mask]
        dets_low = bboxes[low_mask]
        scores_low = scores[low_mask]

        track_cls = self.track_cls
        detections_high = [
            track_cls(track_cls.tlbr_to_tlwh(tlbr), s)
            for tlbr, s in zip(dets_high, scores_high)
        ]
        detections_low = [
            track_cls(track_cls.tlbr_to_tlwh(tlbr), s)
            for tlbr, s in zip(dets_low, scores_low)
        ]
        return dets_high, detections_high, detections_low

    def _stage1_cost_matrix(
        self,
        strack_pool: Sequence[Any],
        detections: Sequence[Any],
    ) -> np.ndarray:
        return matching.iou_distance(strack_pool, detections)

    def _unconfirmed_cost_matrix(
        self,
        unconfirmed: Sequence[Any],
        detections: Sequence[Any],
    ) -> np.ndarray:
        return matching.iou_distance(unconfirmed, detections)

    def update(self, output_results: Any, img: np.ndarray) -> list[Any]:
        """Run one tracking step on detector outputs and return active confirmed tracks."""
        self.frame_id += 1
        activated_stracks: list[Any] = []
        refind_stracks: list[Any] = []
        lost_stracks: list[Any] = []
        removed_stracks: list[Any] = []

        dets_high, detections, detections_second = self._parse_detections(
            output_results, img
        )

        # Step 1: Partition unconfirmed vs confirmed tracks and predict motion.
        unconfirmed, confirmed_tracks = split_confirmed_stracks(self.tracked_stracks)
        strack_pool = joint_stracks(confirmed_tracks, self.lost_stracks)

        track_cls = self.track_cls
        track_cls.multi_predict(strack_pool)

        warp = self.gmc.apply(img, dets_high)
        track_cls.multi_gmc(strack_pool, warp)
        track_cls.multi_gmc(unconfirmed, warp)

        # Step 2: First association with high-score detections.
        dists = self._stage1_cost_matrix(strack_pool, detections)
        matches, u_track, u_detection = matching.linear_assignment(
            dists, thresh=self._effective_match_thresh()
        )
        apply_track_matches(
            strack_pool,
            detections,
            matches,
            self.frame_id,
            activated_stracks,
            refind_stracks,
        )

        # Step 3: Second association with low-score detections for tracked targets.
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists_second = matching.iou_distance(r_tracked_stracks, detections_second)
        matches_second, u_track_second, _u_detection_second = (
            matching.linear_assignment(dists_second, thresh=0.5)
        )
        apply_track_matches(
            r_tracked_stracks,
            detections_second,
            matches_second,
            self.frame_id,
            activated_stracks,
            refind_stracks,
        )
        for it in u_track_second:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # Step 4: Match remaining high-score detections against unconfirmed tracks.
        remaining_dets = [detections[i] for i in u_detection]
        dists_unconfirmed = self._unconfirmed_cost_matrix(unconfirmed, remaining_dets)
        matches_u, u_unconfirmed, u_detection_u = matching.linear_assignment(
            dists_unconfirmed, thresh=0.7
        )
        for itracked, idet in matches_u:
            unconfirmed[itracked].update(remaining_dets[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # Step 5: Activate new tracklets for unmatched high-score detections.
        for inew in u_detection_u:
            track = remaining_dets[inew]
            if track.score < self.new_track_thresh:
                continue
            track.activate(
                self.kalman_filter,
                self.frame_id,
                id_generator=self._id_generator,
            )
            activated_stracks.append(track)

        # Step 6: Expire stale lost tracks and merge updated pools.
        self.tracked_stracks, self.lost_stracks = finalize_strack_state(
            tracked_stracks=self.tracked_stracks,
            lost_stracks=self.lost_stracks,
            removed_stracks=self.removed_stracks,
            activated_stracks=activated_stracks,
            refind_stracks=refind_stracks,
            new_lost_stracks=lost_stracks,
            new_removed_stracks=removed_stracks,
            frame_id=self.frame_id,
            max_time_lost=self.max_time_lost,
        )
        return list(self.tracked_stracks)


def split_confirmed_stracks(
    tracked_stracks: Sequence[Any],
) -> tuple[list[Any], list[Any]]:
    """Partition active track list into ``(unconfirmed, confirmed)`` lists."""
    unconfirmed: list[Any] = []
    confirmed: list[Any] = []
    for track in tracked_stracks:
        if not track.is_activated:
            unconfirmed.append(track)
        else:
            confirmed.append(track)
    return unconfirmed, confirmed


def apply_track_matches(
    tracks: Sequence[Any],
    detections: Sequence[Any],
    matches: Any,
    frame_id: int,
    activated_stracks: list[Any],
    refind_stracks: list[Any],
) -> None:
    """Update matched tracked tracks or re-activate matched lost tracks."""
    for itracked, idet in matches:
        track = tracks[itracked]
        det = detections[idet]
        if track.state == TrackState.Tracked:
            track.update(det, frame_id)
            activated_stracks.append(track)
        else:
            track.re_activate(det, frame_id, new_id=False)
            refind_stracks.append(track)


def finalize_strack_state(
    *,
    tracked_stracks: Sequence[Any],
    lost_stracks: Sequence[Any],
    removed_stracks: list[Any],
    activated_stracks: Sequence[Any],
    refind_stracks: Sequence[Any],
    new_lost_stracks: Sequence[Any],
    new_removed_stracks: Sequence[Any],
    frame_id: int,
    max_time_lost: int,
) -> tuple[list[Any], list[Any]]:
    """Expire stale lost tracks and merge updated track state pools."""
    expired: list[Any] = []
    for track in lost_stracks:
        if frame_id - track.end_frame > max_time_lost:
            track.mark_removed()
            expired.append(track)

    updated_tracked = [t for t in tracked_stracks if t.state == TrackState.Tracked]
    updated_tracked = joint_stracks(updated_tracked, activated_stracks)
    updated_tracked = joint_stracks(updated_tracked, refind_stracks)
    updated_lost = sub_stracks(lost_stracks, updated_tracked)
    updated_lost.extend(new_lost_stracks)
    removed_stracks.extend(new_removed_stracks)
    removed_stracks.extend(expired)
    updated_lost = sub_stracks(updated_lost, removed_stracks)
    # Bound removed track history to prevent unbounded RAM growth on long videos.
    max_removed_history = 2000
    if len(removed_stracks) > max_removed_history:
        del removed_stracks[: len(removed_stracks) - max_removed_history]
    updated_tracked, updated_lost = remove_duplicate_stracks(
        updated_tracked, updated_lost
    )
    return updated_tracked, updated_lost


def joint_stracks(tlista: Sequence[Any], tlistb: Sequence[Any]) -> list[Any]:
    """Return track union preserving first-seen order by ``track_id``."""
    seen: set[int] = set()
    res: list[Any] = []
    for track in tlista:
        seen.add(track.track_id)
        res.append(track)
    for track in tlistb:
        if track.track_id not in seen:
            seen.add(track.track_id)
            res.append(track)
    return res


def sub_stracks(tlista: Sequence[Any], tlistb: Sequence[Any]) -> list[Any]:
    """Return tracks in ``tlista`` whose ``track_id`` is absent from ``tlistb``."""
    excluded = {track.track_id for track in tlistb}
    return [track for track in tlista if track.track_id not in excluded]


def remove_duplicate_stracks(
    stracksa: Sequence[Any],
    stracksb: Sequence[Any],
) -> tuple[list[Any], list[Any]]:
    """Deduplicate overlapping track pairs (IoU > 0.85), keeping the longer-lived track."""
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa: set[int] = set()
    dupb: set[int] = set()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.add(int(q))
        else:
            dupa.add(int(p))
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
