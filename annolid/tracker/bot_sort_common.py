"""Shared track model, association helpers, and set utilities for BoT-SORT trackers."""

from __future__ import annotations

from collections import deque

import numpy as np

from annolid.tracker import matching
from annolid.tracker.basetrack import BaseTrack, TrackState
from annolid.tracker.kalman_filter import KalmanFilter

__all__ = [
    "BaseBoTSORTTrack",
    "apply_track_matches",
    "finalize_strack_state",
    "joint_stracks",
    "remove_duplicate_stracks",
    "split_confirmed_stracks",
    "sub_stracks",
]


class BaseBoTSORTTrack(BaseTrack):
    """Shared Kalman state, ReID EMA feature buffer, and bbox math for BoT-SORT tracks."""

    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, feat=None, feat_history: int = 50) -> None:
        # Wait for activation
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None
        self.features = deque([], maxlen=feat_history)
        self.alpha = 0.9
        if feat is not None:
            self.update_features(feat)

    def update_features(self, feat) -> None:
        feat = np.asarray(feat, dtype=np.float64).copy()
        norm = np.linalg.norm(feat)
        if norm <= 0.0 or not np.isfinite(norm):
            return
        feat /= norm
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat.copy()
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.features.append(feat)
        smooth_norm = np.linalg.norm(self.smooth_feat)
        if smooth_norm > 0.0 and np.isfinite(smooth_norm):
            self.smooth_feat /= smooth_norm

    def predict(self) -> None:
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[6] = 0
            mean_state[7] = 0

        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    @classmethod
    def multi_predict(cls, stracks) -> None:
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][6] = 0
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = cls.shared_kalman.multi_predict(
                multi_mean, multi_covariance
            )
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    @staticmethod
    def multi_gmc(stracks, H=None) -> None:
        if H is None:
            H = np.eye(2, 3)
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            R = H[:2, :2]
            R8x8 = np.kron(np.eye(4, dtype=float), R)
            t = H[:2, 2]

            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                mean = R8x8.dot(mean)
                mean[:2] += t
                cov = R8x8.dot(cov).dot(R8x8.transpose())

                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id: int) -> None:
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()

        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xywh(self._tlwh)
        )

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id: int, new_id: bool = False) -> None:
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
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id: int) -> None:
        """Update a matched track."""
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh

        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xywh(new_tlwh)
        )

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

    @property
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
        width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def xywh(self):
        """Convert bounding box to format `(center x, center y, width, height)`."""
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2.0
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        """Convert bounding box to format `(center x, center y, width,
        height)`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    def to_xywh(self):
        return self.tlwh_to_xywh(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self) -> str:
        return "OT_{}_({}-{})".format(self.track_id, self.start_frame, self.end_frame)


def split_confirmed_stracks(tracked_stracks):
    """Partition active track list into `(unconfirmed, confirmed)` lists."""
    unconfirmed = []
    confirmed = []
    for track in tracked_stracks:
        if not track.is_activated:
            unconfirmed.append(track)
        else:
            confirmed.append(track)
    return unconfirmed, confirmed


def apply_track_matches(
    tracks,
    detections,
    matches,
    frame_id: int,
    activated_stracks,
    refind_stracks,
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
    tracked_stracks,
    lost_stracks,
    removed_stracks,
    activated_stracks,
    refind_stracks,
    new_lost_stracks,
    new_removed_stracks,
    frame_id: int,
    max_time_lost: int,
):
    """Expire stale lost tracks and merge updated track state pools."""
    for track in lost_stracks:
        if frame_id - track.end_frame > max_time_lost:
            track.mark_removed()
            new_removed_stracks.append(track)

    updated_tracked = [t for t in tracked_stracks if t.state == TrackState.Tracked]
    updated_tracked = joint_stracks(updated_tracked, activated_stracks)
    updated_tracked = joint_stracks(updated_tracked, refind_stracks)
    updated_lost = sub_stracks(lost_stracks, updated_tracked)
    updated_lost.extend(new_lost_stracks)
    updated_lost = sub_stracks(updated_lost, removed_stracks)
    removed_stracks.extend(new_removed_stracks)
    updated_tracked, updated_lost = remove_duplicate_stracks(
        updated_tracked, updated_lost
    )
    return updated_tracked, updated_lost


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
