# Modified from BoT-SORT
# https://github.com/NirAharon/BoT-SORT
from collections import deque as deque

import numpy as np

from annolid.tracker import matching
from annolid.tracker.basetrack import BaseTrack, TrackState
from annolid.tracker.bot_sort_common import (
    BaseBoTSORTTrack,
    apply_track_matches,
    finalize_strack_state,
    joint_stracks,
    remove_duplicate_stracks,
    split_confirmed_stracks,
    sub_stracks,
)
from annolid.tracker.gmc import GMC
from annolid.tracker.kalman_filter import KalmanFilter

__all__ = [
    "BoTSORT",
    "STrack",
    "joint_stracks",
    "remove_duplicate_stracks",
    "sub_stracks",
]


class STrack(BaseBoTSORTTrack):
    """Single-class BoT-SORT track state."""

    shared_kalman = KalmanFilter()


class BoTSORT(object):
    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.3,
        proximity_thresh: float = 0.5,
        appearance_thresh: float = 0.25,
        cmc_method: str = "sparseOptFlow",
        frame_rate=30,
        lambda_=0.985,
    ):
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        BaseTrack.clear_count()

        self.frame_id = 0
        self.lambda_ = lambda_
        self.match_thresh = match_thresh

        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh

        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

        # ReID module
        self.proximity_thresh = proximity_thresh
        self.appearance_thresh = appearance_thresh

        self.gmc = GMC(method=cmc_method, verbose=[None, False])

    def update(self, output_results, img):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]
                classes = output_results[:, -1]
            else:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]  # x1y1x2y2
                classes = output_results[:, -1]

            # Remove bad detections
            lowest_inds = scores > self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]
            classes = classes[lowest_inds]

            # Find high threshold detections
            remain_inds = scores >= self.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]
        else:
            bboxes = []
            scores = []
            dets = []
            scores_keep = []

        if len(dets) > 0:
            detections = [
                STrack(STrack.tlbr_to_tlwh(tlbr), s)
                for (tlbr, s) in zip(dets, scores_keep)
            ]
        else:
            detections = []

        # Partition unconfirmed vs confirmed tracks
        unconfirmed, tracked_stracks = split_confirmed_stracks(self.tracked_stracks)

        # Step 2: First association, with high score detection boxes
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        # Predict the current location with KF
        STrack.multi_predict(strack_pool)

        # Fix camera motion
        warp = self.gmc.apply(img, dets)
        STrack.multi_gmc(strack_pool, warp)
        STrack.multi_gmc(unconfirmed, warp)

        # Associate with high score detection boxes
        dists = matching.iou_distance(strack_pool, detections)
        matches, u_track, u_detection = matching.linear_assignment(
            dists, thresh=self.match_thresh
        )
        apply_track_matches(
            strack_pool,
            detections,
            matches,
            self.frame_id,
            activated_starcks,
            refind_stracks,
        )

        # Step 3: Second association, with low score detection boxes
        if len(scores):
            inds_high = scores < self.track_high_thresh
            inds_low = scores > self.track_low_thresh
            inds_second = np.logical_and(inds_low, inds_high)
            dets_second = bboxes[inds_second]
            scores_second = scores[inds_second]
        else:
            dets_second = []
            scores_second = []

        if len(dets_second) > 0:
            detections_second = [
                STrack(STrack.tlbr_to_tlwh(tlbr), s)
                for (tlbr, s) in zip(dets_second, scores_second)
            ]
        else:
            detections_second = []

        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, _u_detection_second = matching.linear_assignment(
            dists, thresh=0.5
        )
        apply_track_matches(
            r_tracked_stracks,
            detections_second,
            matches,
            self.frame_id,
            activated_starcks,
            refind_stracks,
        )

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # Deal with unconfirmed tracks, usually tracks with only one beginning frame
        detections = [detections[i] for i in u_detection]
        dists = matching.iou_distance(unconfirmed, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(
            dists, thresh=0.7
        )
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # Step 4: Init new stracks
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue

            track.activate(self.kalman_filter, self.frame_id)
            activated_starcks.append(track)

        # Step 5: Update state & merge
        self.tracked_stracks, self.lost_stracks = finalize_strack_state(
            tracked_stracks=self.tracked_stracks,
            lost_stracks=self.lost_stracks,
            removed_stracks=self.removed_stracks,
            activated_stracks=activated_starcks,
            refind_stracks=refind_stracks,
            new_lost_stracks=lost_stracks,
            new_removed_stracks=removed_stracks,
            frame_id=self.frame_id,
            max_time_lost=self.max_time_lost,
        )

        return [track for track in self.tracked_stracks]
