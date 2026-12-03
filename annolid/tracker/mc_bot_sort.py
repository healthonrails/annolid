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
    """Multi-class BoT-SORT track state with class history voting."""

    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score, cls, feat=None, feat_history=50):
        self.cls = -1
        self.cls_hist = []  # (cls id, freq)
        self.update_cls(cls, score)
        super().__init__(tlwh, score, feat=feat, feat_history=feat_history)

    def update_cls(self, cls, score):
        if len(self.cls_hist) > 0:
            max_freq = 0
            found = False
            for c in self.cls_hist:
                if cls == c[0]:
                    c[1] += score
                    found = True

                if c[1] > max_freq:
                    max_freq = c[1]
                    self.cls = c[0]
            if not found:
                self.cls_hist.append([cls, score])
                self.cls = cls
        else:
            self.cls_hist.append([cls, score])
            self.cls = cls

    def re_activate(self, new_track, frame_id, new_id=False):
        super().re_activate(new_track, frame_id, new_id=new_id)
        self.update_cls(new_track.cls, new_track.score)

    def update(self, new_track, frame_id):
        super().update(new_track, frame_id)
        self.update_cls(new_track.cls, new_track.score)


class BoTSORT(object):
    def __init__(self, args, frame_rate=30):
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        BaseTrack.clear_count()

        self.frame_id = 0
        self.args = args

        self.track_high_thresh = args.track_high_thresh
        self.track_low_thresh = args.track_low_thresh
        self.new_track_thresh = args.new_track_thresh

        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

        # ReID module
        self.proximity_thresh = args.proximity_thresh
        self.appearance_thresh = args.appearance_thresh

        if args.with_reid:
            from fast_reid.fast_reid_interfece import FastReIDInterface

            self.encoder = FastReIDInterface(
                args.fast_reid_config, args.fast_reid_weights, args.device
            )

        self.gmc = GMC(method=args.cmc_method, verbose=[args.name, args.ablation])

    def update(self, output_results, img):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            bboxes = output_results[:, :4]
            scores = output_results[:, 4]
            classes = output_results[:, 5]
            features = output_results[:, 6:]

            # Remove bad detections
            lowest_inds = scores > self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]
            classes = classes[lowest_inds]
            features = features[lowest_inds]

            # Find high threshold detections
            remain_inds = scores >= self.args.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]
            classes_keep = classes[remain_inds]
            features_keep = features[remain_inds]
        else:
            bboxes = []
            scores = []
            classes = []
            dets = []
            scores_keep = []
            classes_keep = []

        # Extract embeddings
        if self.args.with_reid:
            features_keep = self.encoder.inference(img, dets)

        if len(dets) > 0:
            if self.args.with_reid:
                detections = [
                    STrack(STrack.tlbr_to_tlwh(tlbr), s, c, f)
                    for (tlbr, s, c, f) in zip(
                        dets, scores_keep, classes_keep, features_keep
                    )
                ]
            else:
                detections = [
                    STrack(STrack.tlbr_to_tlwh(tlbr), s, c)
                    for (tlbr, s, c) in zip(dets, scores_keep, classes_keep)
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
        ious_dists = matching.iou_distance(strack_pool, detections)
        ious_dists_mask = ious_dists > self.proximity_thresh

        if not self.args.mot20:
            ious_dists = matching.fuse_score(ious_dists, detections)

        if self.args.with_reid:
            emb_dists = matching.embedding_distance(strack_pool, detections) / 2.0
            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        matches, u_track, u_detection = matching.linear_assignment(
            dists, thresh=self.args.match_thresh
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
            inds_high = scores < self.args.track_high_thresh
            inds_low = scores > self.args.track_low_thresh
            inds_second = np.logical_and(inds_low, inds_high)
            dets_second = bboxes[inds_second]
            scores_second = scores[inds_second]
            classes_second = classes[inds_second]
        else:
            dets_second = []
            scores_second = []
            classes_second = []

        if len(dets_second) > 0:
            detections_second = [
                STrack(STrack.tlbr_to_tlwh(tlbr), s, c)
                for (tlbr, s, c) in zip(dets_second, scores_second, classes_second)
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
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)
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
