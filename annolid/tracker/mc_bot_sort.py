"""Multi-class BoT-SORT tracker with class-history voting and optional ReID."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from annolid.tracker import matching
from annolid.tracker.bot_sort_common import (
    BaseBoTSORT,
    BaseBoTSORTTrack,
    joint_stracks,
    remove_duplicate_stracks,
    sub_stracks,
)

__all__ = [
    "BoTSORT",
    "STrack",
    "joint_stracks",
    "remove_duplicate_stracks",
    "sub_stracks",
]


class STrack(BaseBoTSORTTrack):
    """Multi-class BoT-SORT track state with score-weighted class history voting."""

    def __init__(
        self,
        tlwh: Any,
        score: float,
        cls: Any,
        feat: Any = None,
        feat_history: int = 50,
    ) -> None:
        self.cls: Any = -1
        self.cls_hist: list[list[Any]] = []  # [[cls_id, cumulative_score], ...]
        self.update_cls(cls, score)
        super().__init__(tlwh, score, feat=feat, feat_history=feat_history)

    def update_cls(self, cls: Any, score: float) -> None:
        """Accumulate class confidence and select the highest-weight class."""
        score_f = float(score)
        found = False
        for entry in self.cls_hist:
            if entry[0] == cls:
                entry[1] += score_f
                found = True
                break
        if not found:
            self.cls_hist.append([cls, score_f])

        best_cls, best_weight = self.cls_hist[0]
        for entry_cls, entry_weight in self.cls_hist[1:]:
            if entry_weight > best_weight:
                best_cls = entry_cls
                best_weight = entry_weight
        self.cls = best_cls

    def re_activate(
        self,
        new_track: STrack,
        frame_id: int,
        new_id: bool = False,
    ) -> None:
        super().re_activate(new_track, frame_id, new_id=new_id)
        self.update_cls(new_track.cls, new_track.score)

    def update(self, new_track: STrack, frame_id: int) -> None:
        super().update(new_track, frame_id)
        self.update_cls(new_track.cls, new_track.score)


def _load_optional_reid_encoder(args: Any) -> Any:
    """Resolve optional ReID encoder from ``args.encoder`` or external ``fast_reid``."""
    custom_encoder = getattr(args, "encoder", None)
    if custom_encoder is not None:
        return custom_encoder
    try:
        from fast_reid.fast_reid_interfece import FastReIDInterface
    except ImportError as exc:
        raise ImportError(
            "Multi-class BoT-SORT with_reid=True requires either an injected "
            "`encoder` object (with `.inference(img, dets)`) or the optional "
            "`fast_reid` package."
        ) from exc
    return FastReIDInterface(args.fast_reid_config, args.fast_reid_weights, args.device)


class BoTSORT(BaseBoTSORT):
    """Multi-class BoT-SORT tracker with optional ReID appearance gating."""

    track_cls = STrack

    def __init__(self, args: Any, frame_rate: float = 30.0) -> None:
        self.args = args
        super().__init__(
            track_high_thresh=args.track_high_thresh,
            track_low_thresh=args.track_low_thresh,
            new_track_thresh=args.new_track_thresh,
            track_buffer=args.track_buffer,
            match_thresh=args.match_thresh,
            proximity_thresh=args.proximity_thresh,
            appearance_thresh=args.appearance_thresh,
            cmc_method=args.cmc_method,
            frame_rate=frame_rate,
            gmc_verbose=[getattr(args, "name", None), getattr(args, "ablation", False)],
        )
        self.encoder: Any = None
        if getattr(args, "with_reid", False):
            self.encoder = _load_optional_reid_encoder(args)

    def _effective_match_thresh(self) -> float:
        return float(getattr(self.args, "match_thresh", self.match_thresh))

    def _use_reid(self) -> bool:
        return bool(getattr(self.args, "with_reid", False))

    def _is_mot20(self) -> bool:
        return bool(getattr(self.args, "mot20", False))

    def _parse_detections(
        self,
        output_results: Any,
        img: np.ndarray,
    ) -> tuple[Any, list[STrack], list[STrack]]:
        if len(output_results) == 0:
            return [], [], []

        arr = np.asarray(output_results)
        bboxes = arr[:, :4]
        scores = arr[:, 4]
        classes = arr[:, 5]
        features = arr[:, 6:] if arr.shape[1] > 6 else None

        low_thresh = float(
            getattr(self.args, "track_low_thresh", self.track_low_thresh)
        )
        high_thresh = float(
            getattr(self.args, "track_high_thresh", self.track_high_thresh)
        )

        valid_mask = scores > low_thresh
        bboxes = bboxes[valid_mask]
        scores = scores[valid_mask]
        classes = classes[valid_mask]
        if features is not None:
            features = features[valid_mask]

        high_mask = scores >= high_thresh
        low_mask = ~high_mask

        dets_high = bboxes[high_mask]
        scores_high = scores[high_mask]
        classes_high = classes[high_mask]
        features_high = features[high_mask] if features is not None else None

        dets_low = bboxes[low_mask]
        scores_low = scores[low_mask]
        classes_low = classes[low_mask]

        use_reid = self._use_reid()
        if use_reid and self.encoder is not None and len(dets_high) > 0:
            features_high = self.encoder.inference(img, dets_high)

        if len(dets_high) > 0:
            if (
                use_reid
                and features_high is not None
                and len(features_high) == len(dets_high)
            ):
                detections_high = [
                    STrack(STrack.tlbr_to_tlwh(tlbr), s, c, feat=f)
                    for tlbr, s, c, f in zip(
                        dets_high, scores_high, classes_high, features_high
                    )
                ]
            else:
                detections_high = [
                    STrack(STrack.tlbr_to_tlwh(tlbr), s, c)
                    for tlbr, s, c in zip(dets_high, scores_high, classes_high)
                ]
        else:
            detections_high = []

        detections_low = [
            STrack(STrack.tlbr_to_tlwh(tlbr), s, c)
            for tlbr, s, c in zip(dets_low, scores_low, classes_low)
        ]
        return dets_high, detections_high, detections_low

    def _stage1_cost_matrix(
        self,
        strack_pool: Sequence[STrack],
        detections: Sequence[STrack],
    ) -> np.ndarray:
        ious_dists = matching.iou_distance(strack_pool, detections)
        ious_dists_mask = ious_dists > self.proximity_thresh
        if not self._is_mot20():
            ious_dists = matching.fuse_score(ious_dists, detections)

        if self._use_reid() and len(strack_pool) > 0 and len(detections) > 0:
            has_feats = all(t.smooth_feat is not None for t in strack_pool) and all(
                d.curr_feat is not None for d in detections
            )
            if has_feats:
                emb_dists = matching.embedding_distance(strack_pool, detections) / 2.0
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                return np.minimum(ious_dists, emb_dists)
        return ious_dists

    def _unconfirmed_cost_matrix(
        self,
        unconfirmed: Sequence[STrack],
        detections: Sequence[STrack],
    ) -> np.ndarray:
        dists = matching.iou_distance(unconfirmed, detections)
        if not self._is_mot20():
            dists = matching.fuse_score(dists, detections)
        return dists
