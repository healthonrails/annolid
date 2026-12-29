"""Single-class BoT-SORT tracker built on Annolid's unified BoT-SORT engine."""

from __future__ import annotations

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
    """Single-class BoT-SORT track state."""


class BoTSORT(BaseBoTSORT):
    """Single-class BoT-SORT multi-object tracker."""

    track_cls = STrack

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
        frame_rate: float = 30.0,
        lambda_: float = 0.985,
    ) -> None:
        super().__init__(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            proximity_thresh=proximity_thresh,
            appearance_thresh=appearance_thresh,
            cmc_method=cmc_method,
            frame_rate=frame_rate,
            lambda_=lambda_,
        )
