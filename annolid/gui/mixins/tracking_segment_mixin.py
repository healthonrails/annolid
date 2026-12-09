"""Thin window mixin delegating tracking segment workflows to TrackingSegmentController."""

from __future__ import annotations

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.tracking_segment_controller import (
    TrackingSegmentController,
)


def _controller_for(host: object) -> TrackingSegmentController:
    return resolve_window_controller(
        host,
        mixin_cls=TrackingSegmentMixin,
        prop_name="tracking_segment_controller",
        cache_attr="_tracking_segment_controller",
        factory=TrackingSegmentController,
    )


class TrackingSegmentMixin:
    """Tracking segment persistence and tracking UI helpers."""

    @property
    def tracking_segment_controller(self) -> TrackingSegmentController:
        return _controller_for(self)

    def _save_segments_for_active_video(self):
        _controller_for(self).save_segments_for_active_video()

    def _load_segments_for_active_video(self):
        _controller_for(self).load_segments_for_active_video()

    def _get_tracking_device(self):
        return _controller_for(self).get_tracking_device()

    def set_tracking_ui_state(self, is_tracking: bool) -> None:
        _controller_for(self).set_tracking_ui_state(is_tracking)
