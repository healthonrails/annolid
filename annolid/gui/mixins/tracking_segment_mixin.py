"""Thin window mixin delegating tracking segment workflows to TrackingSegmentController."""

from __future__ import annotations

from annolid.gui.controllers.tracking_segment_controller import (
    TrackingSegmentController,
)


class TrackingSegmentMixin:
    """Tracking segment persistence and tracking UI helpers."""

    @property
    def tracking_segment_controller(self) -> TrackingSegmentController:
        controller = getattr(self, "_tracking_segment_controller", None)
        if controller is None:
            controller = TrackingSegmentController(self)
            self._tracking_segment_controller = controller
        return controller

    def _save_segments_for_active_video(self):
        self.tracking_segment_controller.save_segments_for_active_video()

    def _load_segments_for_active_video(self):
        self.tracking_segment_controller.load_segments_for_active_video()

    def _get_tracking_device(self):
        return self.tracking_segment_controller.get_tracking_device()

    def set_tracking_ui_state(self, is_tracking: bool) -> None:
        self.tracking_segment_controller.set_tracking_ui_state(is_tracking)
