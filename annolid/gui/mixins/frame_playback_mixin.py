from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtGui

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.frame_playback_controller import FramePlaybackController


def _frame_playback_controller_for(window: object) -> FramePlaybackController:
    return resolve_window_controller(
        window,
        mixin_cls=FramePlaybackMixin,
        prop_name="frame_playback_controller",
        cache_attr="_frame_playback_controller",
        factory=FramePlaybackController,
    )


class FramePlaybackMixin:
    """Frame playback, loading, and DeepLabCut frame parsing helpers."""

    _PLAYBACK_EMBEDDING_SYNC_STRIDE = 5
    _SEEK_STATUS_DELAY_MS = 250

    @property
    def frame_playback_controller(self) -> FramePlaybackController:
        return _frame_playback_controller_for(self)

    def togglePlay(self):
        return _frame_playback_controller_for(self).toggle_play()

    @staticmethod
    def _control_matches_int_value(control, target: int) -> bool:
        return FramePlaybackController.control_matches_int_value(control, target)

    def _sync_frame_jump_input(self, frame_number: int) -> None:
        _frame_playback_controller_for(self).sync_frame_jump_input(frame_number)

    def _sync_seekbar_value(self, frame_number: int) -> None:
        _frame_playback_controller_for(self).sync_seekbar_value(frame_number)

    def _resolve_frame_timestamp_ms(self, frame_number: int) -> Optional[float]:
        return _frame_playback_controller_for(self).resolve_frame_timestamp_ms(
            frame_number
        )

    def _is_sparse_keyframe_video(self) -> bool:
        return _frame_playback_controller_for(self).is_sparse_keyframe_video()

    def _show_seek_status_message(self, message: str, timeout_ms: int = 0) -> None:
        _frame_playback_controller_for(self).show_seek_status_message(
            message, timeout_ms=timeout_ms
        )

    def _clear_seek_status_indicator(self) -> None:
        _frame_playback_controller_for(self).clear_seek_status_indicator()

    def _schedule_seek_status_indicator(self, frame_number: int) -> None:
        _frame_playback_controller_for(self).schedule_seek_status_indicator(
            frame_number
        )

    def _on_seek_status_timeout(self) -> None:
        _frame_playback_controller_for(self).on_seek_status_timeout()

    def _on_frame_seek_progress(
        self, target_frame: int, current_frame: int, elapsed_ms: int
    ) -> None:
        """Display live decode progress during long seeks on sparse-keyframe videos."""
        _frame_playback_controller_for(self).on_frame_seek_progress(
            target_frame, current_frame, elapsed_ms
        )

    def _sync_frame_loader_token_scope(self) -> None:
        _frame_playback_controller_for(self).sync_frame_loader_token_scope()

    def _frame_loader_current_generation(self) -> Optional[int]:
        return _frame_playback_controller_for(self).frame_loader_current_generation()

    def _resolve_frame_signal_token(
        self,
        frame_idx: int,
        generation: Optional[int],
        request_seq: Optional[int],
        *,
        for_error: bool = False,
    ) -> Optional[tuple[int, int]]:
        return _frame_playback_controller_for(self).resolve_frame_signal_token(
            frame_idx,
            generation,
            request_seq,
            for_error=for_error,
        )

    def _is_stale_frame_token(self, token: Optional[tuple[int, int]]) -> bool:
        return _frame_playback_controller_for(self).is_stale_frame_token(token)

    def _on_frame_load_error(
        self,
        frame_idx: int,
        message: str,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Surface frame decode errors without blocking playback with a modal dialog."""
        _frame_playback_controller_for(self).on_frame_load_error(
            frame_idx,
            message,
            generation=generation,
            request_seq=request_seq,
        )

    def _is_slider_scrubbing_active(self) -> bool:
        return _frame_playback_controller_for(self).is_slider_scrubbing_active()

    def _is_active_drag_scrubbing(self) -> bool:
        """Return True once the user actually dragged past click-jitter threshold."""
        return _frame_playback_controller_for(self).is_active_drag_scrubbing()

    def _sync_frame_side_panels(self, frame_number: int) -> None:
        _frame_playback_controller_for(self).sync_frame_side_panels(frame_number)

    def _on_seekbar_slider_pressed(self) -> None:
        _frame_playback_controller_for(self).on_seekbar_slider_pressed()

    def _on_seekbar_slider_released(self) -> None:
        _frame_playback_controller_for(self).on_seekbar_slider_released()

    def _on_frame_loaded(
        self,
        frame_idx: int,
        qimage: QtGui.QImage,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Render frame updates with lag tolerance during playback and active dragging."""
        _frame_playback_controller_for(self).on_frame_loaded(
            frame_idx,
            qimage,
            generation=generation,
            request_seq=request_seq,
        )

    def _frame_image_path(self, frame_number: int) -> Path:
        return _frame_playback_controller_for(self).frame_image_path(frame_number)

    def _confirm_unsaved_before_frame_change(self, target_frame: int) -> bool:
        return _frame_playback_controller_for(self).confirm_unsaved_before_frame_change(
            target_frame
        )

    def set_frame_number(self, frame_number):
        return _frame_playback_controller_for(self).set_frame_number(frame_number)

    def load_tracking_results(
        self, cur_video_folder, video_filename, *, non_blocking=True
    ):
        controller = getattr(self, "tracking_data_controller", None)
        if controller is None:
            return
        cur_video_folder_path = Path(cur_video_folder)
        if non_blocking and hasattr(controller, "load_tracking_results_async"):
            controller.load_tracking_results_async(
                cur_video_folder_path, video_filename
            )
            return
        controller.load_tracking_results(cur_video_folder_path, video_filename)

    def is_behavior_active(self, frame_number, behavior):
        """Checks if a behavior is active at a given frame."""
        return self.behavior_controller.is_behavior_active(frame_number, behavior)

    def _load_deeplabcut_results(
        self,
        frame_number: int,
        is_multi_animal: Optional[bool] = None,
    ) -> None:
        """Load DeepLabCut / Lightning Pose tracking results for a frame into ``Shape`` objects."""
        _frame_playback_controller_for(self).load_deeplabcut_results(
            frame_number,
            is_multi_animal=is_multi_animal,
        )
