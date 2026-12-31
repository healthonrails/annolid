"""Controller for frame playback state, seekbar scrubbing, frame-signal deduplication, and DLC loading."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

from qtpy import QtCore, QtGui

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.shape import Shape
from annolid.utils.logger import logger

__all__ = ["FramePlaybackController"]


class FramePlaybackController(WindowControllerBase):
    """Coordinate video frame stepping, scrub state, stale frame suppression, and side-panel sync."""

    DEFAULT_PLAYBACK_EMBEDDING_SYNC_STRIDE = 5
    DEFAULT_SEEK_STATUS_DELAY_MS = 250

    def toggle_play(self) -> None:
        win = self._window
        if getattr(win, "isPlaying", False):
            stop_playing = getattr(win, "stopPlaying", None)
            if callable(stop_playing):
                stop_playing()
            update_step_size = getattr(win, "update_step_size", None)
            if callable(update_step_size):
                update_step_size(1)
            set_play_btn = getattr(win, "_set_play_button_state", None)
            if callable(set_play_btn):
                set_play_btn(False)
        else:
            start_playing = getattr(win, "startPlaying", None)
            if callable(start_playing):
                start_playing()
            set_play_btn = getattr(win, "_set_play_button_state", None)
            if callable(set_play_btn):
                set_play_btn(bool(getattr(win, "isPlaying", False)))

    @staticmethod
    def control_matches_int_value(control: Any, target: int) -> bool:
        value_attr = getattr(control, "value", None)
        if not callable(value_attr):
            return False
        try:
            return int(value_attr()) == int(target)
        except Exception:
            return False

    def sync_frame_jump_input(self, frame_number: int) -> None:
        win = self._window
        frame_jump = getattr(win, "frameJumpInput", None)
        if frame_jump is None:
            return
        target = int(frame_number)
        if self.control_matches_int_value(frame_jump, target):
            return
        try:
            with QtCore.QSignalBlocker(frame_jump):
                frame_jump.setValue(target)
        except Exception:
            try:
                previous = frame_jump.blockSignals(True)
                frame_jump.setValue(target)
                frame_jump.blockSignals(previous)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed syncing frameJumpInput value to %s: %s", target, exc
                )

    def sync_seekbar_value(self, frame_number: int) -> None:
        win = self._window
        seekbar = getattr(win, "seekbar", None)
        if seekbar is None:
            return
        target = int(frame_number)
        if self.control_matches_int_value(seekbar, target):
            return
        try:
            with QtCore.QSignalBlocker(seekbar):
                seekbar.setValue(target)
        except Exception:
            try:
                previous = seekbar.blockSignals(True)
                seekbar.setValue(target)
                seekbar.blockSignals(previous)
            except Exception:
                try:
                    seekbar.setValue(target)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Failed syncing seekbar value to %s: %s", target, exc)

    def resolve_frame_timestamp_ms(self, frame_number: int) -> Optional[float]:
        win = self._window
        frame_loader = getattr(win, "frame_loader", None)
        get_cached_ts = getattr(frame_loader, "get_cached_timestamp", None)
        if callable(get_cached_ts):
            try:
                cached = get_cached_ts(int(frame_number))
                if cached is not None:
                    return cached
            except Exception as exc:
                logger.debug(
                    "Failed reading cached frame timestamp for frame %s: %s",
                    frame_number,
                    exc,
                )
        fps = getattr(win, "fps", None)
        try:
            fps_val = float(fps) if fps is not None else 0.0
        except (TypeError, ValueError):
            fps_val = 0.0
        if fps_val > 0.0:
            return (float(frame_number) / fps_val) * 1000.0
        video_loader = getattr(win, "video_loader", None)
        if video_loader is not None and hasattr(video_loader, "get_time_stamp"):
            try:
                return video_loader.get_time_stamp()
            except Exception:
                return None
        return None

    def is_sparse_keyframe_video(self) -> bool:
        video_loader = getattr(self._window, "video_loader", None)
        stats_fn = getattr(video_loader, "keyframe_seek_stats", None)
        if not callable(stats_fn):
            return False
        try:
            stats = stats_fn()
            return bool(isinstance(stats, dict) and stats.get("is_sparse"))
        except Exception:
            return False

    def show_seek_status_message(self, message: str, timeout_ms: int = 0) -> None:
        win = self._window
        status_bar_fn = getattr(win, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            status_bar = status_bar_fn()
            if status_bar is not None:
                status_bar.showMessage(message, int(timeout_ms))
                setattr(win, "_seek_status_message_active", True)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed showing seek status message: %s", exc)

    def clear_seek_status_indicator(self) -> None:
        win = self._window
        timer = getattr(win, "_seek_status_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping seek status timer: %s", exc)
        setattr(win, "_seek_status_target_frame", None)
        if bool(getattr(win, "_seek_status_message_active", False)):
            setattr(win, "_seek_status_message_active", False)
            status_bar_fn = getattr(win, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    status_bar = status_bar_fn()
                    if status_bar is not None:
                        status_bar.clearMessage()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed clearing seek status message: %s", exc)

    def schedule_seek_status_indicator(self, frame_number: int) -> None:
        win = self._window
        target = int(frame_number)
        frame_loader = getattr(win, "frame_loader", None)
        get_cached = getattr(frame_loader, "get_cached_frame", None)
        if callable(get_cached):
            try:
                if get_cached(target) is not None:
                    self._win_method(
                        "_clear_seek_status_indicator",
                        self.clear_seek_status_indicator,
                    )()
                    return
            except Exception as exc:
                logger.debug(
                    "Failed checking cached frame %s for seek status indicator: %s",
                    target,
                    exc,
                )
        setattr(win, "_seek_status_target_frame", target)
        if QtCore.QCoreApplication.instance() is None:
            return
        timer = getattr(win, "_seek_status_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self._parent_qobject())
            timer.setSingleShot(True)
            timeout_cb = self._win_method(
                "_on_seek_status_timeout", self.on_seek_status_timeout
            )
            timer.timeout.connect(timeout_cb)
            setattr(win, "_seek_status_timer", timer)
        delay_ms = int(
            getattr(win, "_SEEK_STATUS_DELAY_MS", self.DEFAULT_SEEK_STATUS_DELAY_MS)
        )
        timer.start(max(50, delay_ms))

    def on_seek_status_timeout(self) -> None:
        if not self._is_window_alive():
            return
        win = self._window
        target = getattr(win, "_seek_status_target_frame", None)
        current = getattr(win, "frame_number", None)
        if target is None or current is None:
            return
        try:
            target_idx = int(target)
            current_idx = int(current)
        except Exception:
            return
        if target_idx != current_idx:
            return
        if getattr(win, "_last_rendered_frame_number", None) == target_idx and not bool(
            getattr(win, "_last_rendered_was_scrub_preview", False)
        ):
            return
        is_sparse = self._win_method(
            "_is_sparse_keyframe_video", self.is_sparse_keyframe_video
        )()
        if is_sparse:
            msg = (
                f"Seeking frame {target_idx}... "
                "(video has sparse keyframes; re-encoding with regular keyframes speeds up seeking)"
            )
        else:
            msg = f"Seeking frame {target_idx}..."
        self._win_method("_show_seek_status_message", self.show_seek_status_message)(
            msg, timeout_ms=0
        )

    def on_frame_seek_progress(
        self, target_frame: int, current_frame: int, elapsed_ms: int
    ) -> None:
        """Display live decode progress during long seeks on sparse-keyframe videos."""
        if not self._is_window_alive():
            return
        win = self._window
        current = getattr(win, "frame_number", None)
        if current is None:
            return
        try:
            target_idx = int(target_frame)
            cur_idx = int(current_frame)
            if target_idx != int(current):
                return
        except Exception:
            return
        is_sparse = self._win_method(
            "_is_sparse_keyframe_video", self.is_sparse_keyframe_video
        )()
        if is_sparse and int(elapsed_ms) >= 1500:
            msg = (
                f"Seeking frame {target_idx} ({cur_idx}/{target_idx}) — "
                "sparse keyframes detected (re-encode with regular keyframes for instant seek)"
            )
        else:
            msg = f"Seeking frame {target_idx} ({cur_idx}/{target_idx})..."
        self._win_method("_show_seek_status_message", self.show_seek_status_message)(
            msg, timeout_ms=0
        )

    def sync_frame_loader_token_scope(self) -> None:
        win = self._window
        frame_loader = getattr(win, "frame_loader", None)
        loader_id = id(frame_loader) if frame_loader is not None else None
        if getattr(win, "_last_rendered_loader_id", None) != loader_id:
            win._last_rendered_loader_id = loader_id
            win._last_rendered_token = None
            win._last_rendered_seq = 0

    def frame_loader_current_generation(self) -> Optional[int]:
        frame_loader = getattr(self._window, "frame_loader", None)
        if frame_loader is None:
            return None
        gen = getattr(frame_loader, "current_generation", None)
        if isinstance(gen, int):
            return gen
        return None

    def resolve_frame_signal_token(
        self,
        frame_idx: int,
        generation: Optional[int],
        request_seq: Optional[int],
        *,
        for_error: bool = False,
    ) -> Optional[tuple[int, int]]:
        if generation is not None and request_seq is not None:
            return (int(generation), int(request_seq))
        frame_loader = getattr(self._window, "frame_loader", None)
        if frame_loader is None:
            return None
        if not for_error:
            sync_fn = getattr(frame_loader, "current_sync_emit_token", None)
            if callable(sync_fn):
                sync_token = sync_fn()
                if sync_token is not None:
                    return (int(sync_token[0]), int(sync_token[1]))
        async_fn = getattr(frame_loader, "latest_async_emit_token", None)
        if callable(async_fn):
            try:
                frame_idx_int = int(frame_idx)
            except (TypeError, ValueError):
                return None
            async_token = async_fn(frame_idx_int, for_error=for_error)
            if async_token is not None:
                return (int(async_token[0]), int(async_token[1]))
        return None

    def is_stale_frame_token(self, token: Optional[tuple[int, int]]) -> bool:
        if token is None:
            return False
        current_gen = self._win_method(
            "_frame_loader_current_generation",
            self.frame_loader_current_generation,
        )()
        if current_gen is not None and token[0] < current_gen:
            return True
        last_token = getattr(self._window, "_last_rendered_token", None)
        if last_token is not None and token < last_token:
            return True
        return False

    def on_frame_load_error(
        self,
        frame_idx: int,
        message: str,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Surface frame decode errors without blocking playback with a modal dialog."""
        if not self._is_window_alive():
            return
        win = self._window
        self._win_method(
            "_sync_frame_loader_token_scope", self.sync_frame_loader_token_scope
        )()
        token = self._win_method(
            "_resolve_frame_signal_token", self.resolve_frame_signal_token
        )(frame_idx, generation, request_seq, for_error=True)
        if self._win_method("_is_stale_frame_token", self.is_stale_frame_token)(token):
            logger.debug(
                "Dropping stale frame_error for frame %s (token=%s, last_rendered=%s).",
                frame_idx,
                token,
                getattr(win, "_last_rendered_token", None),
            )
            return
        current = getattr(win, "frame_number", None)
        if current is not None:
            try:
                if int(frame_idx) != int(current):
                    return
            except (TypeError, ValueError) as exc:
                logger.debug(
                    "Failed comparing decode warning frame index %r to %r: %s",
                    frame_idx,
                    current,
                    exc,
                )
        self._win_method(
            "_clear_seek_status_indicator", self.clear_seek_status_indicator
        )()
        status_bar_fn = getattr(win, "statusBar", None)
        if callable(status_bar_fn):
            try:
                status_bar = status_bar_fn()
                if status_bar is not None:
                    status_bar.showMessage(
                        f"Frame {int(frame_idx)} decode warning: {message}",
                        4000,
                    )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed showing frame decode warning in statusBar: %s", exc
                )

    def is_slider_scrubbing_active(self) -> bool:
        win = self._window
        if bool(getattr(win, "_is_slider_scrubbing", False)):
            return True
        seekbar = getattr(win, "seekbar", None)
        is_dragging_fn = getattr(seekbar, "isDragging", None)
        if callable(is_dragging_fn):
            try:
                return bool(is_dragging_fn())
            except Exception:
                return False
        return False

    def is_active_drag_scrubbing(self) -> bool:
        """Return True once the user actually dragged past click-jitter threshold."""
        if not self._win_method(
            "_is_slider_scrubbing_active", self.is_slider_scrubbing_active
        )():
            return False
        seekbar = getattr(self._window, "seekbar", None)
        has_dragged_fn = getattr(seekbar, "hasDragged", None)
        if callable(has_dragged_fn):
            try:
                return bool(has_dragged_fn())
            except Exception:
                return True
        return True

    def sync_frame_side_panels(self, frame_number: int) -> None:
        win = self._window
        if hasattr(win, "_refresh_ethogram_active_badges"):
            try:
                win._refresh_ethogram_active_badges(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed refreshing ethogram active badges for frame %s: %s",
                    frame_number,
                    exc,
                )
        if hasattr(win, "_sync_boris_media_and_streams"):
            try:
                win._sync_boris_media_and_streams(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed syncing BORIS media/streams for frame %s: %s",
                    frame_number,
                    exc,
                )
        update_audio = getattr(win, "_update_audio_playhead", None)
        if callable(update_audio):
            update_audio(frame_number)
        if getattr(win, "isPlaying", False) and not getattr(
            win, "_suppress_audio_seek", False
        ):
            if hasattr(win, "_play_synchronized_video_audio"):
                win._play_synchronized_video_audio(frame_number)
            else:
                active_audio_fn = getattr(win, "_active_audio_loader", None)
                audio_loader = active_audio_fn() if callable(active_audio_fn) else None
                if audio_loader:
                    audio_loader.play(start_frame=frame_number)
            if hasattr(win, "_anchor_playback_clock"):
                win._anchor_playback_clock(frame_number)
        caption_widget = getattr(win, "caption_widget", None)
        if caption_widget is not None:
            caption_widget.set_image_path(getattr(win, "filename", ""))
        should_refresh_embedding = True
        if bool(getattr(win, "isPlaying", False)):
            stride = int(
                getattr(
                    win,
                    "_PLAYBACK_EMBEDDING_SYNC_STRIDE",
                    self.DEFAULT_PLAYBACK_EMBEDDING_SYNC_STRIDE,
                )
                or self.DEFAULT_PLAYBACK_EMBEDDING_SYNC_STRIDE
            )
            stride = max(1, stride)
            should_refresh_embedding = (int(frame_number) % stride) == 0
        if should_refresh_embedding:
            update_embed = getattr(win, "_update_embedding_query_frame", None)
            if callable(update_embed):
                update_embed()
        queue_widget = getattr(win, "frame_selection_queue_widget", None)
        if queue_widget is not None and not bool(getattr(win, "isPlaying", False)):
            try:
                queue_widget.set_current_frame(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed updating review queue widget to frame %s: %s",
                    frame_number,
                    exc,
                )
        image_editing_dock = getattr(win, "image_editing_dock", None)
        if image_editing_dock is not None and not bool(
            getattr(win, "isPlaying", False)
        ):
            on_frame_changed = getattr(
                image_editing_dock, "on_active_frame_changed", None
            )
            if callable(on_frame_changed):
                try:
                    on_frame_changed(int(frame_number))
                except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                    logger.debug(
                        "Failed syncing image editing dock to frame %s: %s",
                        frame_number,
                        exc,
                    )

    def on_seekbar_slider_pressed(self) -> None:
        win = self._window
        win._is_slider_scrubbing = True
        was_playing = bool(getattr(win, "isPlaying", False))
        win._resume_playback_after_scrub = was_playing
        if was_playing:
            stop_playing = getattr(win, "stopPlaying", None)
            if callable(stop_playing):
                stop_playing()
            else:
                win.isPlaying = False
        frame_loader = getattr(win, "frame_loader", None)
        set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
        if callable(set_scrubbing):
            set_scrubbing(True)

    def on_seekbar_slider_released(self) -> None:
        win = self._window
        win._is_slider_scrubbing = False
        setattr(win, "_scrub_enrichment_token", "")
        frame_loader = getattr(win, "frame_loader", None)
        set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
        if callable(set_scrubbing):
            set_scrubbing(False)

        target_frame = getattr(win, "frame_number", None)
        if target_frame is not None and getattr(win, "video_loader", None) is not None:
            target_idx = int(target_frame)
            win.filename = str(
                self._win_method("_frame_image_path", self.frame_image_path)(target_idx)
            )
            win.current_frame_time_stamp = self._win_method(
                "_resolve_frame_timestamp_ms", self.resolve_frame_timestamp_ms
            )(target_idx)
            self._win_method("_sync_frame_jump_input", self.sync_frame_jump_input)(
                target_idx
            )
            self._win_method("_sync_seekbar_value", self.sync_seekbar_value)(target_idx)
            if getattr(win, "timeline_panel", None) is not None:
                win.timeline_panel.set_current_frame(target_idx)
            self._win_method("_sync_frame_side_panels", self.sync_frame_side_panels)(
                target_idx
            )
            same_frame_preview_only = (
                getattr(win, "_last_rendered_frame_number", None) == target_idx
                and bool(getattr(win, "_last_rendered_was_scrub_preview", False))
                and not bool((getattr(win, "_config", None) or {}).get("keep_prev"))
                and getattr(win, "image", None) is not None
                and callable(getattr(win, "_run_frame_enrichment", None))
            )
            if same_frame_preview_only:
                win._run_frame_enrichment(
                    frame_number=target_idx,
                    filename=Path(win.filename),
                    qimage=win.image,
                )
                win._last_rendered_was_scrub_preview = False
            else:
                needs_final_render = getattr(
                    win, "_last_rendered_frame_number", None
                ) != target_idx or bool(
                    getattr(win, "_last_rendered_was_scrub_preview", False)
                )
                if needs_final_render and frame_loader is not None:
                    cancel_autosave = getattr(win, "_cancel_auto_save", None)
                    if callable(cancel_autosave):
                        cancel_autosave()
                    win._pending_frame_seek = target_idx
                    frame_loader.request(target_idx)

        if bool(getattr(win, "_resume_playback_after_scrub", False)):
            win._resume_playback_after_scrub = False
            start_playing = getattr(win, "startPlaying", None)
            if callable(start_playing):
                start_playing()

    def on_frame_loaded(
        self,
        frame_idx: int,
        qimage: QtGui.QImage,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Render frame updates with lag tolerance during playback and active dragging."""
        if not self._is_window_alive():
            return
        win = self._window
        self._win_method(
            "_sync_frame_loader_token_scope", self.sync_frame_loader_token_scope
        )()
        token = self._win_method(
            "_resolve_frame_signal_token", self.resolve_frame_signal_token
        )(frame_idx, generation, request_seq, for_error=False)
        if self._win_method("_is_stale_frame_token", self.is_stale_frame_token)(token):
            logger.debug(
                "Dropping stale frame %s (token=%s, last_rendered=%s).",
                frame_idx,
                token,
                getattr(win, "_last_rendered_token", None),
            )
            return
        is_active_drag = self._win_method(
            "_is_active_drag_scrubbing", self.is_active_drag_scrubbing
        )()
        try:
            frame_idx_int: int | None = int(frame_idx)
        except (TypeError, ValueError):
            frame_idx_int = None
        current = getattr(win, "frame_number", None)
        loaded_matches_current = True
        if current is not None:
            try:
                current_idx: Any = int(current)
            except (TypeError, ValueError):
                current_idx = current
            loaded_idx: Any = frame_idx_int if frame_idx_int is not None else frame_idx
            loaded_matches_current = loaded_idx == current_idx
            if not loaded_matches_current:
                is_playing = bool(getattr(win, "isPlaying", False))
                if not is_playing and not is_active_drag:
                    logger.debug(
                        "Dropping stale frame %s while paused (current=%s)",
                        loaded_idx,
                        current_idx,
                    )
                    return
                if (
                    is_playing
                    and not is_active_drag
                    and isinstance(loaded_idx, int)
                    and isinstance(current_idx, int)
                    and loaded_idx > current_idx
                ):
                    logger.debug(
                        "Dropping future frame %s while playing (current=%s)",
                        loaded_idx,
                        current_idx,
                    )
                    return
        if frame_idx_int is None:
            logger.debug("Skipping non-integer frame index %r.", frame_idx)
            return
        if qimage is None or (hasattr(qimage, "isNull") and qimage.isNull()):
            logger.debug("Skipping null QImage for frame %s.", frame_idx_int)
            return
        if loaded_matches_current and not is_active_drag:
            self._win_method(
                "_clear_seek_status_indicator", self.clear_seek_status_indicator
            )()
            if (
                getattr(win, "_last_rendered_frame_number", None) == frame_idx_int
                and not bool(getattr(win, "_last_rendered_was_scrub_preview", False))
                and qimage is getattr(win, "image", None)
            ):
                if token is not None:
                    win._last_rendered_token = token
                    win._last_rendered_seq = int(token[1])
                return
        resolved_ts = self._win_method(
            "_resolve_frame_timestamp_ms", self.resolve_frame_timestamp_ms
        )(frame_idx_int)
        if resolved_ts is not None:
            win.current_frame_time_stamp = resolved_ts
        frame_path = self._win_method("_frame_image_path", self.frame_image_path)(
            frame_idx_int
        )
        win._last_rendered_frame_number = frame_idx_int
        if token is not None:
            win._last_rendered_token = token
            win._last_rendered_seq = int(token[1])
        win._last_rendered_was_scrub_preview = bool(
            is_active_drag or not loaded_matches_current
        )
        image_to_canvas = getattr(win, "image_to_canvas", None)
        if callable(image_to_canvas):
            image_to_canvas(qimage, frame_path, frame_idx_int)
        if (
            loaded_matches_current
            and getattr(win, "_pending_frame_seek", None) == frame_idx_int
        ):
            win._pending_frame_seek = None

    def frame_image_path(self, frame_number: int) -> Path:
        win = self._window
        results_folder = getattr(win, "video_results_folder", None)
        if results_folder:
            return results_folder / f"{str(results_folder.name)}_{frame_number:09}.png"
        filename = getattr(win, "filename", None)
        if filename:
            try:
                return Path(filename)
            except (TypeError, ValueError) as exc:
                logger.debug("Invalid filename path %r: %s", filename, exc)
        return Path()

    def confirm_unsaved_before_frame_change(self, target_frame: int) -> bool:
        win = self._window
        if not bool(getattr(win, "dirty", False)):
            return True
        current_frame = getattr(win, "frame_number", None)
        if current_frame is not None and int(current_frame) == int(target_frame):
            return True
        auto_save_check = getattr(win, "_is_auto_save_enabled", None)
        run_auto_save = getattr(win, "_run_auto_save", None)
        if callable(auto_save_check) and auto_save_check() and callable(run_auto_save):
            run_auto_save()
            if not bool(getattr(win, "dirty", False)):
                return True
        may_continue = getattr(win, "mayContinue", None)
        if callable(may_continue):
            # Never auto-resume playback behind an unsaved-changes confirmation modal.
            win._resume_playback_after_scrub = False
            if not may_continue():
                win._is_slider_scrubbing = False
                frame_loader = getattr(win, "frame_loader", None)
                set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
                if callable(set_scrubbing):
                    set_scrubbing(False)
                seekbar = getattr(win, "seekbar", None)
                cancel_drag = getattr(seekbar, "cancelDrag", None)
                if callable(cancel_drag):
                    try:
                        cancel_drag()
                    except Exception as exc:
                        logger.debug(
                            "Failed cancelling active timeline drag during playback toggle: %s",
                            exc,
                        )
                if current_frame is not None:
                    self._win_method(
                        "_sync_frame_jump_input", self.sync_frame_jump_input
                    )(int(current_frame))
                    self._win_method("_sync_seekbar_value", self.sync_seekbar_value)(
                        int(current_frame)
                    )
                return False
        return True

    def set_frame_number(self, frame_number: Any) -> None:
        win = self._window
        total_frames = getattr(win, "num_frames", None)
        if total_frames is None:
            return
        frame_idx = int(frame_number)
        if frame_idx >= int(total_frames) or frame_idx < 0:
            return
        if not self._win_method(
            "_confirm_unsaved_before_frame_change",
            self.confirm_unsaved_before_frame_change,
        )(frame_idx):
            return
        cancel_autosave = getattr(win, "_cancel_auto_save", None)
        if callable(cancel_autosave):
            cancel_autosave()
        win.frame_number = frame_idx
        win.filename = str(
            self._win_method("_frame_image_path", self.frame_image_path)(frame_idx)
        )
        win.current_frame_time_stamp = self._win_method(
            "_resolve_frame_timestamp_ms", self.resolve_frame_timestamp_ms
        )(frame_idx)
        self._win_method("_sync_frame_jump_input", self.sync_frame_jump_input)(
            frame_idx
        )
        self._win_method("_sync_seekbar_value", self.sync_seekbar_value)(frame_idx)
        # Dispatch frame decode before timeline/side-panel updates so OpenCV seeking
        # overlaps with UI synchronization on cache misses and cache hits paint first.
        frame_loader = getattr(win, "frame_loader", None)
        if frame_loader is not None:
            win._pending_frame_seek = frame_idx
            if not bool(getattr(win, "isPlaying", False)):
                self._win_method(
                    "_schedule_seek_status_indicator",
                    self.schedule_seek_status_indicator,
                )(frame_idx)
            frame_loader.request(frame_idx)
        else:
            win._pending_frame_seek = None
        if getattr(win, "timeline_panel", None) is not None:
            win.timeline_panel.set_current_frame(frame_idx)
        if not self._win_method(
            "_is_slider_scrubbing_active", self.is_slider_scrubbing_active
        )():
            self._win_method("_sync_frame_side_panels", self.sync_frame_side_panels)(
                frame_idx
            )

    def load_deeplabcut_results(
        self,
        frame_number: int,
        is_multi_animal: Optional[bool] = None,
    ) -> None:
        """Load DeepLabCut / Lightning Pose tracking results for a frame into ``Shape`` objects."""
        win = self._window
        df = getattr(win, "_df_deeplabcut", None)
        if df is None or df.empty:
            return

        try:
            import pandas as pd
        except ImportError:
            logger.warning(
                "Skipping DeepLabCut results for frame %s: 'pandas' is required for "
                "DeepLabCut multi-index DataFrame operations.",
                frame_number,
            )
            return

        if is_multi_animal is None:
            is_multi_animal = bool(
                getattr(win, "_df_deeplabcut_multi_animal", False)
                or df.columns.nlevels == 4
            )

        try:
            row = df.loc[frame_number]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        except KeyError:
            if 0 <= frame_number < len(df.index):
                row = df.iloc[frame_number]
            else:
                logger.debug(
                    "Frame %s is outside the DeepLabCut table bounds (%s rows).",
                    frame_number,
                    len(df.index),
                )
                return
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(
                "Unexpected error accessing DeepLabCut frame %s: %s",
                frame_number,
                exc,
            )
            return

        shapes: list[Shape] = []
        try:
            if getattr(win, "_df_deeplabcut_scorer", None) is None:
                win._df_deeplabcut_scorer = df.columns.get_level_values(0)[0]

            if getattr(win, "_df_deeplabcut_animal_ids", None) is None:
                if is_multi_animal:
                    level_names = list(df.columns.names or [])
                    if "individuals" in level_names:
                        ind_level: Any = "individuals"
                    elif "animal" in level_names:
                        ind_level = "animal"
                    else:
                        ind_level = 1
                    win._df_deeplabcut_animal_ids = list(
                        df.columns.get_level_values(ind_level).unique()
                    )
                else:
                    win._df_deeplabcut_animal_ids = [None]

            if getattr(win, "_df_deeplabcut_bodyparts", None) is None:
                level_names = list(df.columns.names or [])
                bp_level: Any = (
                    "bodyparts"
                    if "bodyparts" in level_names
                    else (2 if is_multi_animal else 1)
                )
                win._df_deeplabcut_bodyparts = list(
                    df.columns.get_level_values(bp_level).unique()
                )

            scorer = win._df_deeplabcut_scorer
            for animal_idx, animal_id in enumerate(win._df_deeplabcut_animal_ids):
                for bodypart in win._df_deeplabcut_bodyparts:
                    if is_multi_animal:
                        x_col = (scorer, animal_id, bodypart, "x")
                        y_col = (scorer, animal_id, bodypart, "y")
                        l_col = (scorer, animal_id, bodypart, "likelihood")
                    else:
                        x_col = (scorer, bodypart, "x")
                        y_col = (scorer, bodypart, "y")
                        l_col = (scorer, bodypart, "likelihood")

                    x = row.get(x_col, None)
                    y = row.get(y_col, None)
                    if pd.notna(x) and pd.notna(y):
                        xf, yf = float(x), float(y)
                        if not (math.isfinite(xf) and math.isfinite(yf)):
                            continue
                        label = (
                            f"{animal_id}_{bodypart}"
                            if is_multi_animal and animal_id is not None
                            else str(bodypart)
                        )
                        shape = Shape(
                            label=label,
                            group_id=animal_idx if is_multi_animal else None,
                            shape_type="point",
                            visible=True,
                        )
                        shape.addPoint(QtCore.QPointF(xf, yf))
                        other_data = getattr(shape, "other_data", None)
                        if not isinstance(other_data, dict):
                            other_data = {}
                            shape.other_data = other_data
                        other_data["display_label"] = str(bodypart)
                        if is_multi_animal and animal_id is not None:
                            other_data["instance_label"] = str(animal_id)
                        like = row.get(l_col, None)
                        if pd.notna(like):
                            try:
                                lf = float(like)
                                if math.isfinite(lf):
                                    other_data["score"] = lf
                            except (TypeError, ValueError) as exc:
                                logger.debug(
                                    "Ignoring invalid DeepLabCut likelihood %r: %s",
                                    like,
                                    exc,
                                )
                        shapes.append(shape)

        except KeyError as e:
            logger.warning(f"Missing columns in DeepLabCut results: {e}")
        except Exception as e:
            logger.error(f"Unexpected error loading DeepLabCut results: {e}")

        load_shapes = getattr(win, "loadShapes", None)
        if callable(load_shapes):
            load_shapes(shapes)
