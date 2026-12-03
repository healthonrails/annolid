from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui

from annolid.gui.shape import Shape
from annolid.utils.logger import logger


class FramePlaybackMixin:
    """Frame playback, loading, and DeepLabCut frame parsing helpers."""

    _PLAYBACK_EMBEDDING_SYNC_STRIDE = 5
    _SEEK_STATUS_DELAY_MS = 250

    def togglePlay(self):
        if self.isPlaying:
            self.stopPlaying()
            self.update_step_size(1)
            if hasattr(self, "_set_play_button_state"):
                self._set_play_button_state(False)
        else:
            self.startPlaying()
            if hasattr(self, "_set_play_button_state"):
                self._set_play_button_state(True)

    @staticmethod
    def _control_matches_int_value(control, target: int) -> bool:
        value_attr = getattr(control, "value", None)
        if not callable(value_attr):
            return False
        try:
            return int(value_attr()) == int(target)
        except Exception:
            return False

    def _sync_frame_jump_input(self, frame_number: int) -> None:
        frame_jump = getattr(self, "frameJumpInput", None)
        if frame_jump is None:
            return
        target = int(frame_number)
        if self._control_matches_int_value(frame_jump, target):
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

    def _sync_seekbar_value(self, frame_number: int) -> None:
        seekbar = getattr(self, "seekbar", None)
        if seekbar is None:
            return
        target = int(frame_number)
        if self._control_matches_int_value(seekbar, target):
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

    def _resolve_frame_timestamp_ms(self, frame_number: int) -> Optional[float]:
        frame_loader = getattr(self, "frame_loader", None)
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
        fps = getattr(self, "fps", None)
        try:
            fps_val = float(fps) if fps is not None else 0.0
        except (TypeError, ValueError):
            fps_val = 0.0
        if fps_val > 0.0:
            return (float(frame_number) / fps_val) * 1000.0
        video_loader = getattr(self, "video_loader", None)
        if video_loader is not None and hasattr(video_loader, "get_time_stamp"):
            try:
                return video_loader.get_time_stamp()
            except Exception:
                return None
        return None

    def _is_sparse_keyframe_video(self) -> bool:
        video_loader = getattr(self, "video_loader", None)
        stats_fn = getattr(video_loader, "keyframe_seek_stats", None)
        if not callable(stats_fn):
            return False
        try:
            stats = stats_fn()
            return bool(isinstance(stats, dict) and stats.get("is_sparse"))
        except Exception:
            return False

    def _show_seek_status_message(self, message: str, timeout_ms: int = 0) -> None:
        status_bar_fn = getattr(self, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            status_bar = status_bar_fn()
            if status_bar is not None:
                status_bar.showMessage(message, int(timeout_ms))
                setattr(self, "_seek_status_message_active", True)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed showing seek status message: %s", exc)

    def _clear_seek_status_indicator(self) -> None:
        timer = getattr(self, "_seek_status_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping seek status timer: %s", exc)
        setattr(self, "_seek_status_target_frame", None)
        if bool(getattr(self, "_seek_status_message_active", False)):
            setattr(self, "_seek_status_message_active", False)
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    status_bar = status_bar_fn()
                    if status_bar is not None:
                        status_bar.clearMessage()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed clearing seek status message: %s", exc)

    def _schedule_seek_status_indicator(self, frame_number: int) -> None:
        target = int(frame_number)
        frame_loader = getattr(self, "frame_loader", None)
        get_cached = getattr(frame_loader, "get_cached_frame", None)
        if callable(get_cached):
            try:
                if get_cached(target) is not None:
                    self._clear_seek_status_indicator()
                    return
            except Exception as exc:
                logger.debug(
                    "Failed checking cached frame %s for seek status indicator: %s",
                    target,
                    exc,
                )
        setattr(self, "_seek_status_target_frame", target)
        if QtCore.QCoreApplication.instance() is None:
            return
        timer = getattr(self, "_seek_status_timer", None)
        if timer is None:
            parent = self if isinstance(self, QtCore.QObject) else None
            timer = QtCore.QTimer(parent)
            timer.setSingleShot(True)
            timer.timeout.connect(self._on_seek_status_timeout)
            setattr(self, "_seek_status_timer", timer)
        timer.start(max(50, int(getattr(self, "_SEEK_STATUS_DELAY_MS", 250))))

    def _on_seek_status_timeout(self) -> None:
        target = getattr(self, "_seek_status_target_frame", None)
        current = getattr(self, "frame_number", None)
        if target is None or current is None:
            return
        try:
            target_idx = int(target)
            current_idx = int(current)
        except Exception:
            return
        if target_idx != current_idx:
            return
        if getattr(
            self, "_last_rendered_frame_number", None
        ) == target_idx and not bool(
            getattr(self, "_last_rendered_was_scrub_preview", False)
        ):
            return
        if self._is_sparse_keyframe_video():
            msg = (
                f"Seeking frame {target_idx}... "
                "(video has sparse keyframes; re-encoding with regular keyframes speeds up seeking)"
            )
        else:
            msg = f"Seeking frame {target_idx}..."
        self._show_seek_status_message(msg, timeout_ms=0)

    def _on_frame_seek_progress(
        self, target_frame: int, current_frame: int, elapsed_ms: int
    ) -> None:
        """Display live decode progress during long seeks on sparse-keyframe videos."""
        current = getattr(self, "frame_number", None)
        if current is None:
            return
        try:
            target_idx = int(target_frame)
            cur_idx = int(current_frame)
            if target_idx != int(current):
                return
        except Exception:
            return
        if self._is_sparse_keyframe_video() and int(elapsed_ms) >= 1500:
            msg = (
                f"Seeking frame {target_idx} ({cur_idx}/{target_idx}) — "
                "sparse keyframes detected (re-encode with regular keyframes for instant seek)"
            )
        else:
            msg = f"Seeking frame {target_idx} ({cur_idx}/{target_idx})..."
        self._show_seek_status_message(msg, timeout_ms=0)

    def _sync_frame_loader_token_scope(self) -> None:
        frame_loader = getattr(self, "frame_loader", None)
        loader_id = id(frame_loader) if frame_loader is not None else None
        if getattr(self, "_last_rendered_loader_id", None) != loader_id:
            self._last_rendered_loader_id = loader_id
            self._last_rendered_token = None
            self._last_rendered_seq = 0

    def _frame_loader_current_generation(self) -> Optional[int]:
        frame_loader = getattr(self, "frame_loader", None)
        if frame_loader is None:
            return None
        gen = getattr(frame_loader, "current_generation", None)
        if isinstance(gen, int):
            return gen
        return None

    def _resolve_frame_signal_token(
        self,
        frame_idx: int,
        generation: Optional[int],
        request_seq: Optional[int],
        *,
        for_error: bool = False,
    ) -> Optional[tuple[int, int]]:
        if generation is not None and request_seq is not None:
            return (int(generation), int(request_seq))
        frame_loader = getattr(self, "frame_loader", None)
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
            async_token = async_fn(int(frame_idx), for_error=for_error)
            if async_token is not None:
                return (int(async_token[0]), int(async_token[1]))
        return None

    def _is_stale_frame_token(self, token: Optional[tuple[int, int]]) -> bool:
        if token is None:
            return False
        current_gen = self._frame_loader_current_generation()
        if current_gen is not None and token[0] < current_gen:
            return True
        last_token = getattr(self, "_last_rendered_token", None)
        if last_token is not None and token < last_token:
            return True
        return False

    def _on_frame_load_error(
        self,
        frame_idx: int,
        message: str,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Surface frame decode errors without blocking playback with a modal dialog."""
        self._sync_frame_loader_token_scope()
        token = self._resolve_frame_signal_token(
            frame_idx, generation, request_seq, for_error=True
        )
        if self._is_stale_frame_token(token):
            logger.debug(
                "Dropping stale frame_error for frame %s (token=%s, last_rendered=%s).",
                frame_idx,
                token,
                getattr(self, "_last_rendered_token", None),
            )
            return
        current = getattr(self, "frame_number", None)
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
        self._clear_seek_status_indicator()
        status_bar_fn = getattr(self, "statusBar", None)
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

    def _is_slider_scrubbing_active(self) -> bool:
        if bool(getattr(self, "_is_slider_scrubbing", False)):
            return True
        seekbar = getattr(self, "seekbar", None)
        is_dragging_fn = getattr(seekbar, "isDragging", None)
        if callable(is_dragging_fn):
            try:
                return bool(is_dragging_fn())
            except Exception:
                return False
        return False

    def _is_active_drag_scrubbing(self) -> bool:
        """Return True once the user actually dragged past click-jitter threshold.

        Pure clicks on the slider bar should decode and enrich immediately in one
        pass without flashing an unannotated preview frame or accepting stale
        frames from a prior click.
        """
        if not self._is_slider_scrubbing_active():
            return False
        seekbar = getattr(self, "seekbar", None)
        has_dragged_fn = getattr(seekbar, "hasDragged", None)
        if callable(has_dragged_fn):
            try:
                return bool(has_dragged_fn())
            except Exception:
                return True
        return True

    def _sync_frame_side_panels(self, frame_number: int) -> None:
        if hasattr(self, "_refresh_ethogram_active_badges"):
            try:
                self._refresh_ethogram_active_badges(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed refreshing ethogram active badges for frame %s: %s",
                    frame_number,
                    exc,
                )
        if hasattr(self, "_sync_boris_media_and_streams"):
            try:
                self._sync_boris_media_and_streams(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed syncing BORIS media/streams for frame %s: %s",
                    frame_number,
                    exc,
                )
        self._update_audio_playhead(frame_number)
        if self.isPlaying and not self._suppress_audio_seek:
            if hasattr(self, "_play_synchronized_video_audio"):
                self._play_synchronized_video_audio(frame_number)
            else:
                audio_loader = self._active_audio_loader()
                if audio_loader:
                    audio_loader.play(start_frame=frame_number)
            if hasattr(self, "_anchor_playback_clock"):
                self._anchor_playback_clock(frame_number)
        if self.caption_widget is not None:
            self.caption_widget.set_image_path(self.filename)
        should_refresh_embedding = True
        if bool(getattr(self, "isPlaying", False)):
            stride = int(getattr(self, "_PLAYBACK_EMBEDDING_SYNC_STRIDE", 5) or 5)
            stride = max(1, stride)
            should_refresh_embedding = (int(frame_number) % stride) == 0
        if should_refresh_embedding:
            self._update_embedding_query_frame()
        queue_widget = getattr(self, "frame_selection_queue_widget", None)
        if queue_widget is not None and not bool(getattr(self, "isPlaying", False)):
            try:
                queue_widget.set_current_frame(frame_number)
            except Exception as exc:
                logger.debug(
                    "Failed updating review queue widget to frame %s: %s",
                    frame_number,
                    exc,
                )

    def _on_seekbar_slider_pressed(self) -> None:
        self._is_slider_scrubbing = True
        was_playing = bool(getattr(self, "isPlaying", False))
        self._resume_playback_after_scrub = was_playing
        if was_playing:
            stop_playing = getattr(self, "stopPlaying", None)
            if callable(stop_playing):
                stop_playing()
            else:
                self.isPlaying = False
        frame_loader = getattr(self, "frame_loader", None)
        set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
        if callable(set_scrubbing):
            set_scrubbing(True)

    def _on_seekbar_slider_released(self) -> None:
        self._is_slider_scrubbing = False
        setattr(self, "_scrub_enrichment_token", "")
        frame_loader = getattr(self, "frame_loader", None)
        set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
        if callable(set_scrubbing):
            set_scrubbing(False)

        target_frame = getattr(self, "frame_number", None)
        if target_frame is not None and getattr(self, "video_loader", None) is not None:
            target_idx = int(target_frame)
            self.filename = str(self._frame_image_path(target_idx))
            self.current_frame_time_stamp = self._resolve_frame_timestamp_ms(target_idx)
            self._sync_frame_jump_input(target_idx)
            self._sync_seekbar_value(target_idx)
            if getattr(self, "timeline_panel", None) is not None:
                self.timeline_panel.set_current_frame(target_idx)
            self._sync_frame_side_panels(target_idx)
            same_frame_preview_only = (
                getattr(self, "_last_rendered_frame_number", None) == target_idx
                and bool(getattr(self, "_last_rendered_was_scrub_preview", False))
                and not bool((getattr(self, "_config", None) or {}).get("keep_prev"))
                and getattr(self, "image", None) is not None
                and callable(getattr(self, "_run_frame_enrichment", None))
            )
            if same_frame_preview_only:
                self._run_frame_enrichment(
                    frame_number=target_idx,
                    filename=Path(self.filename),
                    qimage=self.image,
                )
                self._last_rendered_was_scrub_preview = False
            else:
                needs_final_render = getattr(
                    self, "_last_rendered_frame_number", None
                ) != target_idx or bool(
                    getattr(self, "_last_rendered_was_scrub_preview", False)
                )
                if needs_final_render and frame_loader is not None:
                    cancel_autosave = getattr(self, "_cancel_auto_save", None)
                    if callable(cancel_autosave):
                        cancel_autosave()
                    self._pending_frame_seek = target_idx
                    frame_loader.request(target_idx)

        if bool(getattr(self, "_resume_playback_after_scrub", False)):
            self._resume_playback_after_scrub = False
            start_playing = getattr(self, "startPlaying", None)
            if callable(start_playing):
                start_playing()

    def _on_frame_loaded(
        self,
        frame_idx: int,
        qimage: QtGui.QImage,
        generation: Optional[int] = None,
        request_seq: Optional[int] = None,
    ) -> None:
        """Render frame updates with lag tolerance during playback and active dragging.

        In active playback/tracking runs, decoder throughput can lag behind
        timer-driven frame requests. During active slider dragging (once moved
        past click jitter), mouse events outpace random seeks, so we also allow
        freshly decoded preview frames to paint immediately rather than freezing
        the canvas until mouse release. For paused jumps and pure slider clicks,
        we drop stale frames and render the exact target with full annotations.
        """
        self._sync_frame_loader_token_scope()
        token = self._resolve_frame_signal_token(
            frame_idx, generation, request_seq, for_error=False
        )
        if self._is_stale_frame_token(token):
            logger.debug(
                "Dropping stale frame %s (token=%s, last_rendered=%s).",
                frame_idx,
                token,
                getattr(self, "_last_rendered_token", None),
            )
            return
        is_active_drag = self._is_active_drag_scrubbing()
        current = getattr(self, "frame_number", None)
        loaded_matches_current = True
        if current is not None:
            try:
                current_idx = int(current)
                loaded_idx = int(frame_idx)
            except Exception:
                current_idx = current
                loaded_idx = frame_idx
            loaded_matches_current = loaded_idx == current_idx
            if not loaded_matches_current:
                is_playing = bool(getattr(self, "isPlaying", False))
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
                    and int(loaded_idx) > int(current_idx)
                ):
                    logger.debug(
                        "Dropping future frame %s while playing (current=%s)",
                        loaded_idx,
                        current_idx,
                    )
                    return
        if qimage is None or (hasattr(qimage, "isNull") and qimage.isNull()):
            logger.debug("Skipping null QImage for frame %s.", frame_idx)
            return
        if loaded_matches_current and not is_active_drag:
            self._clear_seek_status_indicator()
            if (
                getattr(self, "_last_rendered_frame_number", None) == int(frame_idx)
                and not bool(getattr(self, "_last_rendered_was_scrub_preview", False))
                and qimage is getattr(self, "image", None)
            ):
                if token is not None:
                    self._last_rendered_token = token
                    self._last_rendered_seq = int(token[1])
                return
        resolved_ts = self._resolve_frame_timestamp_ms(int(frame_idx))
        if resolved_ts is not None:
            self.current_frame_time_stamp = resolved_ts
        frame_path = self._frame_image_path(frame_idx)
        self._last_rendered_frame_number = int(frame_idx)
        if token is not None:
            self._last_rendered_token = token
            self._last_rendered_seq = int(token[1])
        self._last_rendered_was_scrub_preview = bool(
            is_active_drag or not loaded_matches_current
        )
        self.image_to_canvas(qimage, frame_path, frame_idx)
        if loaded_matches_current and getattr(self, "_pending_frame_seek", None) == int(
            frame_idx
        ):
            self._pending_frame_seek = None

    def _frame_image_path(self, frame_number: int) -> Path:
        if self.video_results_folder:
            return (
                self.video_results_folder
                / f"{str(self.video_results_folder.name)}_{frame_number:09}.png"
            )
        if getattr(self, "filename", None):
            try:
                return Path(self.filename)
            except (TypeError, ValueError) as exc:
                logger.debug("Invalid filename path %r: %s", self.filename, exc)
        return Path()

    def _confirm_unsaved_before_frame_change(self, target_frame: int) -> bool:
        if not bool(getattr(self, "dirty", False)):
            return True
        current_frame = getattr(self, "frame_number", None)
        if current_frame is not None and int(current_frame) == int(target_frame):
            return True
        auto_save_check = getattr(self, "_is_auto_save_enabled", None)
        run_auto_save = getattr(self, "_run_auto_save", None)
        if callable(auto_save_check) and auto_save_check() and callable(run_auto_save):
            run_auto_save()
            if not bool(getattr(self, "dirty", False)):
                return True
        may_continue = getattr(self, "mayContinue", None)
        if callable(may_continue):
            # Never auto-resume playback behind an unsaved-changes confirmation modal.
            self._resume_playback_after_scrub = False
            if not may_continue():
                self._is_slider_scrubbing = False
                frame_loader = getattr(self, "frame_loader", None)
                set_scrubbing = getattr(frame_loader, "set_scrubbing", None)
                if callable(set_scrubbing):
                    set_scrubbing(False)
                seekbar = getattr(self, "seekbar", None)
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
                    self._sync_frame_jump_input(int(current_frame))
                    self._sync_seekbar_value(int(current_frame))
                return False
        return True

    def set_frame_number(self, frame_number):
        total_frames = getattr(self, "num_frames", None)
        if total_frames is None:
            return
        frame_number = int(frame_number)
        if frame_number >= int(total_frames) or frame_number < 0:
            return
        if not self._confirm_unsaved_before_frame_change(frame_number):
            return
        cancel_autosave = getattr(self, "_cancel_auto_save", None)
        if callable(cancel_autosave):
            cancel_autosave()
        self.frame_number = frame_number
        self.filename = str(self._frame_image_path(frame_number))
        self.current_frame_time_stamp = self._resolve_frame_timestamp_ms(frame_number)
        self._sync_frame_jump_input(frame_number)
        self._sync_seekbar_value(frame_number)
        # Dispatch frame decode before timeline/side-panel updates so OpenCV seeking
        # overlaps with UI synchronization on cache misses and cache hits paint first.
        if self.frame_loader is not None:
            self._pending_frame_seek = frame_number
            if not bool(getattr(self, "isPlaying", False)):
                self._schedule_seek_status_indicator(frame_number)
            self.frame_loader.request(frame_number)
        else:
            self._pending_frame_seek = None
        if getattr(self, "timeline_panel", None) is not None:
            self.timeline_panel.set_current_frame(frame_number)
        if not self._is_slider_scrubbing_active():
            self._sync_frame_side_panels(frame_number)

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
        if self._df_deeplabcut is None or self._df_deeplabcut.empty:
            return

        import math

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
                getattr(self, "_df_deeplabcut_multi_animal", False)
                or self._df_deeplabcut.columns.nlevels == 4
            )

        try:
            row = self._df_deeplabcut.loc[frame_number]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        except KeyError:
            if 0 <= frame_number < len(self._df_deeplabcut.index):
                row = self._df_deeplabcut.iloc[frame_number]
            else:
                logger.debug(
                    "Frame %s is outside the DeepLabCut table bounds (%s rows).",
                    frame_number,
                    len(self._df_deeplabcut.index),
                )
                return
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(
                "Unexpected error accessing DeepLabCut frame %s: %s",
                frame_number,
                exc,
            )
            return

        shapes = []
        try:
            if self._df_deeplabcut_scorer is None:
                self._df_deeplabcut_scorer = (
                    self._df_deeplabcut.columns.get_level_values(0)[0]
                )

            if self._df_deeplabcut_animal_ids is None:
                if is_multi_animal:
                    level_names = list(self._df_deeplabcut.columns.names or [])
                    if "individuals" in level_names:
                        ind_level = "individuals"
                    elif "animal" in level_names:
                        ind_level = "animal"
                    else:
                        ind_level = 1
                    self._df_deeplabcut_animal_ids = list(
                        self._df_deeplabcut.columns.get_level_values(ind_level).unique()
                    )
                else:
                    self._df_deeplabcut_animal_ids = [None]

            if self._df_deeplabcut_bodyparts is None:
                level_names = list(self._df_deeplabcut.columns.names or [])
                bp_level = (
                    "bodyparts"
                    if "bodyparts" in level_names
                    else (2 if is_multi_animal else 1)
                )
                self._df_deeplabcut_bodyparts = list(
                    self._df_deeplabcut.columns.get_level_values(bp_level).unique()
                )

            for animal_idx, animal_id in enumerate(self._df_deeplabcut_animal_ids):
                for bodypart in self._df_deeplabcut_bodyparts:
                    if is_multi_animal:
                        x_col = (self._df_deeplabcut_scorer, animal_id, bodypart, "x")
                        y_col = (self._df_deeplabcut_scorer, animal_id, bodypart, "y")
                        l_col = (
                            self._df_deeplabcut_scorer,
                            animal_id,
                            bodypart,
                            "likelihood",
                        )
                    else:
                        x_col = (self._df_deeplabcut_scorer, bodypart, "x")
                        y_col = (self._df_deeplabcut_scorer, bodypart, "y")
                        l_col = (self._df_deeplabcut_scorer, bodypart, "likelihood")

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
                            except (TypeError, ValueError):
                                pass
                        shapes.append(shape)

        except KeyError as e:
            logger.warning(f"Missing columns in DeepLabCut results: {e}")
        except Exception as e:
            logger.error(f"Unexpected error loading DeepLabCut results: {e}")

        self.loadShapes(shapes)
