from __future__ import annotations

import time
from typing import Any, Dict

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.workers import LoadFrameThread
from annolid.realtime.config import Config as RealtimeConfig
from annolid.utils.logger import logger


class WindowLifecycleMixin:
    """File close lifecycle, realtime proxies, and window geometry persistence."""

    def _close_active_non_canvas_view(self) -> bool:
        """Close currently active PDF/Web/3D viewer and return to canvas."""
        viewer_stack = getattr(self, "_viewer_stack", None)
        if viewer_stack is None:
            return False
        try:
            current = viewer_stack.currentWidget()
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Unable to determine active viewer widget: %s", exc)
            return False

        try:
            pdf_manager = getattr(self, "pdf_manager", None)
            if pdf_manager is not None and current is pdf_manager.pdf_widget():
                pdf_manager.close_pdf()
                return True
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed closing active PDF view: %s", exc)

        try:
            web_manager = getattr(self, "web_manager", None)
            if web_manager is not None and current is web_manager.viewer_widget():
                web_manager.close_web()
                return True
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed closing active web view: %s", exc)

        try:
            threejs_manager = getattr(self, "threejs_manager", None)
            if (
                threejs_manager is not None
                and current is threejs_manager.viewer_widget()
            ):
                threejs_manager.close_threejs()
                return True
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed closing active ThreeJS view: %s", exc)
        return False

    def closeFile(self, _value=False, *, suppress_tracking_prompt=False):
        start_ts = time.perf_counter()
        logger.info(
            "Lifecycle close started (video=%s).",
            str(getattr(self, "video_file", None) or ""),
        )
        if self._close_active_non_canvas_view():
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Lifecycle close redirected to non-canvas view close in %.1fms.",
                elapsed_ms,
            )
            return
        if not self.mayContinue():
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Lifecycle close aborted by mayContinue() in %.1fms.", elapsed_ms
            )
            return False
        if not self._closefile_handle_tracking_stop_prompt(
            suppress_tracking_prompt=suppress_tracking_prompt
        ):
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Lifecycle close aborted by tracking prompt in %.1fms.", elapsed_ms
            )
            return False
        self._closefile_reset_view_and_core_state()
        self._closefile_reset_audio_and_slider_state()
        self._closefile_reset_tracking_prediction_state()

        super().closeFile(_value)

        self.open_segment_editor_action.setEnabled(False)
        self._current_video_defined_segments = []
        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
        logger.info("File closed in AnnolidWindow (%.1fms).", elapsed_ms)
        return True

    def _closefile_reset_view_and_core_state(self) -> None:
        self._set_active_view("canvas")
        try:
            cancel_prompt = getattr(
                getattr(self, "canvas", None), "cancel_async_text_prompt", None
            )
            if callable(cancel_prompt):
                cancel_prompt(wait_ms=0, reason="file_closed")
            set_running = getattr(
                getattr(self, "aiRectangle", None), "set_running", None
            )
            if callable(set_running):
                set_running(False)
        except Exception as exc:
            logger.debug("Failed cancelling async text prompt on file close: %s", exc)
        try:
            cancel_florence = getattr(
                getattr(self, "florence_dock", None), "cancel_florence_job", None
            )
            if callable(cancel_florence):
                cancel_florence(wait_ms=0, reason="file_closed")
        except Exception as exc:
            logger.debug("Failed cancelling Florence-2 job on file close: %s", exc)
        self.resetState()
        controller = getattr(self, "dino_controller", None)
        if controller is not None:
            controller.deactivate_patch_similarity()
            controller.deactivate_pca_map()
        self.setClean()
        self.toggleActions(False)
        self.canvas.setEnabled(False)
        self.actions.saveAs.setEnabled(False)
        self.uniqLabelList.clear()
        self.fileListWidget.clear()
        self.video_loader = None
        self.num_frames = None
        self.video_file = None
        self._fit_window_applied_video_key = None
        try:
            if hasattr(self, "embedding_search_widget"):
                self.embedding_search_widget.set_video_path(None)
                self.embedding_search_widget.set_query_frame_index(None)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed clearing embedding search state: %s", exc)
        try:
            queue_widget = getattr(self, "frame_selection_queue_widget", None)
            if queue_widget is not None:
                queue_widget.set_video_context(None, autoload_queue=False)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed clearing label queue state: %s", exc)
        if hasattr(self.canvas, "setCaption"):
            self.canvas.setCaption("")
        if self.caption_widget is not None:
            self.caption_widget.set_caption("")
            self.caption_widget.set_image_path("")
            self.caption_widget.set_video_context(None, None, None)
            self.caption_widget.set_video_segments([])
        reset_edit = getattr(self, "_reset_single_image_edit_state", None)
        if callable(reset_edit):
            reset_edit(clear_original=True)
        dock = getattr(self, "image_editing_dock", None)
        if dock is not None:
            set_mode = getattr(dock, "set_mode", None)
            if callable(set_mode):
                set_mode("text_to_image")
        sync_edit = getattr(self, "_sync_image_editing_dock_state", None)
        if callable(sync_edit):
            sync_edit()

    def _closefile_reset_audio_and_slider_state(self) -> None:
        cleanup_audio = getattr(self, "_cleanup_audio_ui", None)
        if callable(cleanup_audio):
            cleanup_audio()
        else:
            self._release_audio_loader()
            if self.audio_widget:
                self.audio_widget.set_audio_loader(None)
                self.audio_widget.close()
            self.audio_widget = None
            if self.audio_dock:
                self.audio_dock.close()
            self.audio_dock = None
        self.annotation_dir = None
        status_bar = self.statusBar() if hasattr(self, "statusBar") else None
        for attr in (
            "seekbar",
            "saveButton",
            "playButton",
            "frameJumpLabel",
            "frameJumpInput",
        ):
            widget = getattr(self, attr, None)
            if widget is not None:
                if status_bar is not None:
                    try:
                        status_bar.removeWidget(widget)
                    except (AttributeError, RuntimeError) as exc:
                        logger.debug(
                            "Failed removing status bar widget %s: %s", attr, exc
                        )
                try:
                    widget.deleteLater()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed scheduling deletion for %s: %s", attr, exc)
                setattr(self, attr, None)
        self._seekbar_owner = None
        self._play_button_owner = None
        self._large_image_page_count = 0
        self._large_image_seekbar_drag_active = False
        self.behavior_controller.attach_slider(None)
        self.behavior_controller.attach_annotation_store(None)

    def _closefile_reset_tracking_prediction_state(self) -> None:
        cancel_open_sidecars = getattr(self, "_cancel_video_open_sidecar_worker", None)
        if callable(cancel_open_sidecars):
            try:
                cancel_open_sidecars()
            except Exception as exc:
                logger.debug(
                    "Failed cancelling video open sidecar worker during reset: %s",
                    exc,
                )
        setattr(self, "_is_slider_scrubbing", False)
        setattr(self, "_resume_playback_after_scrub", False)
        setattr(self, "_pending_initial_store_enrichment", None)
        setattr(self, "_pending_frame_seek", None)
        setattr(self, "_last_rendered_frame_number", None)
        setattr(self, "_last_rendered_was_scrub_preview", False)
        setattr(self, "_scrub_enrichment_token", "")
        self._df = None
        self._df_deeplabcut = None
        self._df_deeplabcut_scorer = None
        self._df_deeplabcut_columns = None
        self._df_deeplabcut_bodyparts = None
        self._df_deeplabcut_animal_ids = None
        self.label_stats = {}
        self.shape_hash_ids = {}
        self.changed_json_stats = {}
        self._pred_res_folder_suffix = "_tracking_results_labelme"
        self._depth_ndjson_records = {}
        if getattr(self, "depth_manager", None) is not None and callable(
            getattr(self.depth_manager, "clear", None)
        ):
            self.depth_manager.clear()
        else:
            try:
                if self.canvas:
                    self.canvas.setDepthPreviewOverlay(None)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed clearing depth preview overlay: %s", exc)
        if getattr(self, "optical_flow_manager", None) is not None:
            self.optical_flow_manager.clear()
        self.frame_number = 0
        if getattr(self, "timeline_panel", None) is not None:
            self.timeline_panel.clear()
            self.timeline_panel.set_time_range(0, 0)
            self.timeline_panel.set_current_frame(0)
        self._apply_timeline_dock_visibility(video_open=False)
        self.step_size = 1
        self.video_results_folder = None
        self.behavior_controller.clear()
        self.behavior_log_widget.clear()
        stop_playing = getattr(self, "stopPlaying", None)
        if callable(stop_playing):
            try:
                stop_playing()
            except Exception as exc:
                logger.debug(
                    "Failed stopping playback during file close reset: %s", exc
                )
        active_timer = getattr(self, "timer", None)
        if active_timer is not None:
            try:
                active_timer.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed stopping playback timer during file close reset: %s", exc
                )
            try:
                active_timer.deleteLater()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed deleting playback timer during file close reset: %s", exc
                )
        self.isPlaying = False
        self._time_stamp = ""
        self.saveButton = None
        self.playButton = None
        self.timer = None
        self.filename = None
        self.canvas.pixmap = None
        self.event_type = None
        step_widget = getattr(self, "stepSizeWidget", None)
        if step_widget is not None:
            try:
                step_widget.setEnabled(True)
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed re-enabling stepSizeWidget during file close reset: %s",
                    exc,
                )
            spin_box = getattr(step_widget, "step_size_spin_box", None)
            if spin_box is not None:
                try:
                    with QtCore.QSignalBlocker(spin_box):
                        step_widget.set_value(1)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed resetting stepSizeWidget value with signal blocker: %s",
                        exc,
                    )
            elif callable(getattr(step_widget, "set_value", None)):
                try:
                    step_widget.set_value(1)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Failed resetting stepSizeWidget value: %s", exc)
            occ_cb = getattr(step_widget, "occclusion_checkbox", None)
            if occ_cb is not None:
                try:
                    occ_cb.setChecked(True)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed resetting occlusion checkbox during file close reset: %s",
                        exc,
                    )
        self.prev_shapes = None
        self.pred_worker = None
        self.stop_prediction_flag = False
        self.imageData = None
        self._behavior_modifier_state.clear()
        self._active_subject_name = None
        if hasattr(self, "behavior_controls_widget"):
            self.behavior_controls_widget.set_modifier_states(
                [],
                allowed=self._modifier_ids_from_schema(),
            )
            self.behavior_controls_widget.set_category_badge(None, None)
            self.behavior_controls_widget.show_warning(None)
        cancel_open_sidecars = getattr(self, "_cancel_video_open_sidecar_worker", None)
        if callable(cancel_open_sidecars):
            try:
                cancel_open_sidecars()
            except Exception as exc:
                logger.debug(
                    "Failed cancelling video open sidecar worker before stopping loader: %s",
                    exc,
                )
        cancel_seek_proxy = getattr(self, "_cancel_seek_proxy_worker", None)
        if callable(cancel_seek_proxy):
            try:
                cancel_seek_proxy()
            except Exception as exc:
                logger.debug(
                    "Failed cancelling seek proxy worker during file close reset: %s",
                    exc,
                )
        self._stop_frame_loader()
        self.frame_loader = LoadFrameThread()
        clear_annot_caches = getattr(self, "_clear_frame_annotation_caches", None)
        if callable(clear_annot_caches):
            clear_annot_caches()
        if self.video_processor is not None and hasattr(
            self.video_processor, "cutie_processor"
        ):
            self.video_processor.cutie_processor = None
        self.video_processor = None
        self.fps = None
        self.only_json_files = False
        self._stop_prediction_folder_watcher()
        if self.seekbar:
            self.seekbar.removeMarksByType("predicted")
            self.seekbar.removeMarksByType("predicted_existing")
            self.seekbar.removeMarksByType("missing_instance")
            self.seekbar.removeMarksByType("label_queue")

    def _closefile_handle_tracking_stop_prompt(
        self, *, suppress_tracking_prompt: bool
    ) -> bool:
        if not self.tracking_controller.is_tracking_busy():
            return True
        if suppress_tracking_prompt or self.tracking_controller.is_track_all_running():
            logger.info(
                "Skipping tracking stop prompt while batch processing is active."
            )
            return True

        reply = QtWidgets.QMessageBox.question(
            self,
            "Tracking in Progress",
            "Stop tracking and close video?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply == QtWidgets.QMessageBox.Yes:
            stop_start = time.perf_counter()
            self.tracking_controller.stop_active_worker()
            stop_elapsed_ms = (time.perf_counter() - stop_start) * 1000.0
            logger.info(
                "Requested active tracking worker stop in %.1fms.", stop_elapsed_ms
            )
            return True
        return False

    def _update_frame_display_and_emit_update(self):
        self._emit_live_frame_update()

    def _show_realtime_control_dialog(self):
        manager = getattr(self, "realtime_manager", None)
        if manager is None and hasattr(self, "ensure_realtime_manager"):
            try:
                manager = self.ensure_realtime_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.show_control_dialog()

    def _handle_realtime_start_request(
        self, realtime_config: RealtimeConfig, extras: Dict[str, Any]
    ):
        manager = getattr(self, "realtime_manager", None)
        if manager is None and hasattr(self, "ensure_realtime_manager"):
            try:
                manager = self.ensure_realtime_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager._handle_realtime_start_request(realtime_config, extras)

    def start_realtime_inference(
        self, realtime_config: RealtimeConfig, extras: Dict[str, Any]
    ):
        manager = getattr(self, "realtime_manager", None)
        if manager is None and hasattr(self, "ensure_realtime_manager"):
            try:
                manager = self.ensure_realtime_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.start_realtime_inference(realtime_config, extras)

    def stop_realtime_inference(self):
        if getattr(self, "realtime_manager", None) is not None:
            self.realtime_manager.stop_realtime_inference()

    def closeEvent(self, event):
        if bool(getattr(self, "dirty", False)):
            if (
                callable(getattr(self, "_is_auto_save_enabled", None))
                and self._is_auto_save_enabled()
                and getattr(self, "filename", None)
                and callable(getattr(self, "_run_auto_save", None))
            ):
                try:
                    self._run_auto_save()
                except Exception as exc:
                    logger.debug("Auto-save flush on close failed: %s", exc)
            if (
                bool(getattr(self, "dirty", False))
                and self.isVisible()
                and callable(getattr(self, "mayContinue", None))
                and not self.mayContinue()
            ):
                event.ignore()
                return
        try:
            cancel_prompt = getattr(
                getattr(self, "canvas", None), "cancel_async_text_prompt", None
            )
            if callable(cancel_prompt):
                cancel_prompt(wait_ms=2000, reason="closing", notify_callback=False)
        except Exception as exc:
            logger.debug("Failed stopping async text prompt on close: %s", exc)
        try:
            florence_dock = getattr(self, "florence_dock", None)
            if florence_dock is not None:
                cancel_florence = getattr(florence_dock, "cancel_florence_job", None)
                if callable(cancel_florence):
                    cancel_florence(wait_ms=2000, reason="closing")
                close_predictors = getattr(florence_dock, "close_predictors", None)
                if callable(close_predictors):
                    close_predictors()
        except Exception as exc:
            logger.debug("Failed stopping Florence-2 dock on close: %s", exc)
        try:
            image_editing_dock = getattr(self, "image_editing_dock", None)
            if image_editing_dock is not None:
                shutdown_editor = getattr(image_editing_dock, "shutdown", None)
                if callable(shutdown_editor):
                    shutdown_editor(wait_ms=2000)
        except Exception as exc:
            logger.debug("Failed stopping Image Editing dock on close: %s", exc)
        try:
            cancel_export = getattr(self, "_cancel_active_project_export", None)
            if callable(cancel_export):
                cancel_export(wait_ms=2000)
        except Exception as exc:
            logger.debug("Failed stopping active project export on close: %s", exc)
        try:
            fs_worker = getattr(self, "_frame_selection_worker", None)
            if fs_worker is not None and fs_worker.isRunning():
                fs_worker.stop()
                fs_worker.wait(2000)
        except Exception as exc:
            logger.debug("Failed stopping frame selection worker on close: %s", exc)
        try:
            queue_widget = getattr(self, "frame_selection_queue_widget", None)
            if queue_widget is not None:
                queue_widget.shutdown_workers()
        except Exception as exc:
            logger.debug("Failed shutting down label queue workers on close: %s", exc)
        for dlg_attr in ("_file_audit_dialog", "_project_hub_dialog"):
            dlg = getattr(self, dlg_attr, None)
            if dlg is not None:
                try:
                    dlg.close()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed closing auxiliary dialog %s on exit: %s",
                        dlg_attr,
                        exc,
                    )
        try:
            recording_widget = getattr(self, "recording_widget", None)
            if recording_widget is not None and (
                getattr(recording_widget, "is_recording", False)
                or getattr(recording_widget, "_async_writer", None) is not None
                or getattr(recording_widget, "video_writer", None) is not None
            ):
                recording_widget.stop_recording(show_message=False)
        except Exception as exc:
            logger.debug("Failed stopping active recording on close: %s", exc)
        try:
            flow_mgr = getattr(self, "optical_flow_manager", None)
            if flow_mgr is not None and callable(getattr(flow_mgr, "stop_tool", None)):
                flow_mgr.stop_tool()
        except Exception as exc:
            logger.debug("Failed stopping optical flow worker on close: %s", exc)
        try:
            depth_mgr = getattr(self, "depth_manager", None)
            if depth_mgr is not None and callable(getattr(depth_mgr, "stop", None)):
                depth_mgr.stop(timeout_ms=2000, restore_canvas=False)
        except Exception as exc:
            logger.debug("Failed stopping depth worker on close: %s", exc)
        try:
            cancel_large_img = getattr(self, "_cancelLargeImageOptimization", None)
            if callable(cancel_large_img):
                cancel_large_img(wait_ms=200)
        except Exception as exc:
            logger.debug("Failed stopping large image optimization on close: %s", exc)
        try:
            self.clean_up()
        except Exception as exc:
            logger.debug("Failed during window cleanup on close: %s", exc)
        try:
            self.stop_realtime_inference()
        except Exception as exc:
            logger.error(
                "Error stopping realtime inference on exit: %s", exc, exc_info=True
            )
        try:
            for proc in getattr(self, "_active_training_subprocesses", []):
                if proc.poll() is None:
                    proc.terminate()
        except Exception as exc:
            logger.debug("Failed terminating training subprocesses on close: %s", exc)
        try:
            current_file = str(getattr(self, "filename", "") or "").strip()
            if current_file:
                self.settings.setValue("session/last_worked_file", current_file)
        except Exception as exc:
            logger.debug("Failed to persist last worked file on close: %s", exc)
        try:
            self._persist_window_geometry(force=True)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed persisting window geometry on close: %s", exc)
        try:
            if getattr(self, "sam3_manager", None):
                self.sam3_manager.close_session()
        except Exception as exc:
            logger.warning("Error closing SAM3 session on exit: %s", exc)
        super().closeEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        timer = getattr(self, "_window_state_save_timer", None)
        if timer is not None and self.windowState() == QtCore.Qt.WindowNoState:
            timer.start()

    def moveEvent(self, event: QtGui.QMoveEvent) -> None:
        super().moveEvent(event)
        timer = getattr(self, "_window_state_save_timer", None)
        if timer is not None and self.windowState() == QtCore.Qt.WindowNoState:
            timer.start()

    def _persist_window_geometry(self, force: bool = False) -> None:
        if not force and self.windowState() != QtCore.Qt.WindowNoState:
            return
        try:
            self.settings.setValue("window/position", self.pos())
            self.settings.setValue("window/size", self.size())
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed to persist window geometry: %s", exc)
