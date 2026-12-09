"""Controller for legacy video prediction run lifecycle, worker dispatch, and completion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy import QtCore, QtWidgets

from annolid.gui.prediction_adapters import resolve_prediction_adapter
from annolid.gui.workers import FlexibleWorker
from annolid.infrastructure.filesystem import should_start_predictions_from_frame0
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger

__all__ = ["PredictionRunController"]


class PredictionRunController:
    """Orchestrate video prediction start/end resolution, worker build, preview, and completion."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _finalize_progress(self, message: str) -> None:
        finalize_progress = getattr(self._window, "_finalize_prediction_progress", None)
        if callable(finalize_progress):
            finalize_progress(message)

    def resolve_legacy_video_start_frame(
        self, model_name: Any, model_weight: Any
    ) -> tuple[int, int | None, bool]:
        win = self._window
        inference_start_frame = max(0, int(win.frame_number or 0) + 1)
        forced_start_frame = getattr(win, "_prediction_forced_start_frame", None)
        forced_end_frame = getattr(win, "_prediction_forced_end_frame", None)
        has_forced_start = forced_start_frame is not None
        has_forced_end = forced_end_frame is not None
        if has_forced_start:
            try:
                inference_start_frame = max(0, int(forced_start_frame))
            except Exception:
                has_forced_start = False
        if has_forced_end:
            try:
                forced_end_frame = max(0, int(forced_end_frame))
            except Exception:
                forced_end_frame = None
                has_forced_end = False

        is_point_tracking_model = bool(
            win._is_cotracker_model(model_name, model_weight)
            or win._is_cowtracker_model(model_name, model_weight)
            or win._is_tapnext_model(model_name, model_weight)
            or win._is_dino_kpseg_tracker_model(model_name, model_weight)
            or win._is_dino_keypoint_model(model_name, model_weight)
        )
        if win.video_results_folder and not has_forced_start:
            try:
                results_folder = Path(win.video_results_folder)
                max_valid_frame = (
                    int(win.num_frames) - 1 if int(win.num_frames or 0) > 0 else None
                )
                # Refresh existing predicted marks before a restarted run so users
                # can see completed sections immediately.
                win._scan_prediction_folder(str(results_folder))
                manual_seed_max = -1
                manual_seed_first = -1
                try:
                    discover = getattr(win, "_discover_manual_seed_frames", None)
                    seed_frames = (
                        set(discover(results_folder)) if callable(discover) else set()
                    )
                    if seed_frames:
                        seed_frames_sorted = sorted(int(frame) for frame in seed_frames)
                        manual_seed_first = int(seed_frames_sorted[0])
                        manual_seed_max = int(seed_frames_sorted[-1])
                except Exception:
                    manual_seed_max = -1
                    manual_seed_first = -1

                persist_json = bool(
                    getattr(
                        getattr(win, "tracker_runtime_config", None),
                        "persist_labelme_json",
                        False,
                    )
                )
                max_existing = win._max_predicted_frame_index(
                    results_folder,
                    include_store=not persist_json,
                    max_valid_frame=max_valid_frame,
                )
                if win._is_cutie_tracking_model(model_name):
                    # CUTIE should not scan/predict before the first manual seed.
                    # Restart from existing predictions when available, otherwise
                    # continue after the latest manual seed (multi-seed safe).
                    inference_start_frame = (
                        win._resolve_cutie_start_frame_from_seed_state(
                            int(inference_start_frame),
                            int(max_existing),
                            int(manual_seed_max),
                        )
                    )
                elif win.sam3_manager.is_sam3_model(model_name, model_weight):
                    inference_start_frame = (
                        win._resolve_sam3_start_frame_from_seed_state(
                            int(inference_start_frame),
                            int(manual_seed_first),
                        )
                    )
                elif win._is_body_part_seg_model(model_name, model_weight):
                    # Second-pass intra-instance body-part segmentation runs across
                    # already-tracked frames starting from frame 0 unless forced.
                    inference_start_frame = 0
                elif manual_seed_max >= 0:
                    inference_start_frame = max(
                        int(inference_start_frame), int(manual_seed_max) + 1
                    )
                elif (
                    not is_point_tracking_model
                    and should_start_predictions_from_frame0(results_folder)
                ):
                    inference_start_frame = 0
                elif max_existing >= int(inference_start_frame):
                    inference_start_frame = int(max_existing) + 1
            except Exception as exc:
                logger.debug(
                    "Failed resolving prediction start frame from existing outputs: %s",
                    exc,
                    exc_info=True,
                )
        elif has_forced_start:
            logger.info(
                "Prediction restart forced from seed frame: %s",
                int(inference_start_frame),
            )
        return int(inference_start_frame), forced_end_frame, has_forced_end

    def ensure_cutie_restart_seed_available(
        self, model_name: Any, inference_start_frame: int
    ) -> bool:
        """Ensure CUTIE has a real seed at ``inference_start_frame - 1`` before restart."""
        win = self._window
        if not (
            win._is_cutie_tracking_model(model_name) and int(inference_start_frame) > 1
        ):
            return True
        restart_seed_frame = int(inference_start_frame) - 1
        if not win._has_cutie_seed_frame(restart_seed_frame):
            # Try to auto-materialize the seed from stored predictions.
            _ = win._materialize_prediction_seed(restart_seed_frame)
        if not win._has_cutie_seed_frame(restart_seed_frame):
            answer = QtWidgets.QMessageBox.question(
                self._parent_widget(),
                self._tr("Missing Restart Seed"),
                self._tr(
                    "To restart from frame {start}, CUTIE needs a seed at frame {seed}, "
                    "but only older seeds are available.\n\n"
                    "Do you want to jump to frame {seed} now, review/edit, save, and continue?"
                ).format(
                    start=int(inference_start_frame),
                    seed=int(restart_seed_frame),
                ),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.Yes,
            )
            if answer == QtWidgets.QMessageBox.Yes:
                try:
                    win._show_frame_on_canvas(int(restart_seed_frame))
                except Exception as exc:
                    logger.debug(
                        "Failed jumping to restart seed frame %s: %s",
                        restart_seed_frame,
                        exc,
                        exc_info=True,
                    )
                return False
        return True

    def resolve_legacy_video_end_frame(
        self,
        model_name: Any,
        model_weight: Any,
        inference_start_frame: int,
        to_frame: int,
        forced_end_frame: int | None,
        has_forced_end: bool,
    ) -> int:
        win = self._window
        if win.step_size < 0:
            end_frame = win.num_frames + win.step_size
        else:
            end_frame = (int(inference_start_frame) - 1) + to_frame * win.step_size
        if win._is_cutie_tracking_model(model_name):
            # CUTIE processes seed-defined segments sequentially inside a
            # single run. Run to video end by default so the tracking CSV is
            # produced only after full-video completion; explicit repair
            # actions may provide a tighter forced end.
            end_frame = win._resolve_cutie_end_frame_for_run(
                int(end_frame),
                int(win.num_frames),
                int(forced_end_frame) if has_forced_end else None,
            )
        if win._is_cotracker_model(model_name, model_weight) or win._is_tapnext_model(
            model_name, model_weight
        ):
            # Online point trackers can stream efficiently to the end.
            end_frame = win.num_frames - 1
        if end_frame >= win.num_frames:
            end_frame = win.num_frames - 1
        win._prediction_run_start_frame = int(inference_start_frame)
        if (
            win._is_cotracker_model(model_name, model_weight)
            or win._is_cowtracker_model(model_name, model_weight)
            or win._is_tapnext_model(model_name, model_weight)
        ):
            # For point trackers, continue launching chunks until prediction reaches
            # the true last frame.
            win._prediction_auto_continue_to_end = True
            win._prediction_target_end_frame = int(win.num_frames) - 1
        elif win._is_cutie_tracking_model(model_name):
            # CUTIE runs to the target end in a single worker run.
            win._prediction_auto_continue_to_end = False
            win._prediction_target_end_frame = int(end_frame)
        else:
            win._prediction_target_end_frame = int(end_frame)
        return int(end_frame)

    def build_legacy_video_prediction_worker(
        self,
        model_name: Any,
        model_weight: Any,
        inference_start_frame: int,
        end_frame: int,
        visual_prompts: dict,
        has_occlusion: bool,
    ) -> tuple[FlexibleWorker, int]:
        win = self._window
        inference_step = 1
        inference_end_frame = None
        inference_skip_existing = True
        if win._is_dino_kpseg_tracker_model(
            model_name, model_weight
        ) or win._is_dino_keypoint_model(model_name, model_weight):
            end_frame = win.num_frames - 1
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor.process_video,
                start_frame=int(inference_start_frame),
                end_frame=end_frame,
                step=1,
                pred_worker=None,
            )
            win.video_processor.set_pred_worker(win.pred_worker)
            win.pred_worker._kwargs["pred_worker"] = win.pred_worker
            return win.pred_worker, int(inference_start_frame)
        if win._is_body_part_seg_model(model_name, model_weight):
            end_frame = win.num_frames - 1
            win._prediction_target_end_frame = int(end_frame)
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor.process_video_frames,
                start_frame=int(inference_start_frame),
                end_frame=end_frame,
                step=max(1, int(win.step_size)),
                pred_worker=None,
            )
            win.video_processor.set_pred_worker(win.pred_worker)
            win.pred_worker._kwargs["pred_worker"] = win.pred_worker
            return win.pred_worker, int(inference_start_frame)
        if win._is_efficienttam_model(model_name, model_weight) or (
            not win._is_cutie_tracking_model(model_name)
            and win.sam2_manager.is_sam2_model(model_name, model_weight)
        ):
            frame_idx = max(int(inference_start_frame), 0)
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor,
                frame_idx=frame_idx,
            )
            return win.pred_worker, int(frame_idx)
        if not win._is_cutie_tracking_model(
            model_name
        ) and win.sam3_manager.is_sam3_model(model_name, model_weight):
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor,
            )
            return win.pred_worker, int(win.frame_number or 0)
        if win._is_dino_kpseg_model(model_name, model_weight):
            # Second-pass keypoint enrichment should update existing polygon-only
            # annotations instead of skipping already-labeled frames.
            try:
                if win.video_results_folder:
                    max_valid_frame = (
                        int(win.num_frames) - 1
                        if int(win.num_frames or 0) > 0
                        else None
                    )
                    existing_max = win._max_predicted_frame_index(
                        Path(win.video_results_folder),
                        max_valid_frame=max_valid_frame,
                    )
                    if int(existing_max) >= 0:
                        inference_start_frame = 0
                        inference_skip_existing = False
            except Exception as exc:
                logger.debug(
                    "Failed checking existing outputs for DinoKPSEG second-pass enrichment: %s",
                    exc,
                    exc_info=True,
                )
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor.run_inference,
                source=win.video_file,
                start_frame=int(inference_start_frame),
                end_frame=inference_end_frame,
                step=int(inference_step),
                skip_existing=bool(inference_skip_existing),
                save_pose_bbox=win._save_pose_bbox,
            )
            return win.pred_worker, int(inference_start_frame)
        if win._is_yolo_model(model_name, model_weight):
            win.pred_worker = FlexibleWorker(
                task_function=win.video_processor.run_inference,
                source=win.video_file,
                visual_prompts=visual_prompts if visual_prompts else None,
                start_frame=int(inference_start_frame),
                end_frame=inference_end_frame,
                step=int(inference_step),
                skip_existing=True,
                output_directory=(
                    Path(win.video_results_folder) if win.video_results_folder else None
                ),
                save_pose_bbox=win._save_pose_bbox,
            )
            return win.pred_worker, int(inference_start_frame)
        is_online_point_tracker = bool(
            win._is_cotracker_model(model_name, model_weight)
            or win._is_cowtracker_model(model_name, model_weight)
            or win._is_tapnext_model(model_name, model_weight)
        )
        win.pred_worker = FlexibleWorker(
            task_function=win.video_processor.process_video_frames,
            start_frame=int(inference_start_frame),
            end_frame=end_frame,
            step=win.step_size,
            is_cutie=not is_online_point_tracker,
            mem_every=win.step_size,
            point_tracking=is_online_point_tracker,
            has_occlusion=has_occlusion,
        )
        win.video_processor.set_pred_worker(win.pred_worker)
        return win.pred_worker, int(inference_start_frame)

    def predict_from_next_frame(self, to_frame: int = 60) -> None:
        win = self._window
        model_config, model_identifier, model_weight = win._resolve_model_identity()
        model_name = model_identifier or model_weight
        text_prompt = win._current_text_prompt()
        win._active_prediction_model_name = str(model_name or "")
        win._active_prediction_adapter_run = None
        win._skip_tracking_csv_overwrite_for_keypoint_round = bool(
            win._is_dino_keypoint_model(model_name, model_weight)
            or win._is_dino_kpseg_model(model_name, model_weight)
        )
        if win.pred_worker and win.stop_prediction_flag:
            win.stop_prediction()
            return

        ctx = win._build_prediction_context(
            model_config=model_config,
            model_identifier=model_name,
            model_weight=model_weight,
            text_prompt=text_prompt,
            to_frame=int(to_frame),
        )
        adapter = resolve_prediction_adapter(ctx)
        if adapter is not None:
            win._run_adapter_prediction(adapter, ctx, int(to_frame))
            return

        if len(win.canvas.shapes) <= 0 and win._requires_legacy_seed_shapes(
            model_config, model_name, model_weight, text_prompt
        ):
            QtWidgets.QMessageBox.about(
                self._parent_widget(),
                "No Shapes or Labeled Frames",
                "Please label this frame",
            )
            return

        if not win.video_file:
            return

        win._auto_save_dirty_canvas_before_prediction()
        win._prediction_stop_requested = False
        win._prediction_auto_continue_to_end = False
        win._prediction_target_end_frame = None
        win._prediction_chunk_to_frame = int(to_frame)
        win._prediction_run_start_frame = None

        ok, visual_prompts = win._prepare_legacy_video_processor(
            model_name, model_weight, text_prompt
        )
        if not ok:
            return

        if getattr(win, "seg_pred_thread", None) is not None:
            try:
                if win.seg_pred_thread.isRunning():
                    logger.warning(
                        "Prediction thread already running; stop it before starting a new run."
                    )
                    win.stop_prediction()
                    return
            except RuntimeError:
                win.seg_pred_thread = None

        has_occlusion = win.stepSizeWidget.occclusion_checkbox.isChecked()
        resolve_start = getattr(
            win,
            "_resolve_legacy_video_start_frame",
            self.resolve_legacy_video_start_frame,
        )
        inference_start_frame, forced_end_frame, has_forced_end = resolve_start(
            model_name, model_weight
        )
        if win.num_frames and int(inference_start_frame) >= int(win.num_frames):
            try:
                win.frame_number = int(win.num_frames) - 1
            except (AttributeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed clamping frame_number to last frame: %s",
                    exc,
                    exc_info=True,
                )
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Prediction Complete"),
                self._tr(
                    "All frames already have predictions. Delete or prune later "
                    "predictions if you want to rerun from an earlier frame."
                ),
            )
            return

        ensure_seed = getattr(
            win,
            "_ensure_cutie_restart_seed_available",
            self.ensure_cutie_restart_seed_available,
        )
        if not ensure_seed(model_name, inference_start_frame):
            return

        if not win._confirm_or_jump_on_ambiguous_keypoint_seeds(
            model_name, model_weight
        ):
            if isinstance(getattr(win, "seg_pred_thread", None), QtCore.QThread):
                try:
                    win.seg_pred_thread.deleteLater()
                except RuntimeError:
                    logger.debug(
                        "Prediction thread already deleted before cancel cleanup"
                    )
                win.seg_pred_thread = None
            return

        resolve_end = getattr(
            win,
            "_resolve_legacy_video_end_frame",
            self.resolve_legacy_video_end_frame,
        )
        end_frame = resolve_end(
            model_name,
            model_weight,
            inference_start_frame,
            int(to_frame),
            forced_end_frame,
            has_forced_end,
        )
        build_worker = getattr(
            win,
            "_build_legacy_video_prediction_worker",
            self.build_legacy_video_prediction_worker,
        )
        pred_worker, watch_start_frame = build_worker(
            model_name,
            model_weight,
            inference_start_frame,
            end_frame,
            visual_prompts,
            has_occlusion,
        )
        win._launch_prediction_worker(
            pred_worker,
            watch_start_frame=int(watch_start_frame),
            is_video=True,
            use_annotation_store_session=True,
            connect_tracking_signals=True,
        )

    def lost_tracking_instance(
        self,
        message: Any,
        *,
        parse_message_fn: Any,
        is_cutie_missing_fn: Any,
    ) -> None:
        win = self._window
        if message is None:
            return
        message, stalled_frame = parse_message_fn(
            message,
            fallback_frame=int(getattr(win, "frame_number", 0) or 0),
        )
        if is_cutie_missing_fn(message):
            try:
                mark_missing = getattr(win, "_mark_missing_instance_frame", None)
                if callable(mark_missing):
                    mark_missing(int(stalled_frame))
            except Exception:
                logger.debug(
                    "Failed to add missing-instance slider mark at frame %s.",
                    stalled_frame,
                    exc_info=True,
                )
            if win._is_cutie_tracking_model():
                if bool(getattr(win, "automatic_pause_enabled", False)):
                    try:
                        win._pending_prediction_restart_frame = None
                        win._pending_prediction_pause_frame = int(stalled_frame)
                    except (AttributeError, TypeError, ValueError) as exc:
                        logger.debug(
                            "Failed recording pending prediction pause frame %s: %s",
                            stalled_frame,
                            exc,
                            exc_info=True,
                        )
                    QtWidgets.QMessageBox.information(
                        self._parent_widget(),
                        "Prediction paused",
                        (
                            f"{message}\n\n"
                            f"Prediction paused at frame {stalled_frame} so you can "
                            "correct the missing instance(s) before continuing."
                        ),
                    )
                else:
                    logger.info(
                        "CUTIE missing-instance stop reported at frame %s while automatic pause is disabled; leaving occlusion handling unchanged.",
                        stalled_frame,
                    )
            else:
                QtWidgets.QMessageBox.information(
                    self._parent_widget(), "Stop early", message
                )
        step_widget = getattr(win, "stepSizeWidget", None)
        if step_widget is not None and hasattr(step_widget, "predict_button"):
            step_widget.predict_button.setText("Pred")
            step_widget.predict_button.setStyleSheet(
                "background-color: green; color: white;"
            )
            step_widget.predict_button.setEnabled(True)
        win.stop_prediction_flag = False

    def handle_prediction_preview(self, payload: Any) -> None:
        """Handle non-terminal prediction updates from the worker thread."""
        win = self._window
        if not isinstance(payload, dict):
            return
        if str(payload.get("event") or "").strip().lower() != "missing_instance":
            return
        frame = payload.get("frame", getattr(win, "frame_number", 0))
        try:
            frame_idx = int(frame)
        except Exception:
            return
        mark_missing = getattr(win, "_mark_missing_instance_frame", None)
        if callable(mark_missing):
            try:
                mark_missing(frame_idx)
            except Exception:
                logger.debug(
                    "Failed to add missing-instance slider mark from preview payload.",
                    exc_info=True,
                )

    def predict_is_ready(
        self, message: Any, *, is_cutie_missing_fn: Any = None
    ) -> None:
        win = self._window
        pending_restart_frame = getattr(win, "_pending_prediction_restart_frame", None)
        pending_pause_frame = getattr(win, "_pending_prediction_pause_frame", None)
        active_adapter_run = getattr(win, "_active_prediction_adapter_run", None)
        win._active_prediction_adapter_run = None
        queue_point_tracker_restart = False
        step_widget = getattr(win, "stepSizeWidget", None)
        if step_widget is not None and hasattr(step_widget, "predict_button"):
            step_widget.predict_button.setText("Pred")
            step_widget.predict_button.setStyleSheet(
                "background-color: green; color: white;"
            )
            step_widget.predict_button.setEnabled(True)
        win.stop_prediction_flag = False
        try:
            if isinstance(message, Exception):
                try:
                    logger.exception("Prediction worker failed", exc_info=message)
                    if active_adapter_run is not None:
                        _, _, active_plan = active_adapter_run
                        if active_plan.is_video:
                            self._finalize_progress(active_plan.failure_message)
                    else:
                        self._finalize_progress("Prediction failed.")
                    QtWidgets.QMessageBox.warning(
                        self._parent_widget(),
                        "Prediction failed",
                        f"Prediction failed with error:\n{message}",
                    )
                finally:
                    win._prediction_stop_requested = False
                    win._skip_tracking_csv_overwrite_for_keypoint_round = False
                return

            message_text = ""
            stop_from_message = False
            if isinstance(message, tuple):
                if message:
                    message_text = str(message[0])
                if len(message) > 1 and isinstance(message[1], bool):
                    stop_from_message = message[1]
            elif message is not None:
                message_text = str(message)

            if message_text.startswith("Stopped") or (
                callable(is_cutie_missing_fn) and is_cutie_missing_fn(message_text)
            ):
                stop_from_message = True

            if active_adapter_run is not None:
                active_adapter, active_ctx, active_plan = active_adapter_run
                was_stopped = bool(
                    getattr(win, "_prediction_stop_requested", False)
                    or stop_from_message
                )
                try:
                    if active_plan.is_video:
                        if active_plan.clear_caches_on_finish:
                            clear_caches = getattr(
                                win, "_clear_frame_annotation_caches", None
                            )
                            if callable(clear_caches):
                                try:
                                    clear_caches()
                                except Exception:
                                    logger.debug(
                                        "Failed to clear frame annotation caches after prediction.",
                                        exc_info=True,
                                    )
                        self._win_method(
                            "reset_predict_button", self.reset_predict_button
                        )()
                        self._finalize_progress(active_plan.finalize_message)
                        if active_plan.reload_canvas_on_finish:
                            reload_frame = getattr(win, "frame_number", None)
                            if reload_frame is None:
                                reload_frame = (
                                    getattr(win, "_prediction_run_start_frame", 0) or 0
                                )
                            try:
                                win._show_frame_on_canvas(max(0, int(reload_frame)))
                            except Exception:
                                logger.debug(
                                    "Failed to reload current frame onto canvas after prediction.",
                                    exc_info=True,
                                )
                        try:
                            active_adapter.on_completed(
                                active_ctx,
                                active_plan,
                                message,
                                stopped=was_stopped,
                            )
                        except Exception as callback_exc:
                            logger.exception(
                                "Prediction adapter on_completed hook failed."
                            )
                            QtWidgets.QMessageBox.warning(
                                self._parent_widget(),
                                "Prediction post-processing failed",
                                f"Prediction completed, but post-processing failed:\n{callback_exc}",
                            )
                    else:
                        try:
                            active_adapter.on_completed(
                                active_ctx,
                                active_plan,
                                message,
                                stopped=was_stopped,
                            )
                        except Exception as callback_exc:
                            logger.exception(
                                "Prediction adapter on_completed hook failed."
                            )
                            QtWidgets.QMessageBox.warning(
                                self._parent_widget(),
                                "Prediction post-processing failed",
                                f"Prediction completed, but applying results failed:\n{callback_exc}",
                            )
                        self._win_method(
                            "reset_predict_button", self.reset_predict_button
                        )()
                finally:
                    win._prediction_stop_requested = False
                    win._skip_tracking_csv_overwrite_for_keypoint_round = False
                return

            if message_text and "last frame" in message_text:
                stop_from_message = True
                QtWidgets.QMessageBox.information(
                    self._parent_widget(), "Stop early", message_text
                )
            if getattr(win, "_prediction_stop_requested", False) or stop_from_message:
                logger.info(
                    "Prediction stopped early; skipping tracking CSV conversion."
                )
            else:
                if getattr(win, "video_loader", None) is not None:
                    max_predicted = -1
                    try:
                        if win.video_results_folder:
                            max_valid_frame = (
                                int(win.num_frames) - 1
                                if int(win.num_frames or 0) > 0
                                else None
                            )
                            max_predicted = win._max_predicted_frame_index(
                                Path(win.video_results_folder),
                                max_valid_frame=max_valid_frame,
                            )
                    except Exception:
                        max_predicted = -1
                    expected_end_frame = int(
                        getattr(win, "_prediction_target_end_frame", -1)
                    )
                    if expected_end_frame < 0:
                        expected_end_frame = int(win.num_frames or 0) - 1
                    logger.info(
                        "Predicted frames available: max_frame=%s of end_frame=%s",
                        int(max_predicted),
                        int(expected_end_frame),
                    )
                    auto_continue_to_end = bool(
                        getattr(win, "_prediction_auto_continue_to_end", False)
                    )
                    run_start_frame = int(
                        getattr(win, "_prediction_run_start_frame", -1)
                    )
                    if (
                        expected_end_frame >= 0
                        and int(max_predicted) >= int(expected_end_frame)
                        and int(max_predicted) >= 0
                    ):
                        skip_csv = bool(
                            getattr(
                                win,
                                "_skip_tracking_csv_overwrite_for_keypoint_round",
                                False,
                            )
                        )
                        if skip_csv:
                            logger.info(
                                "Keypoint round completed; refreshing tracking CSV only (skip tracked CSV write)."
                            )
                            win.convert_json_to_tracked_csv(
                                include_tracked_output=False,
                                force_rewrite_tracking_csv=True,
                            )
                        else:
                            win.convert_json_to_tracked_csv()
                    else:
                        if (
                            auto_continue_to_end
                            and expected_end_frame >= 0
                            and int(max_predicted) >= 0
                            and int(max_predicted) < int(expected_end_frame)
                        ):
                            # Keep advancing point-tracker inference in chunks
                            # until the true end frame is reached.
                            if (
                                run_start_frame >= 0
                                and int(max_predicted) < run_start_frame
                            ):
                                logger.warning(
                                    "Prediction made no forward progress (max=%d, start=%d); stopping auto-continue.",
                                    int(max_predicted),
                                    int(run_start_frame),
                                )
                            else:
                                try:
                                    win.frame_number = int(max_predicted)
                                except (AttributeError, TypeError, ValueError) as exc:
                                    logger.debug(
                                        "Failed advancing frame_number to %s for point-tracker continuation: %s",
                                        max_predicted,
                                        exc,
                                        exc_info=True,
                                    )
                                queue_point_tracker_restart = True
                        logger.info("Prediction has not reached target end frame yet.")
        except RuntimeError as e:
            logger.warning("RuntimeError occurred during predict_is_ready: %s", e)
        self._win_method("reset_predict_button", self.reset_predict_button)()
        self._finalize_progress("Manual prediction worker finished.")
        if queue_point_tracker_restart and not getattr(
            win, "_prediction_stop_requested", False
        ):
            chunk_to_frame = int(getattr(win, "_prediction_chunk_to_frame", 60))
            safe_single_shot(
                win,
                0,
                lambda: self._win_method(
                    "predict_from_next_frame", self.predict_from_next_frame
                )(to_frame=chunk_to_frame),
            )
            win._prediction_stop_requested = False
            return
        if pending_pause_frame is not None:
            try:
                win._pending_prediction_pause_frame = None
            except AttributeError as exc:
                logger.debug(
                    "Failed clearing pending prediction pause frame: %s",
                    exc,
                    exc_info=True,
                )
            if win._is_cutie_tracking_model() and bool(
                getattr(win, "automatic_pause_enabled", False)
            ):
                win._show_frame_on_canvas(int(pending_pause_frame))
        if pending_restart_frame is not None:
            try:
                win._pending_prediction_restart_frame = None
            except AttributeError as exc:
                logger.debug(
                    "Failed clearing pending prediction restart frame: %s",
                    exc,
                    exc_info=True,
                )
            should_restart = (
                (not getattr(win, "_prediction_stop_requested", False))
                and win.stop_prediction_flag is False
                and win._is_cutie_tracking_model()
            )
            if should_restart:
                if win._materialize_prediction_seed(int(pending_restart_frame)):
                    try:
                        win.frame_number = int(pending_restart_frame)
                    except (AttributeError, TypeError, ValueError) as exc:
                        logger.debug(
                            "Failed setting frame_number to pending restart frame %s: %s",
                            pending_restart_frame,
                            exc,
                            exc_info=True,
                        )
                    safe_single_shot(
                        win,
                        0,
                        lambda: self._win_method(
                            "predict_from_next_frame", self.predict_from_next_frame
                        )(to_frame=60),
                    )
                else:
                    QtWidgets.QMessageBox.warning(
                        self._parent_widget(),
                        self._tr("Restart Failed"),
                        self._tr(
                            "Could not save a seed at frame {frame}. "
                            "Please save that frame manually, then run prediction again."
                        ).format(frame=int(pending_restart_frame)),
                    )
        win._prediction_stop_requested = False
        win._skip_tracking_csv_overwrite_for_keypoint_round = False

    def reset_predict_button(self) -> None:
        step_widget = getattr(self._window, "stepSizeWidget", None)
        if step_widget is not None and hasattr(step_widget, "predict_button"):
            step_widget.predict_button.setText("Pred")
            step_widget.predict_button.setStyleSheet(
                "background-color: green; color: white;"
            )
