"""Controller for prediction stop/finalization, progress bar syncing, and output folder watching."""

from __future__ import annotations

import os
import os.path as osp
from pathlib import Path
import re
import time
from typing import Any

from qtpy import QtCore

from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.widgets.video_slider import VideoSliderMark
from annolid.infrastructure import AnnotationStore
from annolid.utils.logger import logger

__all__ = ["PredictionFolderMonitorController"]


class PredictionFolderMonitorController:
    """Coordinate prediction stop lifecycle, progress bar updates, and folder/NDJSON polling."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _parent_qobject(self) -> QtCore.QObject | None:
        return self._window if isinstance(self._window, QtCore.QObject) else None

    def _is_window_alive(self) -> bool:
        win = self._window
        if win is None:
            return False
        if isinstance(win, QtCore.QObject):
            try:
                win.objectName()
            except RuntimeError:
                return False
        return True

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _dispatch_to_gui_thread(self, callback: Any) -> bool:
        dispatch = getattr(self._window, "_dispatch_to_gui_thread", None)
        if callable(dispatch):
            return bool(dispatch(callback))
        return False

    def stop_prediction(self) -> None:
        win = self._window
        worker = getattr(win, "pred_worker", None)
        thread = getattr(win, "seg_pred_thread", None)

        win._prediction_stop_requested = True
        win.stop_prediction_flag = False
        try:
            win.stepSizeWidget.predict_button.setText("Stopping...")
            win.stepSizeWidget.predict_button.setStyleSheet(
                "background-color: orange; color: white;"
            )
            win.stepSizeWidget.predict_button.setEnabled(False)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed updating predict button state while stopping prediction",
                exc_info=True,
            )

        if worker is None:
            self._win_method(
                "_finalize_prediction_progress", self.finalize_prediction_progress
            )("Stop requested (no worker).")
            return

        try:
            if hasattr(worker, "request_stop"):
                worker.request_stop()
            else:
                worker.stop_signal.emit()
        except Exception:
            logger.debug("Failed to signal prediction worker stop.", exc_info=True)

        try:
            if thread is not None and hasattr(thread, "requestInterruption"):
                thread.requestInterruption()
        except (RuntimeError, AttributeError):
            logger.debug(
                "Failed requesting interruption on prediction thread", exc_info=True
            )

        try:
            if thread is not None:
                thread.quit()
        except (RuntimeError, AttributeError):
            logger.debug("Failed calling quit() on prediction thread", exc_info=True)

        win._force_stop_attempts = 0
        win._force_stop_thread_ref = thread
        safe_single_shot(
            win,
            8000,
            self._win_method(
                "_force_stop_prediction_thread", self.force_stop_prediction_thread
            ),
        )
        logger.info("Prediction stop requested.")

    def force_stop_prediction_thread(self) -> None:
        """Last-resort termination for stuck prediction threads."""
        if not self._is_window_alive():
            return
        win = self._window
        thread = getattr(win, "seg_pred_thread", None)
        if getattr(win, "_force_stop_thread_ref", None) is not thread:
            return
        worker = getattr(win, "pred_worker", None)
        if thread is None or not isinstance(thread, QtCore.QThread):
            return
        try:
            if not thread.isRunning():
                return
        except RuntimeError:
            return

        force_stop_cb = self._win_method(
            "_force_stop_prediction_thread", self.force_stop_prediction_thread
        )
        attempts = int(getattr(win, "_force_stop_attempts", 0))
        worker_stop_event = getattr(worker, "stop_event", None)
        worker_requested_stop = (
            bool(getattr(worker, "is_stopped", lambda: False)())
            if worker is not None
            else False
        )
        if attempts < 3 and (
            getattr(win, "_prediction_stop_requested", False)
            or worker_requested_stop
            or (worker_stop_event is not None and worker_stop_event.is_set())
        ):
            win._force_stop_attempts = attempts + 1
            logger.warning(
                "Prediction thread is still stopping cooperatively; waiting longer before terminate (%s/3).",
                win._force_stop_attempts,
            )
            safe_single_shot(win, 5000, force_stop_cb)
            return

        allows_force_terminate = True
        if worker is not None:
            policy = getattr(worker, "allows_force_terminate", None)
            if callable(policy):
                try:
                    allows_force_terminate = bool(policy())
                except Exception:
                    logger.debug(
                        "Failed to query prediction worker termination policy.",
                        exc_info=True,
                    )
        if not allows_force_terminate:
            win._force_stop_attempts = attempts + 1
            logger.warning(
                "Prediction worker is not safe to terminate; continuing cooperative stop wait (%s).",
                win._force_stop_attempts,
            )
            safe_single_shot(win, 5000, force_stop_cb)
            return

        logger.warning(
            "Prediction thread did not stop in time; terminating as a last resort."
        )
        try:
            thread.terminate()
            thread.wait(2000)
        except Exception:
            logger.debug("Failed to terminate prediction thread.", exc_info=True)
        try:
            if worker is not None:
                worker.deleteLater()
        except (RuntimeError, AttributeError):
            logger.debug(
                "Failed scheduling deletion for force-stopped prediction worker",
                exc_info=True,
            )
        try:
            thread.deleteLater()
        except (RuntimeError, AttributeError):
            logger.debug(
                "Failed scheduling deletion for force-stopped prediction thread",
                exc_info=True,
            )
        win.pred_worker = None
        win.seg_pred_thread = None
        win._force_stop_thread_ref = None
        win._force_stop_attempts = 0
        self._win_method(
            "_finalize_prediction_progress", self.finalize_prediction_progress
        )("Prediction force-stopped.")

    def cleanup_prediction_worker(self) -> None:
        """Clear references once the prediction thread has fully finished."""
        if not self._is_window_alive():
            return
        win = self._window
        try:
            thread = getattr(win, "seg_pred_thread", None)
            if isinstance(thread, QtCore.QThread) and thread.isRunning():
                return
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed checking prediction thread running state during cleanup",
                exc_info=True,
            )
        win.pred_worker = None
        win.seg_pred_thread = None
        win._force_stop_thread_ref = None
        win._force_stop_attempts = 0

    def initialize_progress_bar(self, *, owner: str = "prediction") -> None:
        """Initialize progress state without rendering a status-bar widget."""
        win = self._window
        win._progress_bar_owner = str(owner or "prediction")
        if not hasattr(win, "progress_bar"):
            return
        win.progress_bar.setValue(0)
        win.progress_bar.setVisible(False)

    def hide_progress_bar(self) -> None:
        win = self._window
        if not hasattr(win, "progress_bar"):
            return
        try:
            status_bar_fn = getattr(win, "statusBar", None)
            status_bar = status_bar_fn() if callable(status_bar_fn) else None
            if status_bar is not None and win.progress_bar.parent() is status_bar:
                status_bar.removeWidget(win.progress_bar)
            win.progress_bar.setVisible(False)
            win.progress_bar.setValue(0)
        except Exception:
            logger.debug("Failed to hide progress bar.", exc_info=True)

    def csv_worker_progress_proxy(self, progress: Any) -> None:
        """Route worker progress updates through thread-safe signal emission."""
        worker = getattr(self._window, "csv_worker", None)
        if worker is not None:
            try:
                worker.report_progress(progress)
            except RuntimeError:
                logger.debug(
                    "CSV progress update skipped (worker deleted).",
                    exc_info=True,
                )

    def update_progress_bar(self, progress: Any) -> None:
        """Update the progress bar's value."""
        progress_bar = getattr(self._window, "progress_bar", None)
        if progress_bar is not None:
            progress_bar.setValue(progress)

    def sync_prediction_progress_frame(self, frame_number: int) -> None:
        """Move playback/frame state to progress frame regardless of timeline dock visibility."""
        win = self._window
        if getattr(win, "num_frames", None) is None:
            return
        frame = int(frame_number)
        if frame < 0 or frame >= int(win.num_frames):
            return

        try:
            set_frame = getattr(win, "set_frame_number", None)
            if getattr(win, "frame_number", None) != frame and callable(set_frame):
                set_frame(frame)
        except Exception:
            logger.debug("Failed to set frame number from prediction progress.")

        seekbar = getattr(win, "seekbar", None)
        if seekbar is None:
            return
        try:
            blocker = QtCore.QSignalBlocker(seekbar)
            seekbar.setValue(frame)
            del blocker
        except Exception:
            try:
                seekbar.setValue(frame)
            except Exception:
                logger.debug("Failed to move seekbar from prediction progress.")

    def finalize_prediction_progress(self, message: str = "") -> None:
        if not self._is_window_alive():
            return
        win = self._window
        finalize_cb = self._win_method(
            "_finalize_prediction_progress", self.finalize_prediction_progress
        )
        if self._dispatch_to_gui_thread(
            lambda msg=str(message or ""): finalize_cb(msg)
        ):
            logger.debug("Queued prediction finalization to GUI thread.")
            return
        logger.info(f"Prediction finalization: {message}")
        prediction_folder = None
        try:
            prediction_folder = getattr(win, "video_results_folder", None)
        except Exception:
            prediction_folder = None
        if getattr(win, "_progress_bar_owner", None) in (
            None,
            "prediction",
        ) and hasattr(win, "progress_bar"):
            self._win_method("_hide_progress_bar", self.hide_progress_bar)()
            win._progress_bar_owner = None
        self._win_method(
            "_stop_prediction_folder_watcher", self.stop_prediction_folder_watcher
        )()
        seekbar = getattr(win, "seekbar", None)
        if seekbar:
            seekbar.removeMarksByType("predicted")
            seekbar.removeMarksByType("predicted_existing")
            clear_mark = getattr(win, "_clear_prediction_progress_mark", None)
            if callable(clear_mark):
                clear_mark()
            win._prediction_marks_signature = None
            if prediction_folder:
                try:
                    self._win_method(
                        "_scan_prediction_folder", self.scan_prediction_folder
                    )(str(prediction_folder))
                except Exception:
                    logger.debug(
                        "Failed to rebuild completed prediction marks.",
                        exc_info=True,
                    )

        step_widget = getattr(win, "stepSizeWidget", None)
        if step_widget is not None and hasattr(step_widget, "predict_button"):
            step_widget.predict_button.setText("Pred")
            step_widget.predict_button.setStyleSheet(
                "background-color: green; color: white;"
            )
            step_widget.predict_button.setEnabled(True)
        win.stop_prediction_flag = False

    def setup_prediction_folder_watcher(
        self, folder_path_to_watch: Any, *, start_frame: int | None = None
    ) -> None:
        win = self._window
        setup_cb = self._win_method(
            "_setup_prediction_folder_watcher", self.setup_prediction_folder_watcher
        )
        if self._dispatch_to_gui_thread(
            lambda path=str(folder_path_to_watch), frame=start_frame: setup_cb(
                path,
                start_frame=frame,
            )
        ):
            logger.debug("Queued prediction watcher setup to GUI thread.")
            return
        if getattr(win, "prediction_progress_watcher", None) is None:
            win.prediction_progress_watcher = QtCore.QTimer(self._parent_qobject())
            win.prediction_progress_watcher.timeout.connect(
                self._win_method(
                    "_handle_prediction_folder_change",
                    self.handle_prediction_folder_change,
                )
            )

        if osp.isdir(folder_path_to_watch):
            set_active = getattr(win, "_set_prediction_session_active", None)
            if callable(set_active):
                set_active(True)
            else:
                win._prediction_session_active = True
            win._prediction_marks_signature = None
            win.prediction_progress_folder = folder_path_to_watch
            win.prediction_start_timestamp = time.time()
            if start_frame is None:
                frame_num = getattr(win, "frame_number", None)
                start_frame = int(frame_num) if frame_num is not None else 0
            win._prediction_start_frame = max(0, int(start_frame))
            win._prediction_existing_store_frames = set()
            win._prediction_existing_json_frames = set()
            path = Path(folder_path_to_watch)
            prefixed_pattern = re.compile(r"_(\d{9,})\.json$")
            bare_pattern = re.compile(r"^(\d{9,})\.json$")
            try:
                for f_name in os.listdir(path):
                    if not f_name.endswith(".json"):
                        continue
                    match = None
                    if path.name in f_name:
                        match = prefixed_pattern.search(f_name)
                    if match is None:
                        match = bare_pattern.match(f_name)
                    if match:
                        try:
                            frame_num = int(float(match.group(1)))
                            win._prediction_existing_json_frames.add(frame_num)
                        except (ValueError, IndexError):
                            continue
            except OSError as exc:
                logger.debug(
                    "Failed to read existing prediction JSONs in %s: %s",
                    path,
                    exc,
                )
            try:
                store = AnnotationStore.for_frame_path(
                    path / f"{path.name}_000000000.json"
                )
                if store.store_path.exists():
                    win._prediction_existing_store_frames = set(
                        store.iter_frame_numbers_fast()
                    )
                win._prediction_store_path = store.store_path
                try:
                    win._prediction_store_baseline_size = int(
                        store.store_path.stat().st_size
                    )
                except OSError:
                    win._prediction_store_baseline_size = 0
                win._prediction_appended_frames = set()
            except Exception:
                win._prediction_existing_store_frames = set()
                win._prediction_store_path = None
                win._prediction_store_baseline_size = 0
                win._prediction_appended_frames = set()
            existing_for_display = set(win._prediction_existing_json_frames)
            existing_for_display.update(win._prediction_existing_store_frames)
            to_intervals = getattr(win, "_frames_to_intervals", None)
            win._prediction_existing_frame_intervals = (
                to_intervals(existing_for_display) if callable(to_intervals) else []
            )
            win.prediction_progress_watcher.start(1000)
            logger.info(
                f"Prediction progress watcher started for: {folder_path_to_watch}"
            )
            self._win_method("_scan_prediction_folder", self.scan_prediction_folder)(
                folder_path_to_watch
            )
        else:
            logger.warning(f"Cannot watch non-existent folder: {folder_path_to_watch}")

    def scan_prediction_store_updates(self) -> set[int]:
        """Return frame indices appended to the annotation store since watcher start."""
        win = self._window
        existing: set[int] = set(
            int(frame)
            for frame in getattr(win, "_prediction_appended_frames", set()) or set()
        )
        store_path = getattr(win, "_prediction_store_path", None)
        if not store_path:
            return existing
        path = Path(store_path)
        if not path.exists():
            return existing

        baseline_size = int(getattr(win, "_prediction_store_baseline_size", 0) or 0)
        try:
            current_size = int(path.stat().st_size)
        except OSError:
            return existing
        if current_size < baseline_size or baseline_size < 0:
            baseline_size = 0
            existing.clear()
        elif current_size == baseline_size:
            return existing

        new_offset = baseline_size
        try:
            with path.open("rb") as fh:
                fh.seek(baseline_size)
                while True:
                    line_start = int(fh.tell())
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    if not raw_line.endswith(b"\n"):
                        new_offset = line_start
                        break
                    new_offset = int(fh.tell())
                    frame_num = AnnotationStore._frame_number_from_raw_bytes(raw_line)
                    if frame_num is not None:
                        existing.add(int(frame_num))
        except OSError:
            return existing

        win._prediction_store_baseline_size = int(new_offset)
        win._prediction_appended_frames = set(existing)
        return existing

    def scan_prediction_folder(self, folder_path: Any) -> None:
        win = self._window
        if not getattr(win, "seekbar", None):
            return
        clear_mark = getattr(win, "_clear_prediction_progress_mark", None)
        if (
            not getattr(win, "video_loader", None)
            or getattr(win, "num_frames", None) is None
            or win.num_frames == 0
        ):
            if callable(clear_mark):
                clear_mark()
            return
        for refresh_name in (
            "_refresh_manual_seed_slider_marks",
            "_refresh_negative_frame_slider_marks",
            "_refresh_missing_instance_slider_marks_from_tracking_stats",
        ):
            refresh_fn = getattr(win, refresh_name, None)
            if callable(refresh_fn):
                refresh_fn(folder_path)

        try:
            path = Path(folder_path)
            prefixed_pattern = re.compile(r"_(\d{9,})\.json$")
            bare_pattern = re.compile(r"^(\d{9,})\.json$")
            is_active_fn = getattr(win, "_prediction_session_is_active", None)
            prediction_active = (
                bool(is_active_fn())
                if callable(is_active_fn)
                else bool(getattr(win, "_prediction_session_active", False))
            )
            if not prediction_active and callable(clear_mark):
                clear_mark()

            json_frame_nums_set: set[int] = set()
            for f_name in os.listdir(path):
                if not f_name.endswith(".json"):
                    continue
                match = None
                if path.name in f_name:
                    match = prefixed_pattern.search(f_name)
                if match is None:
                    match = bare_pattern.match(f_name)
                if match is None:
                    continue
                try:
                    frame_num = int(float(match.group(1)))
                    json_frame_nums_set.add(frame_num)
                except (ValueError, IndexError):
                    continue

            store_frame_nums_set: set[int] = set()
            appended_store_frames: set[int] = set()
            if prediction_active:
                appended_store_frames.update(
                    self._win_method(
                        "_scan_prediction_store_updates",
                        self.scan_prediction_store_updates,
                    )()
                )
                store_frame_nums_set.update(appended_store_frames)
            else:
                try:
                    store = AnnotationStore.for_frame_path(
                        path / f"{path.name}_000000000.json"
                    )
                    if store.store_path.exists():
                        for frame in store.iter_frame_numbers_fast():
                            try:
                                store_frame_nums_set.add(int(frame))
                            except (TypeError, ValueError):
                                continue
                except Exception:
                    logger.debug(
                        "Failed to read annotation store frames for slider marks.",
                        exc_info=True,
                    )

            if prediction_active:
                baseline_json_frames = {
                    int(frame)
                    for frame in getattr(win, "_prediction_existing_json_frames", set())
                }
                current_frame_set = set(json_frame_nums_set - baseline_json_frames)
                current_frame_set.update(appended_store_frames)
            else:
                current_frame_set = set(json_frame_nums_set)
                current_frame_set.update(store_frame_nums_set)

            if prediction_active:
                existing_frame_nums = list(
                    getattr(win, "_prediction_existing_frame_intervals", [])
                )
                all_frame_nums = sorted(current_frame_set)
            else:
                existing_frame_nums = []
                all_frame_nums = sorted(current_frame_set)

            frames_to_mark = list(all_frame_nums)
            existing_frames_to_mark = list(existing_frame_nums)

            render_sections = getattr(win, "_render_prediction_sections", None)
            if callable(render_sections):
                render_sections(
                    existing_frames=existing_frames_to_mark,
                    predicted_frames=frames_to_mark,
                )

            update_bar = self._win_method(
                "_update_progress_bar", self.update_progress_bar
            )
            if not current_frame_set:
                start_frame_val = getattr(win, "_prediction_start_frame", None)
                if prediction_active and start_frame_val is not None:
                    start_frame = start_frame_val
                    if 0 <= start_frame < win.num_frames:
                        if callable(clear_mark):
                            clear_mark()
                        progress_mark = VideoSliderMark(
                            mark_type="prediction_progress", val=start_frame
                        )
                        win.seekbar.addMark(progress_mark)
                        win._prediction_progress_mark = progress_mark
                        update_bar(0)
                elif callable(clear_mark):
                    clear_mark()
                return

            latest_completed_frames = sorted(current_frame_set)
            progress_frame: int | None = None
            if prediction_active:
                run_completed_frames = sorted(all_frame_nums)
                if run_completed_frames:
                    progress_frame = int(run_completed_frames[-1])
                else:
                    appended_frames = sorted(
                        int(frame)
                        for frame in getattr(win, "_prediction_appended_frames", set())
                        if frame is not None
                    )
                    if appended_frames:
                        progress_frame = int(appended_frames[-1])
                    else:
                        update_bar(0)
                        start_frame_val = getattr(win, "_prediction_start_frame", None)
                        if start_frame_val is not None:
                            start_frame = int(start_frame_val)
                            if 0 <= start_frame < win.num_frames:
                                if callable(clear_mark):
                                    clear_mark()
                                progress_mark = VideoSliderMark(
                                    mark_type="prediction_progress", val=start_frame
                                )
                                win.seekbar.addMark(progress_mark)
                                win._prediction_progress_mark = progress_mark
                        elif callable(clear_mark):
                            clear_mark()
                        return
            elif latest_completed_frames:
                progress_frame = int(latest_completed_frames[-1])

            if progress_frame is None:
                if callable(clear_mark):
                    clear_mark()
                return

            if prediction_active:
                win.last_known_predicted_frame = int(progress_frame)
            else:
                prev_known = int(getattr(win, "last_known_predicted_frame", -1))
                win.last_known_predicted_frame = max(prev_known, int(progress_frame))

            if win.num_frames > 0:
                progress = int((win.last_known_predicted_frame / win.num_frames) * 100)
                update_bar(progress)

            if prediction_active and 0 <= int(progress_frame) < win.num_frames:
                if callable(clear_mark):
                    clear_mark()
                progress_mark = VideoSliderMark(
                    mark_type="prediction_progress", val=int(progress_frame)
                )
                win.seekbar.addMark(progress_mark)
                win._prediction_progress_mark = progress_mark
                if bool(getattr(win, "_follow_prediction_progress", False)):
                    self._win_method(
                        "_sync_prediction_progress_frame",
                        self.sync_prediction_progress_frame,
                    )(int(progress_frame))
            elif callable(clear_mark):
                clear_mark()

        except Exception as e:
            logger.error(
                f"Error scanning prediction folder for slider marks: {e}", exc_info=True
            )

    def handle_prediction_folder_change(self) -> None:
        if not self._is_window_alive():
            return
        win = self._window
        path = getattr(win, "video_results_folder", None)
        if path:
            is_active_fn = getattr(win, "_prediction_session_is_active", None)
            is_active = (
                bool(is_active_fn())
                if callable(is_active_fn)
                else bool(getattr(win, "_prediction_session_active", False))
            )
            if not is_active:
                clear_mark = getattr(win, "_clear_prediction_progress_mark", None)
                if callable(clear_mark):
                    clear_mark()
                watcher = getattr(win, "prediction_progress_watcher", None)
                if watcher and watcher.isActive():
                    watcher.stop()
                return
            logger.debug(f"Scanning prediction folder: {path}.")
            self._win_method("_scan_prediction_folder", self.scan_prediction_folder)(
                str(path)
            )

    def stop_prediction_folder_watcher(self) -> None:
        win = self._window
        stop_cb = self._win_method(
            "_stop_prediction_folder_watcher", self.stop_prediction_folder_watcher
        )
        if self._dispatch_to_gui_thread(stop_cb):
            logger.debug("Queued prediction watcher stop to GUI thread.")
            return
        set_active = getattr(win, "_set_prediction_session_active", None)
        if callable(set_active):
            set_active(False)
        else:
            win._prediction_session_active = False
        watcher = getattr(win, "prediction_progress_watcher", None)
        if watcher:
            watcher.stop()
            logger.info("Prediction progress watcher stopped.")
        win.prediction_progress_folder = None
        win.last_known_predicted_frame = -1
        win.prediction_start_timestamp = 0.0
        win._prediction_start_frame = None
        win._prediction_existing_store_frames = set()
        win._prediction_existing_json_frames = set()
        win._prediction_store_path = None
        win._prediction_store_baseline_size = 0
        win._prediction_appended_frames = set()
        win._prediction_marks_signature = None
        clear_mark = getattr(win, "_clear_prediction_progress_mark", None)
        if callable(clear_mark):
            clear_mark()
