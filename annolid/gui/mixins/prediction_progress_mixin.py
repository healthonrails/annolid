from __future__ import annotations

import json
import os
import os.path as osp
import re
import time
from pathlib import Path

from qtpy import QtCore

from annolid.gui.widgets.video_slider import VideoSliderMark
from annolid.infrastructure import AnnotationStore
from annolid.utils.logger import logger


class PredictionProgressMixin:
    """Prediction stop/progress/watcher helpers."""

    def _is_gui_thread(self) -> bool:
        app = QtCore.QCoreApplication.instance()
        if app is None:
            return True
        return QtCore.QThread.currentThread() is app.thread()

    def _dispatch_to_gui_thread(self, callback) -> bool:
        """Schedule callback on the window's GUI thread, returning True when queued."""
        if self._is_gui_thread():
            return False
        try:
            # Use QObject-context overload so the callback executes in self.thread().
            QtCore.QTimer.singleShot(0, self, callback)
        except TypeError:
            # Fallback for Qt bindings lacking the context overload.
            QtCore.QTimer.singleShot(0, callback)
        return True

    def _set_prediction_session_active(self, active: bool) -> None:
        self._prediction_session_active = bool(active)

    def _prediction_session_is_active(self) -> bool:
        return bool(getattr(self, "_prediction_session_active", False))

    def _clear_prediction_progress_mark(self) -> None:
        if self.seekbar:
            self.seekbar.removeMarksByType("prediction_progress")
        self._prediction_progress_mark = None

    def _mark_missing_instance_frame(self, frame_number: int) -> None:
        """Add a slider mark for a frame where tracking reported missing instances."""
        if not self.seekbar or self.num_frames is None:
            return
        try:
            frame = int(frame_number)
        except Exception:
            return
        if frame < 0 or frame >= int(self.num_frames):
            return

        existing = self.seekbar.getMarks(mark_type="missing_instance")
        if any(int(mark.val) == frame for mark in existing):
            return

        self.seekbar.blockSignals(True)
        self.seekbar.addMark(
            VideoSliderMark(mark_type="missing_instance", val=int(frame)),
            update=False,
        )
        self.seekbar.blockSignals(False)
        self.seekbar.update()

    def _clear_missing_instance_marks(self) -> None:
        if not self.seekbar:
            return
        self.seekbar.removeMarksByType("missing_instance")

    def _discover_missing_instance_frames_from_tracking_stats(
        self, folder_path: Path
    ) -> set[int]:
        frames: set[int] = set()
        if not folder_path.exists() or not folder_path.is_dir():
            return frames

        stats_path = folder_path / f"{folder_path.name}_tracking_stats.json"
        if not stats_path.exists():
            return frames

        try:
            with stats_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh) or {}
        except Exception:
            logger.debug(
                "Failed to parse tracking stats: %s", stats_path, exc_info=True
            )
            return frames

        frame_stats = payload.get("frame_stats", {})
        if not isinstance(frame_stats, dict):
            return frames

        for frame_key, entry in frame_stats.items():
            if not isinstance(entry, dict):
                continue
            try:
                frame_idx = int(frame_key)
            except (TypeError, ValueError):
                continue
            missing_count = int(entry.get("missing_instance_count", 0) or 0)
            unresolved_count = int(
                entry.get("unresolved_missing_instance_count", 0) or 0
            )
            missing_labels = entry.get("missing_instance_labels", [])
            unresolved_labels = entry.get("unresolved_missing_instance_labels", [])
            if (
                missing_count > 0
                or unresolved_count > 0
                or bool(missing_labels)
                or bool(unresolved_labels)
            ):
                frames.add(frame_idx)
        return frames

    def _refresh_missing_instance_slider_marks_from_tracking_stats(
        self,
        folder_path: str | Path,
        *,
        prediscovered_frames: set[int] | None = None,
    ) -> None:
        if not self.seekbar:
            return
        if self.num_frames is None:
            return

        if prediscovered_frames is not None:
            tracked_frames = set(prediscovered_frames)
        else:
            folder = Path(folder_path)
            tracked_frames = self._discover_missing_instance_frames_from_tracking_stats(
                folder
            )
        valid_frames = {
            int(frame)
            for frame in tracked_frames
            if 0 <= int(frame) < int(self.num_frames)
        }
        existing_frames = {
            int(mark.val)
            for mark in self.seekbar.getMarks(mark_type="missing_instance")
        }
        if existing_frames == valid_frames:
            return

        self.seekbar.blockSignals(True)
        self.seekbar.removeMarksByType("missing_instance")
        for frame in sorted(valid_frames):
            self.seekbar.addMark(
                VideoSliderMark(mark_type="missing_instance", val=frame), update=False
            )
        if hasattr(self.seekbar, "_update_visual_positions"):
            self.seekbar._update_visual_positions()
        self.seekbar.blockSignals(False)
        self.seekbar.update()

    @staticmethod
    def _frames_to_intervals(frame_nums: list[int] | set[int]) -> list[tuple[int, int]]:
        if not frame_nums:
            return []
        if all(isinstance(item, tuple) and len(item) == 2 for item in frame_nums):
            intervals = []
            for start, end in frame_nums:
                try:
                    intervals.append((int(start), int(end)))
                except (TypeError, ValueError):
                    continue
            return sorted(set(intervals))
        ordered = sorted({int(v) for v in frame_nums})
        intervals: list[tuple[int, int]] = []
        start = ordered[0]
        prev = ordered[0]
        for frame in ordered[1:]:
            if int(frame) == int(prev) + 1:
                prev = frame
                continue
            intervals.append((int(start), int(prev)))
            start = frame
            prev = frame
        intervals.append((int(start), int(prev)))
        return intervals

    def _render_prediction_sections(
        self,
        *,
        existing_frames: list[int] | set[int],
        predicted_frames: list[int] | set[int],
    ) -> None:
        if not self.seekbar or self.num_frames is None:
            return

        existing_intervals = self._frames_to_intervals(existing_frames)
        predicted_intervals = self._frames_to_intervals(predicted_frames)
        signature = (tuple(existing_intervals), tuple(predicted_intervals))
        if signature == getattr(self, "_prediction_marks_signature", None):
            return

        self.seekbar.blockSignals(True)
        self.seekbar.removeMarksByType("predicted")
        self.seekbar.removeMarksByType("predicted_existing")

        for start, end in existing_intervals:
            if start < 0 or start >= self.num_frames:
                continue
            clipped_end = min(int(end), int(self.num_frames) - 1)
            mark = VideoSliderMark(
                mark_type="predicted_existing",
                val=int(start),
                end_val=int(clipped_end) if clipped_end > int(start) else None,
            )
            self.seekbar.addMark(mark, update=False)

        for start, end in predicted_intervals:
            if start < 0 or start >= self.num_frames:
                continue
            clipped_end = min(int(end), int(self.num_frames) - 1)
            mark = VideoSliderMark(
                mark_type="predicted",
                val=int(start),
                end_val=int(clipped_end) if clipped_end > int(start) else None,
            )
            self.seekbar.addMark(mark, update=False)

        self.seekbar.blockSignals(False)
        self.seekbar.update()
        self._prediction_marks_signature = signature

    @staticmethod
    def _discover_manual_seed_frames(folder_path: Path) -> set[int]:
        """Return frame indices that have manual seed image+json pairs via one scandir pass."""
        if not folder_path.exists() or not folder_path.is_dir():
            return set()

        stem_prefix_lower = f"{folder_path.name}_".lower()
        prefix_len = len(stem_prefix_lower)
        png_frames: set[int] = set()
        json_frames: set[int] = set()
        try:
            with os.scandir(folder_path) as it:
                for entry in it:
                    name = entry.name
                    name_lower = name.lower()
                    if not name_lower.startswith(stem_prefix_lower):
                        continue
                    if name_lower.endswith(".png"):
                        suffix = name_lower[prefix_len:-4]
                        if len(suffix) == 9 and suffix.isdigit():
                            png_frames.add(int(suffix))
                    elif name_lower.endswith(".json"):
                        suffix = name_lower[prefix_len:-5]
                        if len(suffix) == 9 and suffix.isdigit():
                            json_frames.add(int(suffix))
        except OSError:
            return set()
        return png_frames & json_frames

    def _refresh_manual_seed_slider_marks(
        self,
        folder_path: str | Path,
        *,
        prediscovered_frames: set[int] | None = None,
    ) -> None:
        """Synchronize `manual_seed` marks on the seekbar with current seed files."""
        if not self.seekbar:
            return
        if self.num_frames is None:
            return

        if prediscovered_frames is not None:
            seed_frames = set(prediscovered_frames)
        else:
            folder = Path(folder_path)
            seed_frames = self._discover_manual_seed_frames(folder)
        valid_seed_frames = {
            int(frame)
            for frame in seed_frames
            if 0 <= int(frame) < int(self.num_frames)
        }
        existing_seed_marks = self.seekbar.getMarks(mark_type="manual_seed")
        existing_seed_vals = {int(mark.val) for mark in existing_seed_marks}

        to_remove = [
            mark
            for mark in existing_seed_marks
            if int(mark.val) not in valid_seed_frames
        ]
        to_add = sorted(valid_seed_frames - existing_seed_vals)

        if not to_remove and not to_add:
            return

        self.seekbar.blockSignals(True)
        for mark in to_remove:
            self.seekbar.removeMark(mark)
        for frame in to_add:
            self.seekbar.addMark(
                VideoSliderMark(mark_type="manual_seed", val=frame), update=False
            )
        if hasattr(self.seekbar, "_update_visual_positions"):
            self.seekbar._update_visual_positions()
        self.seekbar.blockSignals(False)
        self.seekbar.update()

    def _add_manual_seed_slider_mark(self, frame_number: int) -> None:
        """Add one newly saved manual seed without rescanning the results folder."""
        if not self.seekbar or self.num_frames is None:
            return
        try:
            frame = int(frame_number)
            total_frames = int(self.num_frames)
        except (TypeError, ValueError):
            return
        if frame < 0 or frame >= total_frames:
            return
        existing = {
            int(mark.val) for mark in self.seekbar.getMarks(mark_type="manual_seed")
        }
        if frame in existing:
            return
        self.seekbar.addMark(VideoSliderMark(mark_type="manual_seed", val=frame))
        self.seekbar.update()

    def _refresh_negative_frame_slider_marks(self, folder_path: str | Path) -> None:
        """Synchronize `negative_frame` marks on the seekbar with saved negative frames."""
        if not self.seekbar or self.num_frames is None:
            return
        try:
            from annolid.annotation.negative_frames import (
                discover_negative_frame_indices,
            )

            neg_frames, _conflicts = discover_negative_frame_indices(Path(folder_path))
        except Exception:
            neg_frames = set()
        valid_frames = {
            int(frame) for frame in neg_frames if 0 <= int(frame) < int(self.num_frames)
        }
        existing_marks = self.seekbar.getMarks(mark_type="negative_frame")
        existing_vals = {int(mark.val) for mark in existing_marks}
        if existing_vals == valid_frames:
            return
        self.seekbar.blockSignals(True)
        self.seekbar.removeMarksByType("negative_frame")
        for frame in sorted(valid_frames):
            self.seekbar.addMark(
                VideoSliderMark(mark_type="negative_frame", val=frame), update=False
            )
        self.seekbar.blockSignals(False)
        self.seekbar.update()

    def _set_negative_frame_slider_mark(self, frame_number: int, enabled: bool) -> None:
        """Add or remove a single `negative_frame` mark on the seekbar."""
        if not self.seekbar or self.num_frames is None:
            return
        try:
            frame = int(frame_number)
            total_frames = int(self.num_frames)
        except (TypeError, ValueError):
            return
        if frame < 0 or frame >= total_frames:
            return
        existing_marks = [
            m
            for m in self.seekbar.getMarks(mark_type="negative_frame")
            if int(m.val) == frame
        ]
        if enabled:
            if not existing_marks:
                self.seekbar.addMark(
                    VideoSliderMark(mark_type="negative_frame", val=frame)
                )
                self.seekbar.update()
        elif existing_marks:
            self.seekbar.blockSignals(True)
            for mark in existing_marks:
                self.seekbar.removeMark(mark)
            self.seekbar.blockSignals(False)
            self.seekbar.update()

    def stop_prediction(self):
        worker = getattr(self, "pred_worker", None)
        thread = getattr(self, "seg_pred_thread", None)

        self._prediction_stop_requested = True
        self.stop_prediction_flag = False
        try:
            self.stepSizeWidget.predict_button.setText("Stopping...")
            self.stepSizeWidget.predict_button.setStyleSheet(
                "background-color: orange; color: white;"
            )
            self.stepSizeWidget.predict_button.setEnabled(False)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed updating predict button state while stopping prediction",
                exc_info=True,
            )

        if worker is None:
            self._finalize_prediction_progress("Stop requested (no worker).")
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

        self._force_stop_attempts = 0
        self._force_stop_thread_ref = thread
        QtCore.QTimer.singleShot(8000, self._force_stop_prediction_thread)
        logger.info("Prediction stop requested.")

    def _force_stop_prediction_thread(self):
        """Last-resort termination for stuck prediction threads."""
        thread = getattr(self, "seg_pred_thread", None)
        if getattr(self, "_force_stop_thread_ref", None) is not thread:
            return
        worker = getattr(self, "pred_worker", None)
        if thread is None or not isinstance(thread, QtCore.QThread):
            return
        if not thread.isRunning():
            return

        attempts = int(getattr(self, "_force_stop_attempts", 0))
        worker_stop_event = getattr(worker, "stop_event", None)
        worker_requested_stop = (
            bool(getattr(worker, "is_stopped", lambda: False)())
            if worker is not None
            else False
        )
        if attempts < 3 and (
            getattr(self, "_prediction_stop_requested", False)
            or worker_requested_stop
            or (worker_stop_event is not None and worker_stop_event.is_set())
        ):
            self._force_stop_attempts = attempts + 1
            logger.warning(
                "Prediction thread is still stopping cooperatively; waiting longer before terminate (%s/3).",
                self._force_stop_attempts,
            )
            QtCore.QTimer.singleShot(5000, self._force_stop_prediction_thread)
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
            self._force_stop_attempts = attempts + 1
            logger.warning(
                "Prediction worker is not safe to terminate; continuing cooperative stop wait (%s).",
                self._force_stop_attempts,
            )
            QtCore.QTimer.singleShot(5000, self._force_stop_prediction_thread)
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
        self.pred_worker = None
        self.seg_pred_thread = None
        self._force_stop_thread_ref = None
        self._force_stop_attempts = 0
        self._finalize_prediction_progress("Prediction force-stopped.")

    def _cleanup_prediction_worker(self):
        """Clear references once the prediction thread has fully finished."""
        try:
            thread = getattr(self, "seg_pred_thread", None)
            if isinstance(thread, QtCore.QThread) and thread.isRunning():
                return
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed checking prediction thread running state during cleanup",
                exc_info=True,
            )
        self.pred_worker = None
        self.seg_pred_thread = None
        self._force_stop_thread_ref = None
        self._force_stop_attempts = 0

    def _initialize_progress_bar(self, *, owner: str = "prediction") -> None:
        """Initialize progress state without rendering a status-bar widget."""
        self._progress_bar_owner = str(owner or "prediction")
        if not hasattr(self, "progress_bar"):
            return
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

    def _hide_progress_bar(self) -> None:
        if not hasattr(self, "progress_bar"):
            return
        try:
            if self.progress_bar.parent() is self.statusBar():
                self.statusBar().removeWidget(self.progress_bar)
            self.progress_bar.setVisible(False)
            self.progress_bar.setValue(0)
        except Exception:
            logger.debug("Failed to hide progress bar.", exc_info=True)

    def _csv_worker_progress_proxy(self, progress):
        """Route worker progress updates through thread-safe signal emission."""
        worker = getattr(self, "csv_worker", None)
        if worker is not None:
            try:
                worker.report_progress(progress)
            except RuntimeError:
                logger.debug(
                    "CSV progress update skipped (worker deleted).",
                    exc_info=True,
                )

    def _update_progress_bar(self, progress):
        """Update the progress bar's value."""
        self.progress_bar.setValue(progress)

    def _sync_prediction_progress_frame(self, frame_number: int) -> None:
        """Move playback/frame state to progress frame regardless of timeline dock visibility."""
        if self.num_frames is None:
            return
        frame = int(frame_number)
        if frame < 0 or frame >= int(self.num_frames):
            return

        try:
            if self.frame_number != frame:
                self.set_frame_number(frame)
        except Exception:
            logger.debug("Failed to set frame number from prediction progress.")

        if self.seekbar is None:
            return
        try:
            blocker = QtCore.QSignalBlocker(self.seekbar)
            self.seekbar.setValue(frame)
            del blocker
        except Exception:
            try:
                self.seekbar.setValue(frame)
            except Exception:
                logger.debug("Failed to move seekbar from prediction progress.")

    def _finalize_prediction_progress(self, message=""):
        if self._dispatch_to_gui_thread(
            lambda msg=str(message or ""): self._finalize_prediction_progress(msg)
        ):
            logger.debug("Queued prediction finalization to GUI thread.")
            return
        logger.info(f"Prediction finalization: {message}")
        prediction_folder = None
        try:
            prediction_folder = getattr(self, "video_results_folder", None)
        except Exception:
            prediction_folder = None
        if getattr(self, "_progress_bar_owner", None) in (
            None,
            "prediction",
        ) and hasattr(self, "progress_bar"):
            self._hide_progress_bar()
            self._progress_bar_owner = None
        self._stop_prediction_folder_watcher()
        if self.seekbar:
            self.seekbar.removeMarksByType("predicted")
            self.seekbar.removeMarksByType("predicted_existing")
            self._clear_prediction_progress_mark()
            self._prediction_marks_signature = None
            # Rebuild completed-frame marks from existing prediction outputs.
            if prediction_folder:
                try:
                    self._scan_prediction_folder(str(prediction_folder))
                except Exception:
                    logger.debug(
                        "Failed to rebuild completed prediction marks.",
                        exc_info=True,
                    )

        self.stepSizeWidget.predict_button.setText("Pred")
        self.stepSizeWidget.predict_button.setStyleSheet(
            "background-color: green; color: white;"
        )
        self.stepSizeWidget.predict_button.setEnabled(True)
        self.stop_prediction_flag = False

    def _setup_prediction_folder_watcher(
        self, folder_path_to_watch, *, start_frame: int | None = None
    ):
        if self._dispatch_to_gui_thread(
            lambda path=str(folder_path_to_watch),
            frame=start_frame: self._setup_prediction_folder_watcher(  # noqa: E501
                path,
                start_frame=frame,
            )
        ):
            logger.debug("Queued prediction watcher setup to GUI thread.")
            return
        if self.prediction_progress_watcher is None:
            self.prediction_progress_watcher = QtCore.QTimer(self)
            self.prediction_progress_watcher.timeout.connect(
                self._handle_prediction_folder_change
            )

        if osp.isdir(folder_path_to_watch):
            self._set_prediction_session_active(True)
            self._prediction_marks_signature = None
            self.prediction_progress_folder = folder_path_to_watch
            self.prediction_start_timestamp = time.time()
            if start_frame is None:
                start_frame = (
                    int(self.frame_number) if self.frame_number is not None else 0
                )
            self._prediction_start_frame = max(0, int(start_frame))
            self._prediction_existing_store_frames = set()
            self._prediction_existing_json_frames = set()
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
                            self._prediction_existing_json_frames.add(frame_num)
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
                    self._prediction_existing_store_frames = set(
                        store.iter_frame_numbers_fast()
                    )
                self._prediction_store_path = store.store_path
                try:
                    self._prediction_store_baseline_size = int(
                        store.store_path.stat().st_size
                    )
                except OSError:
                    self._prediction_store_baseline_size = 0
                self._prediction_appended_frames = set()
            except Exception:
                self._prediction_existing_store_frames = set()
                self._prediction_store_path = None
                self._prediction_store_baseline_size = 0
                self._prediction_appended_frames = set()
            existing_for_display = set(self._prediction_existing_json_frames)
            existing_for_display.update(self._prediction_existing_store_frames)
            self._prediction_existing_frame_intervals = self._frames_to_intervals(
                existing_for_display
            )
            self.prediction_progress_watcher.start(1000)
            logger.info(
                f"Prediction progress watcher started for: {folder_path_to_watch}"
            )
            self._scan_prediction_folder(folder_path_to_watch)
        else:
            logger.warning(f"Cannot watch non-existent folder: {folder_path_to_watch}")

    def _scan_prediction_store_updates(self) -> set[int]:
        """Return frame indices appended to the annotation store since watcher start."""
        existing: set[int] = set(
            int(frame)
            for frame in getattr(self, "_prediction_appended_frames", set()) or set()
        )
        store_path = getattr(self, "_prediction_store_path", None)
        if not store_path:
            return existing
        path = Path(store_path)
        if not path.exists():
            return existing

        baseline_size = int(getattr(self, "_prediction_store_baseline_size", 0) or 0)
        try:
            current_size = int(path.stat().st_size)
        except OSError:
            return existing
        if current_size < baseline_size or baseline_size < 0:
            # Store was pruned, compacted, or rewritten smaller: rescan from start.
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
                        # Avoid advancing past a mid-write partial line.
                        new_offset = line_start
                        break
                    new_offset = int(fh.tell())
                    frame_num = AnnotationStore._frame_number_from_raw_bytes(raw_line)
                    if frame_num is not None:
                        existing.add(int(frame_num))
        except OSError:
            return existing

        self._prediction_store_baseline_size = int(new_offset)
        self._prediction_appended_frames = set(existing)
        return existing

    def _scan_prediction_folder(self, folder_path):
        if not self.seekbar:
            return
        if not self.video_loader or self.num_frames is None or self.num_frames == 0:
            self._clear_prediction_progress_mark()
            return
        self._refresh_manual_seed_slider_marks(folder_path)
        self._refresh_negative_frame_slider_marks(folder_path)
        self._refresh_missing_instance_slider_marks_from_tracking_stats(folder_path)

        try:
            path = Path(folder_path)
            prefixed_pattern = re.compile(r"_(\d{9,})\.json$")
            bare_pattern = re.compile(r"^(\d{9,})\.json$")
            prediction_active = self._prediction_session_is_active()
            if not prediction_active:
                self._clear_prediction_progress_mark()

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
                appended_store_frames.update(self._scan_prediction_store_updates())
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
                    for frame in getattr(
                        self, "_prediction_existing_json_frames", set()
                    )
                }
                current_frame_set = set(json_frame_nums_set - baseline_json_frames)
                current_frame_set.update(appended_store_frames)
            else:
                current_frame_set = set(json_frame_nums_set)
                current_frame_set.update(store_frame_nums_set)

            # Keep completed sections visible while prediction is running:
            # - existing frames: already present before this run started
            # - predicted frames: newly produced during this run
            if prediction_active:
                existing_frame_nums = list(
                    getattr(self, "_prediction_existing_frame_intervals", [])
                )
                all_frame_nums = sorted(current_frame_set)
            else:
                existing_frame_nums = []
                all_frame_nums = sorted(current_frame_set)

            frames_to_mark = list(all_frame_nums)
            existing_frames_to_mark = list(existing_frame_nums)

            self._render_prediction_sections(
                existing_frames=existing_frames_to_mark,
                predicted_frames=frames_to_mark,
            )

            if not current_frame_set:
                if prediction_active and self._prediction_start_frame is not None:
                    start_frame = self._prediction_start_frame
                    if 0 <= start_frame < self.num_frames:
                        self._clear_prediction_progress_mark()
                        progress_mark = VideoSliderMark(
                            mark_type="prediction_progress", val=start_frame
                        )
                        self.seekbar.addMark(progress_mark)
                        self._prediction_progress_mark = progress_mark
                        # Keep the viewport on the user's current frame until
                        # the first prediction result is actually produced.
                        self._update_progress_bar(0)
                else:
                    self._clear_prediction_progress_mark()
                return

            latest_completed_frames = sorted(current_frame_set)
            progress_frame: int | None = None
            if prediction_active:
                run_completed_frames = sorted(all_frame_nums)
                if run_completed_frames:
                    progress_frame = int(run_completed_frames[-1])
                else:
                    # No new frame ids yet in this run. CUTIE may still be actively
                    # replaying/warming from an earlier seed and rewriting already
                    # existing frames. In that case, use appended store frames to
                    # indicate forward activity instead of appearing stuck at 0%.
                    appended_frames = sorted(
                        int(frame)
                        for frame in getattr(self, "_prediction_appended_frames", set())
                        if frame is not None
                    )
                    if appended_frames:
                        progress_frame = int(appended_frames[-1])
                    else:
                        self._update_progress_bar(0)
                        if self._prediction_start_frame is not None:
                            start_frame = int(self._prediction_start_frame)
                            if 0 <= start_frame < self.num_frames:
                                self._clear_prediction_progress_mark()
                                progress_mark = VideoSliderMark(
                                    mark_type="prediction_progress", val=start_frame
                                )
                                self.seekbar.addMark(progress_mark)
                                self._prediction_progress_mark = progress_mark
                        else:
                            self._clear_prediction_progress_mark()
                        return
            elif latest_completed_frames:
                progress_frame = int(latest_completed_frames[-1])

            if progress_frame is None:
                self._clear_prediction_progress_mark()
                return

            if prediction_active:
                self.last_known_predicted_frame = int(progress_frame)
            else:
                self.last_known_predicted_frame = max(
                    self.last_known_predicted_frame, int(progress_frame)
                )

            if self.num_frames > 0:
                progress = int(
                    (self.last_known_predicted_frame / self.num_frames) * 100
                )
                self._update_progress_bar(progress)

            if prediction_active and 0 <= int(progress_frame) < self.num_frames:
                self._clear_prediction_progress_mark()
                progress_mark = VideoSliderMark(
                    mark_type="prediction_progress", val=int(progress_frame)
                )
                self.seekbar.addMark(progress_mark)
                self._prediction_progress_mark = progress_mark
                if bool(getattr(self, "_follow_prediction_progress", False)):
                    self._sync_prediction_progress_frame(int(progress_frame))
            else:
                self._clear_prediction_progress_mark()

        except Exception as e:
            logger.error(
                f"Error scanning prediction folder for slider marks: {e}", exc_info=True
            )

    @QtCore.Slot()
    def _handle_prediction_folder_change(self):
        path = self.video_results_folder
        if path:
            if not self._prediction_session_is_active():
                self._clear_prediction_progress_mark()
                if (
                    self.prediction_progress_watcher
                    and self.prediction_progress_watcher.isActive()
                ):
                    self.prediction_progress_watcher.stop()
                return
            logger.debug(f"Scanning prediction folder: {path}.")
            self._scan_prediction_folder(str(path))

    def _stop_prediction_folder_watcher(self):
        if self._dispatch_to_gui_thread(self._stop_prediction_folder_watcher):
            logger.debug("Queued prediction watcher stop to GUI thread.")
            return
        self._set_prediction_session_active(False)
        if self.prediction_progress_watcher:
            self.prediction_progress_watcher.stop()
            logger.info("Prediction progress watcher stopped.")
        self.prediction_progress_folder = None
        self.last_known_predicted_frame = -1
        self.prediction_start_timestamp = 0.0
        self._prediction_start_frame = None
        self._prediction_existing_store_frames = set()
        self._prediction_existing_json_frames = set()
        self._prediction_store_path = None
        self._prediction_store_baseline_size = 0
        self._prediction_appended_frames = set()
        self._prediction_marks_signature = None
        self._clear_prediction_progress_mark()
