from __future__ import annotations

import json
import os
from pathlib import Path

from qtpy import QtCore

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.prediction_folder_monitor_controller import (
    PredictionFolderMonitorController,
)
from annolid.gui.widgets.video_slider import VideoSliderMark
from annolid.utils.logger import logger


def _prediction_folder_monitor_controller_for(
    window: object,
) -> PredictionFolderMonitorController:
    return resolve_window_controller(
        window,
        mixin_cls=PredictionProgressMixin,
        prop_name="prediction_folder_monitor_controller",
        cache_attr="_prediction_folder_monitor_controller",
        factory=PredictionFolderMonitorController,
    )


class PredictionProgressMixin:
    """Prediction stop/progress/watcher helpers."""

    @property
    def prediction_folder_monitor_controller(
        self,
    ) -> PredictionFolderMonitorController:
        return _prediction_folder_monitor_controller_for(self)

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
        return _prediction_folder_monitor_controller_for(self).stop_prediction()

    def _force_stop_prediction_thread(self):
        return _prediction_folder_monitor_controller_for(
            self
        ).force_stop_prediction_thread()

    def _cleanup_prediction_worker(self):
        return _prediction_folder_monitor_controller_for(
            self
        ).cleanup_prediction_worker()

    def _initialize_progress_bar(self, *, owner: str = "prediction") -> None:
        _prediction_folder_monitor_controller_for(self).initialize_progress_bar(
            owner=owner
        )

    def _hide_progress_bar(self) -> None:
        _prediction_folder_monitor_controller_for(self).hide_progress_bar()

    def _csv_worker_progress_proxy(self, progress):
        _prediction_folder_monitor_controller_for(self).csv_worker_progress_proxy(
            progress
        )

    def _update_progress_bar(self, progress):
        _prediction_folder_monitor_controller_for(self).update_progress_bar(progress)

    def _sync_prediction_progress_frame(self, frame_number: int) -> None:
        _prediction_folder_monitor_controller_for(self).sync_prediction_progress_frame(
            frame_number
        )

    def _finalize_prediction_progress(self, message=""):
        _prediction_folder_monitor_controller_for(self).finalize_prediction_progress(
            message
        )

    def _setup_prediction_folder_watcher(
        self, folder_path_to_watch, *, start_frame: int | None = None
    ):
        _prediction_folder_monitor_controller_for(self).setup_prediction_folder_watcher(
            folder_path_to_watch, start_frame=start_frame
        )

    def _scan_prediction_store_updates(self) -> set[int]:
        return _prediction_folder_monitor_controller_for(
            self
        ).scan_prediction_store_updates()

    def _scan_prediction_folder(self, folder_path):
        _prediction_folder_monitor_controller_for(self).scan_prediction_folder(
            folder_path
        )

    @QtCore.Slot()
    def _handle_prediction_folder_change(self):
        _prediction_folder_monitor_controller_for(
            self
        ).handle_prediction_folder_change()

    def _stop_prediction_folder_watcher(self):
        _prediction_folder_monitor_controller_for(self).stop_prediction_folder_watcher()
