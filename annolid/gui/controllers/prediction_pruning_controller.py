"""Controller for prediction deletion, seed protection, and tracking-stats pruning."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Set

from qtpy import QtCore, QtWidgets

from annolid.annotation.negative_frames import discover_negative_frame_indices
from annolid.infrastructure import AnnotationStore, atomic_write_json
from annolid.infrastructure.filesystem import get_frame_number_from_json
from annolid.utils.logger import logger

__all__ = ["PredictionPruningController"]


class PredictionPruningController:
    """Coordinate safe prediction deletion across JSON artifacts, AnnotationStore, and stats."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    @staticmethod
    def _scrub_behavior_records_before_prune(
        store: Any,
        *,
        frame_predicate: Any,
        protected_frames: Set[int],
    ) -> int:
        """Preserve ethogram behavior events stored in NDJSON rows during prediction pruning.

        Frames with ``otherData["annolid_behavior"]["events"]`` have their predicted
        shapes cleared instead of being deleted, and are added to ``protected_frames``
        so subsequent ``remove_frames_*`` calls leave their behavior timeline intact.
        """
        store_path = getattr(store, "store_path", None)
        if not (
            store_path is not None
            and Path(store_path).exists()
            and hasattr(store, "iter_records")
            and hasattr(store, "update_frames")
        ):
            return 0
        try:
            records = store.iter_records()
        except Exception:
            return 0
        updates: dict[int, dict[str, Any]] = {}
        scrubbed_with_shapes = 0
        for raw_frame, rec in records.items():
            try:
                frame_idx = int(raw_frame)
            except (TypeError, ValueError):
                continue
            if frame_idx in protected_frames or not frame_predicate(frame_idx):
                continue
            if not isinstance(rec, dict):
                continue
            other_data = rec.get("otherData")
            beh_payload = (
                other_data.get("annolid_behavior")
                if isinstance(other_data, dict)
                else None
            )
            has_behavior = isinstance(beh_payload, dict) and bool(
                beh_payload.get("events")
            )
            if not has_behavior:
                continue
            protected_frames.add(frame_idx)
            if rec.get("shapes"):
                cleaned = dict(rec)
                cleaned["shapes"] = []
                updates[frame_idx] = cleaned
                scrubbed_with_shapes += 1
        if updates:
            store.update_frames(updates)
        return scrubbed_with_shapes

    @staticmethod
    def scan_prediction_json_artifacts(
        prediction_folder: Path,
    ) -> tuple[list[tuple[Path, int]], Set[int]]:
        json_artifacts: list[tuple[Path, int, str]] = []
        image_stems: Set[str] = set()
        try:
            with os.scandir(prediction_folder) as entries:
                for entry in entries:
                    try:
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    name = entry.name
                    stem, suffix = os.path.splitext(name)
                    suffix = suffix.lower()
                    if suffix in {".png", ".jpg", ".jpeg"}:
                        image_stems.add(stem)
                        continue
                    if suffix != ".json":
                        continue
                    try:
                        frame_number = int(get_frame_number_from_json(name))
                    except (IndexError, TypeError, ValueError):
                        continue
                    json_artifacts.append((Path(entry.path), int(frame_number), stem))
        except OSError as exc:
            logger.debug(
                "Failed to scan prediction artifacts in %s: %s",
                prediction_folder,
                exc,
            )
            return [], set()

        seed_frames = {
            int(frame_number)
            for _path, frame_number, stem in json_artifacts
            if stem in image_stems
        }
        return [
            (path, int(frame_number)) for path, frame_number, _stem in json_artifacts
        ], seed_frames

    def collect_seed_frames(self, prediction_folder: Path) -> Set[int]:
        scan_fn = getattr(
            self._window,
            "_scan_prediction_json_artifacts",
            self.scan_prediction_json_artifacts,
        )
        _json_artifacts, seed_frames = scan_fn(prediction_folder)
        return seed_frames

    def delete_all_future_predictions(self) -> None:
        win = self._window
        if not getattr(win, "video_loader", None) or not getattr(
            win, "video_results_folder", None
        ):
            return

        prediction_folder = Path(win.video_results_folder)
        if not prediction_folder.exists():
            return
        cleanup_started = time.perf_counter()

        try:
            # Deleting future predictions is an explicit "resume from here" action.
            # Keep a one-shot hint so the next prediction run starts at N+1 and
            # treats frame N as the latest seed context.
            win._prediction_forced_start_frame = max(0, int(win.frame_number) + 1)
            win._prediction_forced_end_frame = None
        except Exception:
            win._prediction_forced_start_frame = None
            win._prediction_forced_end_frame = None

        deleted_files = 0
        scan_started = time.perf_counter()
        scan_fn = getattr(
            win, "_scan_prediction_json_artifacts", self.scan_prediction_json_artifacts
        )
        prediction_artifacts, discovered_seed_frames = scan_fn(prediction_folder)
        scan_elapsed = time.perf_counter() - scan_started
        seed_frames = sorted(discovered_seed_frames)
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(seed_frames) | set(neg_frames)
        next_seed = next(
            (int(seed) for seed in seed_frames if int(seed) > int(win.frame_number)),
            None,
        )
        delete_start = int(win.frame_number) + 1
        delete_end = int(next_seed) - 1 if next_seed is not None else None
        if delete_end is not None and int(delete_end) >= int(delete_start):
            try:
                win._prediction_forced_end_frame = int(delete_end)
            except Exception:
                win._prediction_forced_end_frame = None

        logger.info(f"Scanning for future predictions in: {prediction_folder}")
        if next_seed is not None:
            logger.info(
                "Future manual seed detected at frame %s; deleting predicted frames in [%s, %s].",
                next_seed,
                delete_start,
                delete_end,
            )
        else:
            logger.info(
                "No future manual seed detected; deleting all predicted frames after frame %s.",
                win.frame_number,
            )

        json_delete_started = time.perf_counter()
        for prediction_path, frame_number in prediction_artifacts:
            if frame_number <= int(win.frame_number):
                continue
            if next_seed is not None and frame_number >= int(next_seed):
                continue
            if frame_number in protected_frames:
                continue
            if frame_number < int(delete_start):
                continue
            if delete_end is not None and frame_number > int(delete_end):
                continue

            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as e:
                logger.error("Failed to delete file %s: %s", prediction_path, e)
        json_delete_elapsed = time.perf_counter() - json_delete_started

        store_removed = 0
        store_prune_started = time.perf_counter()
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            store_protected = set(protected_frames)
            preserved_count = self._scrub_behavior_records_before_prune(
                store,
                frame_predicate=(
                    (lambda f: f > int(win.frame_number))
                    if delete_end is None
                    else (lambda f: int(delete_start) <= f <= int(delete_end))
                ),
                protected_frames=store_protected,
            )
            if delete_end is None:
                store_removed = store.remove_frames_after(
                    int(win.frame_number), protected_frames=store_protected
                )
            else:
                store_removed = store.remove_frames_in_range(
                    int(delete_start),
                    int(delete_end),
                    protected_frames=store_protected,
                )
            store_removed += preserved_count
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store in %s: %s",
                prediction_folder,
                exc,
            )
        store_prune_elapsed = time.perf_counter() - store_prune_started

        post_cleanup_started = time.perf_counter()
        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                win, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            logger.info(
                "%s future prediction JSON(s) removed and %s store record(s) pruned.",
                deleted_files,
                store_removed,
            )
            if getattr(win, "seekbar", None):
                win.seekbar.removeMarksByType("predicted")
                win.seekbar.removeMarksByType("predicted_existing")
                win.seekbar.removeMarksByType("prediction_progress")
            win.last_known_predicted_frame = -1
            win.prediction_start_timestamp = 0.0
            if hasattr(win, "_update_progress_bar"):
                win._update_progress_bar(0)
            try:
                win._scan_prediction_folder(str(prediction_folder))
            except Exception as exc:
                logger.debug(
                    "Failed to rescan prediction folder after deletion: %s", exc
                )
            prune_stats = getattr(
                win, "_prune_tracking_stats_frames", self.prune_tracking_stats_frames
            )
            try:
                if delete_end is None:
                    prune_stats(
                        prediction_folder,
                        start_frame=int(delete_start),
                        end_frame=None,
                        protected_frames=protected_frames,
                    )
                else:
                    prune_stats(
                        prediction_folder,
                        start_frame=int(delete_start),
                        end_frame=int(delete_end),
                        protected_frames=protected_frames,
                    )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats after deleting future predictions.",
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    win,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception:
                logger.debug(
                    "Failed to refresh missing-instance slider marks after deletion.",
                    exc_info=True,
                )
        else:
            logger.info("No future prediction files or store records required removal.")
        post_cleanup_elapsed = time.perf_counter() - post_cleanup_started

        cleanup_elapsed = time.perf_counter() - cleanup_started
        if cleanup_elapsed >= 0.25:
            logger.info(
                "Future prediction cleanup completed in %.3fs "
                "(artifact_scan=%.3fs, json_delete=%.3fs, "
                "store_prune=%.3fs, refresh=%.3fs).",
                cleanup_elapsed,
                scan_elapsed,
                json_delete_elapsed,
                store_prune_elapsed,
                post_cleanup_elapsed,
            )

    def delete_predictions_from_seed_to_next(self):
        win = self._window
        if not getattr(win, "video_loader", None) or not getattr(
            win, "video_results_folder", None
        ):
            return False, None, None

        prediction_folder = Path(win.video_results_folder)
        if not prediction_folder.exists():
            return False, None, None

        scan_fn = getattr(
            win, "_scan_prediction_json_artifacts", self.scan_prediction_json_artifacts
        )
        prediction_artifacts, discovered_seed_frames = scan_fn(prediction_folder)
        seed_frames = sorted(discovered_seed_frames)
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(seed_frames) | set(neg_frames)

        current_seed = None
        if seed_frames:
            for seed in seed_frames:
                if seed <= win.frame_number:
                    current_seed = seed
                else:
                    break
        if current_seed is None:
            current_seed = win.frame_number

        next_seed = None
        for seed in seed_frames:
            if seed > current_seed:
                next_seed = seed
                break

        if next_seed is not None and next_seed - 1 < current_seed:
            return False, current_seed, next_seed

        deleted_files = 0
        logger.info(
            "Deleting predictions from seed frame %s to %s.",
            current_seed,
            next_seed if next_seed is not None else "end",
        )

        for prediction_path, frame_number in prediction_artifacts:
            if frame_number < current_seed:
                continue
            if next_seed is not None and frame_number >= next_seed:
                continue
            if frame_number in protected_frames:
                continue

            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as e:
                logger.error("Failed to delete file %s: %s", prediction_path, e)

        store_removed = 0
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            range_end = next_seed - 1 if next_seed is not None else None
            store_protected = set(protected_frames)
            preserved_count = self._scrub_behavior_records_before_prune(
                store,
                frame_predicate=(
                    (lambda f: f >= int(current_seed))
                    if range_end is None
                    else (lambda f: int(current_seed) <= f <= int(range_end))
                ),
                protected_frames=store_protected,
            )
            store_removed = (
                store.remove_frames_in_range(
                    current_seed,
                    range_end,
                    protected_frames=store_protected,
                )
                + preserved_count
            )
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store in %s: %s",
                prediction_folder,
                exc,
            )

        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                win, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            logger.info(
                "%s prediction JSON(s) removed and %s store record(s) pruned.",
                deleted_files,
                store_removed,
            )
            if getattr(win, "seekbar", None):
                win.seekbar.removeMarksByType("predicted")
                win.seekbar.removeMarksByType("predicted_existing")
                win.seekbar.removeMarksByType("prediction_progress")
            win.last_known_predicted_frame = -1
            win.prediction_start_timestamp = 0.0
            if hasattr(win, "_update_progress_bar"):
                win._update_progress_bar(0)
            try:
                win._scan_prediction_folder(str(prediction_folder))
            except Exception as exc:
                logger.debug(
                    "Failed to rescan prediction folder after deletion: %s", exc
                )
            prune_stats = getattr(
                win, "_prune_tracking_stats_frames", self.prune_tracking_stats_frames
            )
            try:
                prune_stats(
                    prediction_folder,
                    start_frame=int(current_seed),
                    end_frame=(int(next_seed) - 1) if next_seed is not None else None,
                    protected_frames=protected_frames,
                )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats after deleting prediction range.",
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    win,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception:
                logger.debug(
                    "Failed to refresh missing-instance slider marks after range deletion.",
                    exc_info=True,
                )
            # Hint the next prediction run to restart from the frame after this
            # seed so tracking uses the updated seed as context.
            try:
                win._prediction_forced_start_frame = max(0, int(current_seed) + 1)
            except Exception:
                win._prediction_forced_start_frame = None
        else:
            logger.info(
                "No predicted files required removal for the current seed range."
            )

        return bool(deleted_files or store_removed), current_seed, next_seed

    def delete_predictions_outside_range(
        self,
        start_frame: int,
        end_frame: int,
    ) -> tuple[int, int]:
        """Delete predicted frames outside ``[start_frame, end_frame]`` while protecting seeds & negative frames."""
        win = self._window
        if not getattr(win, "video_results_folder", None):
            return 0, 0
        prediction_folder = Path(win.video_results_folder)
        if not prediction_folder.exists():
            return 0, 0

        lo = min(int(start_frame), int(end_frame))
        hi = max(int(start_frame), int(end_frame))

        scan_fn = getattr(
            win, "_scan_prediction_json_artifacts", self.scan_prediction_json_artifacts
        )
        prediction_artifacts, discovered_seed_frames = scan_fn(prediction_folder)
        try:
            neg_frames, _conflicts = discover_negative_frame_indices(prediction_folder)
        except Exception:
            neg_frames = set()
        protected_frames: Set[int] = set(discovered_seed_frames) | set(neg_frames)

        deleted_files = 0
        for prediction_path, frame_number in prediction_artifacts:
            if lo <= frame_number <= hi:
                continue
            if frame_number in protected_frames:
                continue
            try:
                prediction_path.unlink()
                deleted_files += 1
            except OSError as exc:
                logger.error("Failed to delete file %s: %s", prediction_path, exc)

        store_removed = 0
        try:
            store = AnnotationStore.for_frame_path(
                prediction_folder / f"{prediction_folder.name}_000000000.json"
            )
            store_protected = set(protected_frames)
            preserved_count = self._scrub_behavior_records_before_prune(
                store,
                frame_predicate=lambda f: f < lo or f > hi,
                protected_frames=store_protected,
            )
            store_removed = (
                store.remove_frames_outside_range(
                    lo,
                    hi,
                    protected_frames=store_protected,
                )
                + preserved_count
            )
        except Exception as exc:
            logger.error(
                "Failed to prune annotation store outside [%s, %s] in %s: %s",
                lo,
                hi,
                prediction_folder,
                exc,
            )

        if deleted_files or store_removed:
            clear_annotation_caches = getattr(
                win, "_clear_frame_annotation_caches", None
            )
            if callable(clear_annotation_caches):
                clear_annotation_caches()
            if getattr(win, "seekbar", None) is not None:
                win.seekbar.removeMarksByType("predicted")
                win.seekbar.removeMarksByType("predicted_existing")
                win.seekbar.removeMarksByType("prediction_progress")
            win.last_known_predicted_frame = -1
            win.prediction_start_timestamp = 0.0
            try:
                if hasattr(win, "_scan_prediction_folder"):
                    win._scan_prediction_folder(str(prediction_folder))
            except Exception:
                logger.debug(
                    "Failed to rescan prediction folder after outside-range deletion.",
                    exc_info=True,
                )
            prune_stats = getattr(
                win, "_prune_tracking_stats_frames", self.prune_tracking_stats_frames
            )
            try:
                if lo > 0:
                    prune_stats(
                        prediction_folder,
                        start_frame=0,
                        end_frame=lo - 1,
                        protected_frames=protected_frames,
                    )
                prune_stats(
                    prediction_folder,
                    start_frame=hi + 1,
                    end_frame=None,
                    protected_frames=protected_frames,
                )
            except Exception:
                logger.debug(
                    "Failed to prune tracking stats outside [%s, %s].",
                    lo,
                    hi,
                    exc_info=True,
                )
            try:
                refresh_missing = getattr(
                    win,
                    "_refresh_missing_instance_slider_marks_from_tracking_stats",
                    None,
                )
                if callable(refresh_missing):
                    refresh_missing(prediction_folder)
            except Exception as exc:
                logger.debug(
                    "Failed refreshing missing-instance slider marks for %s: %s",
                    prediction_folder,
                    exc,
                )
        return deleted_files, store_removed

    def prompt_delete_predictions_outside_range(self, _value: bool = False) -> bool:
        """Show a dialog asking for a frame range to keep, deleting predictions outside it."""
        win = self._window
        if not getattr(win, "video_loader", None) or not getattr(
            win, "video_results_folder", None
        ):
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Delete Predictions Outside Frame Range"),
                self._tr("Open a video with predictions first."),
            )
            return False

        max_frame = max(0, int(getattr(win, "num_frames", 1) or 1) - 1)
        cur_frame = max(0, min(max_frame, int(getattr(win, "frame_number", 0) or 0)))

        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Delete Predictions Outside Frame Range"))
        layout = QtWidgets.QVBoxLayout(dialog)
        info = QtWidgets.QLabel(
            self._tr(
                "Keep predictions only within the inclusive frame range below.\n"
                "Predictions before Start Frame or after End Frame will be removed.\n"
                "Manual seed frames and Negative (Background) frames are always protected."
            )
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QtWidgets.QFormLayout()
        start_spin = QtWidgets.QSpinBox(dialog)
        start_spin.setRange(0, max_frame)
        start_spin.setValue(cur_frame)
        end_spin = QtWidgets.QSpinBox(dialog)
        end_spin.setRange(0, max_frame)
        end_spin.setValue(max_frame)
        form.addRow(self._tr("Keep from frame (inclusive):"), start_spin)
        form.addRow(self._tr("Keep to frame (inclusive):"), end_spin)
        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return False

        lo = min(int(start_spin.value()), int(end_spin.value()))
        hi = max(int(start_spin.value()), int(end_spin.value()))
        delete_outside = getattr(
            win,
            "deletePredictionsOutsideRange",
            self.delete_predictions_outside_range,
        )
        deleted_files, store_removed = delete_outside(lo, hi)
        try:
            win.statusBar().showMessage(
                self._tr(
                    "Deleted %d prediction file(s) and %d store record(s) outside frames [%d, %d]."
                )
                % (deleted_files, store_removed, lo, hi),
                5000,
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "Failed showing prediction deletion summary in statusBar: %s", exc
            )
        return bool(deleted_files or store_removed)

    @staticmethod
    def frame_in_prune_window(
        frame: int,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> bool:
        if frame in protected_frames:
            return False
        if frame < int(start_frame):
            return False
        if end_frame is not None and frame > int(end_frame):
            return False
        return True

    def prune_tracking_stats_frames(
        self,
        prediction_folder: Path,
        *,
        start_frame: int,
        end_frame: int | None,
        protected_frames: Set[int],
    ) -> None:
        stats_path = prediction_folder / f"{prediction_folder.name}_tracking_stats.json"
        if not stats_path.exists():
            return
        try:
            with stats_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh) or {}
        except Exception:
            logger.debug(
                "Failed to load tracking stats for prune: %s",
                stats_path,
                exc_info=True,
            )
            return

        changed = False
        frame_stats = payload.get("frame_stats", {})
        if isinstance(frame_stats, dict):
            pruned: dict[str, dict] = {}
            for frame_key, entry in frame_stats.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    frame_idx = int(frame_key)
                except (TypeError, ValueError):
                    pruned[str(frame_key)] = entry
                    continue
                if self.frame_in_prune_window(
                    frame_idx,
                    start_frame=int(start_frame),
                    end_frame=end_frame,
                    protected_frames=protected_frames,
                ):
                    changed = True
                    continue
                pruned[str(frame_key)] = entry
            payload["frame_stats"] = pruned

        bad_shape_events = payload.get("bad_shape_events", [])
        if isinstance(bad_shape_events, list):
            kept_events = []
            for event in bad_shape_events:
                if not isinstance(event, dict):
                    continue
                frame = event.get("frame")
                try:
                    frame_idx = int(frame)
                except (TypeError, ValueError):
                    kept_events.append(event)
                    continue
                if self.frame_in_prune_window(
                    frame_idx,
                    start_frame=int(start_frame),
                    end_frame=end_frame,
                    protected_frames=protected_frames,
                ):
                    changed = True
                    continue
                kept_events.append(event)
            payload["bad_shape_events"] = kept_events

        prediction_segments = payload.get("prediction_segments", [])
        if isinstance(prediction_segments, list):
            kept_segments = []
            range_end = int(end_frame) if end_frame is not None else None
            for segment in prediction_segments:
                if not isinstance(segment, dict):
                    continue
                try:
                    seg_start = int(segment.get("start_frame"))
                    seg_end = int(segment.get("end_frame"))
                except (TypeError, ValueError):
                    kept_segments.append(segment)
                    continue
                overlap = seg_end >= int(start_frame) and (
                    range_end is None or seg_start <= range_end
                )
                if overlap:
                    changed = True
                    continue
                kept_segments.append(segment)
            payload["prediction_segments"] = kept_segments

        if not changed:
            return

        self.recompute_pruned_tracking_stats_summary(payload)
        payload["updated_at"] = QtCore.QDateTime.currentDateTimeUtc().toString(
            QtCore.Qt.ISODate
        )
        try:
            atomic_write_json(stats_path, payload, indent=2, sort_keys=True)
        except Exception:
            logger.debug(
                "Failed to persist pruned tracking stats: %s",
                stats_path,
                exc_info=True,
            )

    @staticmethod
    def recompute_pruned_tracking_stats_summary(payload: dict) -> None:
        frame_stats = payload.get("frame_stats", {})
        manual_frames: Set[int] = set()
        bad_shape_frames: Set[int] = set()
        bad_shape_failed_frames: Set[int] = set()
        missing_instance_frames: Set[int] = set()
        if isinstance(frame_stats, dict):
            for frame_key, entry in frame_stats.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    frame_idx = int(frame_key)
                except (TypeError, ValueError):
                    continue
                sources = entry.get("sources", [])
                source_set = (
                    {str(source) for source in sources}
                    if isinstance(sources, list)
                    else set()
                )
                if "manual_seed" in source_set or "json" in source_set:
                    manual_frames.add(frame_idx)
                if int(entry.get("bad_shape_count", 0) or 0) > 0:
                    bad_shape_frames.add(frame_idx)
                if int(entry.get("bad_shape_failed_count", 0) or 0) > 0:
                    bad_shape_failed_frames.add(frame_idx)
                if int(entry.get("missing_instance_count", 0) or 0) > 0:
                    missing_instance_frames.add(frame_idx)
        abnormal_segment_events = 0
        prediction_segments = payload.get("prediction_segments", [])
        if isinstance(prediction_segments, list):
            abnormal_segment_events = len(
                [
                    seg
                    for seg in prediction_segments
                    if isinstance(seg, dict)
                    and str(seg.get("status", "")) != "processed"
                ]
            )
        payload["summary"] = {
            "manual_frames": int(len(manual_frames)),
            "manual_segments": [],
            "bad_shape_frames": int(len(bad_shape_frames)),
            "bad_shape_failed_frames": int(len(bad_shape_failed_frames)),
            "missing_instance_frames": int(len(missing_instance_frames)),
            "abnormal_segment_events": int(abnormal_segment_events),
        }
