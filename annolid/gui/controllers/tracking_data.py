from __future__ import annotations

import math
import numbers
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Optional

from qtpy import QtCore

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.csv_table import (
    SimpleCsvTable,
    is_missing_value,
    is_not_missing_value,
    is_tabular_table,
    read_csv_table,
)
from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    import pandas as pd

    from annolid.gui.app import AnnolidWindow


class _PandasProxy:
    """Import pandas lazily when available, falling back to stdlib CSV tables."""

    def read_csv(self, filepath_or_buffer, *args, **kwargs):
        return read_csv_table(filepath_or_buffer, *args, **kwargs)

    def notna(self, obj):
        try:
            import pandas as pandas
        except ImportError:
            return is_not_missing_value(obj)
        return pandas.notna(obj)

    def isna(self, obj):
        try:
            import pandas as pandas
        except ImportError:
            return is_missing_value(obj)
        return pandas.isna(obj)

    def __getattr__(self, name: str):
        try:
            import pandas as pandas
        except ImportError:
            if name == "DataFrame":
                return SimpleCsvTable
            raise
        return getattr(pandas, name)


pd = _PandasProxy()


class _TrackingSidecarWorker(QtCore.QObject):
    """Load behavior/labels sidecars off the UI thread."""

    finished = QtCore.Signal(object, str)
    failed = QtCore.Signal(str, str)
    done = QtCore.Signal()

    def __init__(
        self,
        *,
        request_token: str,
        behavior_candidates: list[Path],
        labels_file_path: Optional[Path],
        annotation_store_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self._request_token = str(request_token)
        self._behavior_candidates = list(behavior_candidates or [])
        self._labels_file_path = labels_file_path
        self._annotation_store_path = annotation_store_path
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            if self.is_cancelled():
                return
            try:
                payload = TrackingDataController._build_sidecar_payload(
                    behavior_candidates=self._behavior_candidates,
                    labels_file_path=self._labels_file_path,
                    annotation_store_path=self._annotation_store_path,
                    cancel_event=self._cancel_event,
                )
            except Exception as exc:
                if not self.is_cancelled():
                    self.failed.emit(str(exc), self._request_token)
                return
            if not self.is_cancelled():
                self.finished.emit(payload, self._request_token)
        finally:
            self.done.emit()


class _TrackingSidecarCallbacks(QtCore.QObject):
    """Ensure sidecar worker callbacks run on the GUI thread."""

    def __init__(self, controller: "TrackingDataController", parent=None) -> None:
        super().__init__(parent)
        self._controller = controller

    @QtCore.Slot(object, str)
    def on_finished(self, payload: object, request_token: str) -> None:
        payload_dict = payload if isinstance(payload, dict) else {}
        self._controller._handle_sidecar_worker_finished(
            payload=payload_dict,
            request_token=str(request_token),
        )

    @QtCore.Slot(str, str)
    def on_failed(self, error_text: str, request_token: str) -> None:
        self._controller._handle_sidecar_worker_failed(
            error_text=str(error_text),
            request_token=str(request_token),
        )


class TrackingDataController(WindowControllerBase):
    """Handle loading of tracking/behavior CSV data for the active video."""

    _CANONICAL_BEHAVIOR_SUFFIXES = (
        "_timestamps.csv",
        "_behavior.csv",
        "_behaviors.csv",
        "_events.csv",
        "_bouts.csv",
    )

    def __init__(self, window: "AnnolidWindow") -> None:
        super().__init__(window)
        self._tracking_df: "pd.DataFrame | None" = None
        self._tracking_frame_slices: dict[int, tuple[int, int]] | None = None
        self._tracking_frame_indices: dict[int, tuple[int, ...]] | None = None
        self._tracking_csv_path: Path | None = None
        self._tracking_load_attempted: bool = False
        self._sidecar_thread: Optional[QtCore.QThread] = None
        self._sidecar_worker: Optional[_TrackingSidecarWorker] = None
        self._sidecar_request_token: str = ""
        self._sidecar_video_name: str = ""
        self._sidecar_behavior_candidates: list[Path] = []
        callback_parent = self._parent_qobject()
        self._sidecar_callbacks = _TrackingSidecarCallbacks(
            self,
            parent=callback_parent,
        )

    @property
    def tracking_dataframe(self) -> "pd.DataFrame | None":
        return self._tracking_df

    def is_sidecar_loading(self) -> bool:
        """Return True while a background sidecar/store indexing thread is running."""
        if not self._sidecar_request_token:
            return False
        thread = self._sidecar_thread
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except RuntimeError:
            return False

    @staticmethod
    def _coerce_frame_key(
        value: object, *, require_integral: bool = False
    ) -> Optional[int]:
        if (
            is_missing_value(value)
            or isinstance(value, bool)
            or type(value).__name__ == "bool_"
        ):
            return None
        if isinstance(value, numbers.Integral):
            return int(value)
        try:
            fval = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(fval):
            return None
        if require_integral and not fval.is_integer():
            return None
        return int(fval)

    def tracking_rows_for_frame(self, frame_number: int) -> list[dict]:
        """Return tracking rows for a frame using the precomputed frame cache."""
        self._ensure_tracking_loaded_for_lookup()
        df = self._tracking_df
        if df is None or df.empty:
            return []

        frame_key = self._coerce_frame_key(frame_number)
        if frame_key is None:
            return []

        frame_slices = self._tracking_frame_slices
        if frame_slices:
            frame_slice = frame_slices.get(frame_key)
            if frame_slice is None:
                return []
            start, end = frame_slice
            try:
                return df.iloc[start:end].to_dict(orient="records")
            except (IndexError, KeyError, ValueError, TypeError, AttributeError):
                # Fall back to the indexed path below if the CSV was reloaded or
                # the slice cache is stale.
                logger.debug(
                    "Tracking slice cache lookup failed for frame %s; falling back to indexed lookup",
                    frame_key,
                    exc_info=True,
                )
                if self._tracking_frame_indices is None:
                    self._tracking_frame_indices = self._build_tracking_frame_index(df)

        frame_indices = self._tracking_frame_indices or {}
        indices = frame_indices.get(frame_key)
        if not indices:
            return []

        try:
            frame_df = df.iloc[list(indices)]
        except Exception:
            # Best-effort fallback to the original DataFrame if the cached index
            # became stale or the CSV was reloaded unexpectedly.
            logger.debug(
                "Tracking index cache lookup failed for frame %s; falling back to DataFrame filter",
                frame_key,
                exc_info=True,
            )
            try:
                frame_df = df[df.frame_number == frame_key]
            except Exception:
                logger.debug(
                    "Tracking DataFrame filter lookup failed for frame %s",
                    frame_key,
                    exc_info=True,
                )
                return []

        return frame_df.to_dict(orient="records")

    def _clear_tracking_cache(self) -> None:
        self._tracking_df = None
        self._tracking_frame_slices = None
        self._tracking_frame_indices = None
        self._tracking_csv_path = None
        self._tracking_load_attempted = False

    def _cancel_sidecar_worker(self) -> None:
        worker = self._sidecar_worker
        thread = self._sidecar_thread
        self._sidecar_worker = None
        self._sidecar_thread = None
        self._sidecar_request_token = ""
        self._sidecar_video_name = ""
        self._sidecar_behavior_candidates = []
        if worker is not None:
            try:
                worker.cancel()
            except (RuntimeError, AttributeError, TypeError):
                logger.debug(
                    "Failed to cancel tracking sidecar worker during teardown",
                    exc_info=True,
                )
        retire_thread(thread, worker, wait_ms=200)

    def shutdown(self) -> None:
        """Stop in-flight sidecar loading and clear transient tracking state."""
        self._cancel_sidecar_worker()
        self._clear_tracking_cache()

    def _ensure_tracking_loaded_for_lookup(self) -> None:
        """Lazy-load tracking CSV only if frame lookup explicitly needs it."""
        csv_path = self._tracking_csv_path
        if (
            self._tracking_df is not None
            or self._tracking_load_attempted
            or csv_path is None
        ):
            return
        self._tracking_load_attempted = True
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            logger.error("Error loading tracking file %s: %s", csv_path, exc)
            self._tracking_csv_path = None
            return
        self._apply_tracking_dataframe(df)

    def _apply_tracking_dataframe(self, df: "pd.DataFrame") -> None:
        if "frame_number" not in df.columns and "Unnamed: 0" in df.columns:
            df.rename(columns={"Unnamed: 0": "frame_number"}, inplace=True)
        if "frame_number" not in df.columns:
            logger.warning("Tracking CSV is missing required 'frame_number' column.")
            self._tracking_df = None
            self._tracking_frame_slices = None
            self._tracking_frame_indices = None
            return
        self._tracking_df = df
        frame_slices = self._build_tracking_frame_slices(df)
        self._tracking_frame_slices = frame_slices
        # Build the full row-index map only when contiguous slices are unavailable.
        self._tracking_frame_indices = (
            None if frame_slices else self._build_tracking_frame_index(df)
        )
        self._window._df = df

    @staticmethod
    def _is_likely_behavior_csv(candidate: Path, video_name: str) -> bool:
        name_lower = candidate.name.lower()
        video_name_lower = str(video_name).lower()

        excluded_suffixes = (
            f"{video_name_lower}_tracking.csv",
            f"{video_name_lower}_tracked.csv",
            f"{video_name_lower}_labels.csv",
            f"{video_name_lower}_gaps_report.csv",
            f"{video_name_lower}_tracking_gaps_report.csv",
        )
        if any(name_lower == suffix for suffix in excluded_suffixes):
            return False

        if "tracking" in name_lower and "timestamp" not in name_lower:
            return False
        if "gaps_report" in name_lower:
            return False

        behavior_keywords = ("timestamp", "behavior", "event", "bout")
        if any(keyword in name_lower for keyword in behavior_keywords):
            return True

        # Conservative fallback for small sidecar CSVs.
        try:
            return candidate.stat().st_size <= 2 * 1024 * 1024
        except Exception:
            return False

    def _reset_tracking_load_state(self) -> None:
        w = self._window
        w.behavior_controller.clear()
        w.behavior_log_widget.clear()
        w.pinned_flags = {}
        w._df = None
        w._labels_df = None
        self._clear_tracking_cache()

    def _discover_behavior_files(
        self,
        *,
        search_root: Path,
        video_name: str,
        allow_directory_scan: bool = True,
    ) -> list[Path]:
        canonical_candidates: list[Path] = []
        extra_candidates: list[Path] = []
        seen_paths: set[Path] = set()
        for suffix in self._CANONICAL_BEHAVIOR_SUFFIXES:
            candidate = search_root / f"{video_name}{suffix}"
            if not candidate.is_file():
                continue
            if not self._is_likely_behavior_csv(candidate, video_name):
                continue
            canonical_candidates.append(candidate)
            seen_paths.add(candidate)

        if not allow_directory_scan:
            return canonical_candidates

        video_name_lower = video_name.lower()
        prefix_len = len(video_name_lower)
        try:
            with os.scandir(search_root) as it:
                for entry in it:
                    name_lower = entry.name.lower()
                    if not (
                        name_lower.startswith(video_name_lower)
                        and name_lower.endswith(".csv")
                    ):
                        continue
                    rest = name_lower[prefix_len:]
                    if not (
                        rest == ".csv" or rest.startswith(("_", "-", ".", " ", "dlc"))
                    ):
                        continue
                    try:
                        if not entry.is_file():
                            continue
                    except OSError:
                        continue
                    candidate = Path(entry.path)
                    if candidate in seen_paths:
                        continue
                    if name_lower == f"{video_name_lower}_tracking.csv":
                        continue
                    if name_lower == f"{video_name_lower}_labels.csv":
                        continue
                    if not self._is_likely_behavior_csv(candidate, video_name):
                        continue
                    extra_candidates.append(candidate)
                    seen_paths.add(candidate)
        except OSError as exc:
            logger.debug(
                "Skipping unreadable directory while scanning behavior CSVs: %s",
                exc,
            )
        return canonical_candidates + sorted(extra_candidates)

    def _build_tracking_context(
        self, cur_video_folder: Path, video_filename: str
    ) -> tuple[str, list[Path], Path | None]:
        setup_started = time.perf_counter()
        self._reset_tracking_load_state()
        reset_elapsed = time.perf_counter() - setup_started
        video_name = Path(video_filename).stem
        main_tracking_file = cur_video_folder / f"{video_name}_tracking.csv"
        timestamps_file = cur_video_folder / f"{video_name}_timestamps.csv"
        labels_file_path = cur_video_folder / f"{video_name}_labels.csv"

        if main_tracking_file.is_file():
            self._tracking_csv_path = main_tracking_file
            logger.info(
                "Deferring tracking CSV load until first frame lookup: %s",
                main_tracking_file,
            )

        behavior_candidates: list[Path] = []
        parent_discovery_started = time.perf_counter()
        if timestamps_file.is_file():
            behavior_candidates.append(timestamps_file)
        else:
            behavior_candidates.extend(
                self._discover_behavior_files(
                    search_root=cur_video_folder, video_name=video_name
                )
            )
        parent_discovery_elapsed = time.perf_counter() - parent_discovery_started
        results_discovery_started = time.perf_counter()
        if not timestamps_file.is_file():
            results_dir = getattr(self._window, "video_results_folder", None)
            results_path: Optional[Path] = None
            if results_dir:
                try:
                    results_path = Path(results_dir)
                except (TypeError, ValueError):
                    results_path = None
            if (
                results_path is not None
                and results_path.is_dir()
                and results_path != cur_video_folder
            ):
                behavior_candidates.extend(
                    self._discover_behavior_files(
                        search_root=results_path,
                        video_name=video_name,
                        allow_directory_scan=False,
                    )
                )
        results_discovery_elapsed = time.perf_counter() - results_discovery_started

        seen_paths: set[Path] = set()
        deduped_behavior_candidates: list[Path] = []
        for candidate in behavior_candidates:
            if candidate in seen_paths:
                continue
            seen_paths.add(candidate)
            deduped_behavior_candidates.append(candidate)

        total_elapsed = time.perf_counter() - setup_started
        if total_elapsed >= 0.25:
            logger.info(
                "Tracking sidecar setup completed in %.3fs "
                "(reset=%.3fs, parent_discovery=%.3fs, results_checks=%.3fs).",
                total_elapsed,
                reset_elapsed,
                parent_discovery_elapsed,
                results_discovery_elapsed,
            )

        return (
            video_name,
            deduped_behavior_candidates,
            labels_file_path if labels_file_path.is_file() else None,
        )

    @staticmethod
    def _extract_behavior_rows_from_dataframe(
        df_behaviors: "pd.DataFrame",
    ) -> list[tuple[Optional[float], float, Optional[str], str, str]]:
        rows: list[tuple[Optional[float], float, Optional[str], str, str]] = []
        for payload in df_behaviors.to_dict(orient="records"):
            raw_timestamp = payload.get("Recording time")
            raw_event = payload.get("Event")
            raw_behavior = payload.get("Behavior")
            raw_subject = payload.get("Subject")
            raw_trial_time = payload.get("Trial time")

            if (
                is_missing_value(raw_timestamp)
                or is_missing_value(raw_event)
                or is_missing_value(raw_behavior)
            ):
                continue

            event_label = str(raw_event).strip()
            behavior = str(raw_behavior).strip()
            if not event_label or not behavior:
                continue

            try:
                timestamp_value = float(raw_timestamp)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(timestamp_value):
                continue

            trial_time_value: Optional[float] = None
            if raw_trial_time is not None and pd.notna(raw_trial_time):
                try:
                    parsed_trial = float(raw_trial_time)
                    if math.isfinite(parsed_trial):
                        trial_time_value = parsed_trial
                except (TypeError, ValueError):
                    trial_time_value = None

            subject_value = None
            if raw_subject is not None and pd.notna(raw_subject):
                subject_value = str(raw_subject)

            rows.append(
                (
                    trial_time_value,
                    timestamp_value,
                    subject_value,
                    behavior,
                    event_label,
                )
            )
        return rows

    @classmethod
    def _build_sidecar_payload(
        cls,
        *,
        behavior_candidates: list[Path],
        labels_file_path: Optional[Path],
        annotation_store_path: Optional[Path] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        payload: dict = {
            "loaded_behavior": False,
            "behavior_source": None,
            "behavior_rows": None,
            "fallback_behavior_path": None,
            "labels_df": None,
            "store_behavior_scanned": False,
            "store_behavior_records": None,
        }
        required_columns = {"Recording time", "Event", "Behavior"}
        for candidate in list(behavior_candidates or []):
            if cancel_event is not None and cancel_event.is_set():
                return payload
            try:
                if candidate.stat().st_size > 8 * 1024 * 1024:
                    logger.info(
                        "Skipping large CSV during behavior discovery: %s", candidate
                    )
                    continue
            except (OSError, AttributeError, TypeError, ValueError):
                logger.debug(
                    "Failed to stat behavior CSV candidate %s",
                    candidate,
                    exc_info=True,
                )

            try:
                logger.info("Loading behavior data from: %s", candidate)
                df_behaviors = pd.read_csv(candidate)
            except Exception as exc:
                logger.error("Failed to read behavior data from %s: %s", candidate, exc)
                continue

            if required_columns.issubset(df_behaviors.columns):
                payload["behavior_rows"] = cls._extract_behavior_rows_from_dataframe(
                    df_behaviors
                )
                payload["behavior_source"] = str(candidate)
                payload["fallback_behavior_path"] = None
                payload["loaded_behavior"] = True
                break

            # Remember the first non-standard CSV (e.g. DLC / BORIS) as fallback,
            # but keep checking remaining candidates so a canonical behavior CSV
            # later in the list still wins.
            if payload["fallback_behavior_path"] is None:
                payload["fallback_behavior_path"] = str(candidate)

        if cancel_event is not None and cancel_event.is_set():
            return payload

        if labels_file_path is not None and labels_file_path.is_file():
            try:
                labels_df = pd.read_csv(labels_file_path)
                if (
                    "frame_number" not in labels_df.columns
                    and "Unnamed: 0" in labels_df.columns
                ):
                    labels_df.rename(
                        columns={"Unnamed: 0": "frame_number"}, inplace=True
                    )
                payload["labels_df"] = labels_df
            except Exception as exc:
                logger.error(
                    "Failed to load labels data from %s: %s", labels_file_path, exc
                )

        if cancel_event is not None and cancel_event.is_set():
            return payload

        if annotation_store_path is not None and annotation_store_path.is_file():
            try:
                from annolid.gui.behavior_controller import BehaviorController
                from annolid.infrastructure import AnnotationStore

                store = AnnotationStore(annotation_store_path)
                if (
                    not payload["loaded_behavior"]
                    and not payload["fallback_behavior_path"]
                ):
                    payload["store_behavior_records"] = (
                        BehaviorController.extract_behavior_records_from_store(store)
                    )
                    payload["store_behavior_scanned"] = True
                else:
                    # Pre-warm the binary frame-offset index off the UI thread so
                    # frame lookups and scrubbing do not stall on large NDJSON stores.
                    store.prewarm_index()
            except Exception as exc:
                logger.debug(
                    "Background annotation-store behavior/index scan failed for %s: %s",
                    annotation_store_path,
                    exc,
                )

        return payload

    def _build_tracking_frame_slices(
        self, df: "pd.DataFrame"
    ) -> dict[int, tuple[int, int]]:
        if "frame_number" not in df.columns or df.empty:
            return {}

        try:
            frame_series = df["frame_number"]
            if not frame_series.is_monotonic_increasing:
                return {}
            frame_values = frame_series.to_numpy()
        except Exception:
            logger.debug(
                "Falling back from monotonic slice index for tracking table",
                exc_info=True,
            )
            return {}

        if len(frame_values) == 0:
            return {}

        change_points = [0]
        try:
            change_points.extend(
                int(idx) + 1
                for idx in (frame_values[1:] != frame_values[:-1]).nonzero()[0]
            )
        except Exception:
            logger.debug(
                "Failed computing frame change points for tracking slice index",
                exc_info=True,
            )
            return {}
        change_points.append(len(frame_values))

        frame_slices: dict[int, tuple[int, int]] = {}
        for start, end in zip(change_points[:-1], change_points[1:]):
            frame_key = self._coerce_frame_key(
                frame_values[start], require_integral=True
            )
            if frame_key is None or frame_key in frame_slices:
                return {}
            frame_slices[frame_key] = (int(start), int(end))
        return frame_slices

    def _build_tracking_frame_index(
        self, df: "pd.DataFrame"
    ) -> dict[int, tuple[int, ...]]:
        if "frame_number" not in df.columns or df.empty:
            return {}

        try:
            grouped = df.groupby("frame_number", sort=False).indices
        except Exception:
            logger.debug(
                "Failed building grouped tracking frame index",
                exc_info=True,
            )
            return {}

        frame_indices: dict[int, tuple[int, ...]] = {}
        for frame_number, indices in grouped.items():
            frame_key = self._coerce_frame_key(frame_number)
            if frame_key is None:
                continue
            try:
                idx_tuple = tuple(int(idx) for idx in indices)
            except Exception:
                continue
            existing = frame_indices.get(frame_key)
            frame_indices[frame_key] = (
                existing + idx_tuple if existing is not None else idx_tuple
            )
        return frame_indices

    def _active_annotation_store_path(self) -> Optional[Path]:
        results_dir = getattr(self._window, "video_results_folder", None)
        if not results_dir:
            return None
        try:
            folder = Path(results_dir)
            store_path = folder / f"{folder.name}_annotations.ndjson"
            return store_path if store_path.is_file() else None
        except Exception:
            return None

    def load_tracking_results(
        self, cur_video_folder: Path, video_filename: str
    ) -> None:
        self._cancel_sidecar_worker()
        video_name, behavior_candidates, labels_file_path = (
            self._build_tracking_context(cur_video_folder, video_filename)
        )
        annotation_store_path = self._active_annotation_store_path()
        payload = self._build_sidecar_payload(
            behavior_candidates=behavior_candidates,
            labels_file_path=labels_file_path,
            annotation_store_path=annotation_store_path,
        )
        self._apply_sidecar_payload(
            payload=payload,
            video_name=video_name,
            behavior_candidates=behavior_candidates,
        )

    def load_tracking_results_async(
        self, cur_video_folder: Path, video_filename: str
    ) -> None:
        self._cancel_sidecar_worker()
        video_name, behavior_candidates, labels_file_path = (
            self._build_tracking_context(cur_video_folder, video_filename)
        )
        annotation_store_path = self._active_annotation_store_path()
        request_token = (
            f"{Path(video_filename).resolve()}|{time.time_ns()}"
            if video_filename
            else str(time.time_ns())
        )
        self._sidecar_request_token = request_token
        self._sidecar_video_name = video_name
        self._sidecar_behavior_candidates = list(behavior_candidates)

        # If no sidecars or annotation store exist, avoid spinning a thread.
        if (
            not behavior_candidates
            and labels_file_path is None
            and annotation_store_path is None
        ):
            self._sidecar_request_token = ""
            self._apply_sidecar_payload(
                payload={},
                video_name=video_name,
                behavior_candidates=behavior_candidates,
            )
            return

        thread = configure_worker_thread_stack(QtCore.QThread())
        worker = _TrackingSidecarWorker(
            request_token=request_token,
            behavior_candidates=behavior_candidates,
            labels_file_path=labels_file_path,
            annotation_store_path=annotation_store_path,
        )
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        worker.finished.connect(
            self._sidecar_callbacks.on_finished,
            QtCore.Qt.QueuedConnection,
        )
        worker.failed.connect(
            self._sidecar_callbacks.on_failed,
            QtCore.Qt.QueuedConnection,
        )
        worker.done.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._sidecar_worker = worker
        self._sidecar_thread = thread
        thread.start()

    def _cleanup_sidecar_worker_handles(self) -> None:
        self._sidecar_worker = None
        self._sidecar_thread = None

    def _handle_sidecar_worker_finished(
        self,
        *,
        payload: dict,
        request_token: str,
    ) -> None:
        if str(request_token) != str(self._sidecar_request_token):
            return
        if not self._is_window_alive():
            self._cleanup_sidecar_worker_handles()
            self._sidecar_request_token = ""
            return
        self._cleanup_sidecar_worker_handles()
        self._sidecar_request_token = ""
        video_name = str(self._sidecar_video_name or "")
        behavior_candidates = list(self._sidecar_behavior_candidates or [])
        self._sidecar_video_name = ""
        self._sidecar_behavior_candidates = []
        self._apply_sidecar_payload(
            payload=payload,
            video_name=video_name,
            behavior_candidates=behavior_candidates,
        )

    def _handle_sidecar_worker_failed(
        self,
        *,
        error_text: str,
        request_token: str,
    ) -> None:
        if str(request_token) != str(self._sidecar_request_token):
            return
        if not self._is_window_alive():
            self._cleanup_sidecar_worker_handles()
            self._sidecar_request_token = ""
            return
        logger.error("Background tracking sidecar load failed: %s", error_text)
        self._cleanup_sidecar_worker_handles()
        self._sidecar_request_token = ""
        video_name = str(self._sidecar_video_name or "")
        behavior_candidates = list(self._sidecar_behavior_candidates or [])
        self._sidecar_video_name = ""
        self._sidecar_behavior_candidates = []
        self._apply_sidecar_payload(
            payload={},
            video_name=video_name,
            behavior_candidates=behavior_candidates,
        )

    def _apply_behavior_rows(
        self,
        rows: list[tuple[Optional[float], float, Optional[str], str, str]],
    ) -> None:
        w = self._window
        raw_fps = getattr(w, "fps", None)
        fps = (
            float(raw_fps)
            if isinstance(raw_fps, (int, float))
            and math.isfinite(float(raw_fps))
            and float(raw_fps) > 0.0
            else 29.97
        )
        valid_rows: list[tuple[Optional[float], float, Optional[str], str, str]] = []
        for row in rows:
            if not isinstance(row, tuple) or len(row) < 5:
                continue
            trial_t, ts, subj, beh, ev = row[:5]
            try:
                ts_val = float(ts)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(ts_val):
                continue
            trial_val: Optional[float] = None
            if trial_t is not None and not is_missing_value(trial_t):
                try:
                    parsed_t = float(trial_t)
                    if math.isfinite(parsed_t):
                        trial_val = parsed_t
                except (TypeError, ValueError):
                    trial_val = None
            beh_str = str(beh).strip() if not is_missing_value(beh) else ""
            ev_str = str(ev).strip() if not is_missing_value(ev) else ""
            if not beh_str or not ev_str:
                continue
            valid_rows.append((trial_val, ts_val, subj, beh_str, ev_str))

        def time_to_frame(time_value: float) -> int:
            return int(round(float(time_value) * float(fps)))

        # Read-only sidecar open should not rewrite/bloat *_annotations.ndjson on disk.
        try:
            w.behavior_controller.load_events_from_rows(
                valid_rows,
                time_to_frame=time_to_frame,
                persist=False,
            )
        except TypeError:
            w.behavior_controller.load_events_from_rows(
                valid_rows,
                time_to_frame=time_to_frame,
            )
        w.behavior_controller.attach_slider(w.seekbar)
        w.behavior_log_widget.set_events(
            list(w.behavior_controller.iter_events()),
            fps=fps,
        )
        current_flags = dict(w.pinned_flags or {})
        for behavior in w.behavior_controller.behavior_names:
            current_flags[str(behavior)] = False
        w.loadFlags(current_flags)

    def _fallback_load_behavior_from_store(
        self,
        *,
        preloaded_records: Optional[dict] = None,
        store_already_scanned: bool = False,
    ) -> bool:
        w = self._window
        if store_already_scanned and not preloaded_records:
            return False
        try:
            if preloaded_records is not None:
                try:
                    w.behavior_controller.load_events_from_store(
                        preloaded_records=preloaded_records
                    )
                except TypeError:
                    w.behavior_controller.load_events_from_store()
            else:
                w.behavior_controller.load_events_from_store()
        except Exception as exc:
            logger.debug(
                "Failed to load behavior events from annotation store: %s", exc
            )
            return False

        if not w.behavior_controller.events_count:
            return False
        w.behavior_controller.attach_slider(w.seekbar)
        fps_for_log = w.fps if w.fps and w.fps > 0 else 29.97
        w.behavior_log_widget.set_events(
            list(w.behavior_controller.iter_events()),
            fps=fps_for_log,
        )
        current_flags = dict(w.pinned_flags or {})
        for behavior in w.behavior_controller.behavior_names:
            current_flags[str(behavior)] = False
        w.loadFlags(current_flags)
        return True

    def _apply_sidecar_payload(
        self,
        *,
        payload: dict,
        video_name: str,
        behavior_candidates: list[Path],
    ) -> None:
        w = self._window
        loaded_behavior = False
        behavior_rows = payload.get("behavior_rows")
        behavior_source = payload.get("behavior_source")
        fallback_behavior_path = payload.get("fallback_behavior_path")

        if isinstance(behavior_rows, list):
            if behavior_source:
                logger.info("Loaded behavior rows from: %s", behavior_source)
            self._apply_behavior_rows(behavior_rows)
            loaded_behavior = True
        elif fallback_behavior_path:
            before_events = int(getattr(w.behavior_controller, "events_count", 0) or 0)
            before_dlc = getattr(w, "_df_deeplabcut", None)
            try:
                logger.info("Loading behavior data from: %s", fallback_behavior_path)
                try:
                    ret = w._load_behavior(str(fallback_behavior_path), persist=False)
                except TypeError:
                    ret = w._load_behavior(str(fallback_behavior_path))
                after_events = int(
                    getattr(w.behavior_controller, "events_count", 0) or 0
                )
                after_dlc = getattr(w, "_df_deeplabcut", None)
                loaded_behavior = bool(
                    ret is True
                    or after_events > before_events
                    or (after_dlc is not None and after_dlc is not before_dlc)
                )
            except Exception as exc:
                logger.error(
                    "Failed to load behavior data from %s: %s",
                    fallback_behavior_path,
                    exc,
                )

        if not loaded_behavior and behavior_candidates:
            logger.warning(
                "Behavior CSV files were discovered for '%s' but could not be loaded.",
                video_name,
            )
        elif not behavior_candidates:
            logger.debug(
                "No behavior CSV detected for '%s'. Looking for '%s' or similarly named files.",
                video_name,
                f"{video_name}_timestamps.csv",
            )

        if not loaded_behavior:
            self._fallback_load_behavior_from_store(
                preloaded_records=payload.get("store_behavior_records"),
                store_already_scanned=bool(payload.get("store_behavior_scanned")),
            )

        labels_df = payload.get("labels_df")
        if labels_df is not None and is_tabular_table(labels_df):
            w._labels_df = labels_df
            if self._tracking_df is None and self._tracking_csv_path is None:
                w._df = labels_df

        apply_pending_store = getattr(
            w, "_apply_pending_initial_store_enrichment", None
        )
        if callable(apply_pending_store):
            try:
                apply_pending_store()
            except Exception:
                logger.debug(
                    "Failed applying deferred initial store enrichment.",
                    exc_info=True,
                )
