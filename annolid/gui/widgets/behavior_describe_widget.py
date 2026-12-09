"""Widget orchestrating the Caption-panel describe-behavior workflow."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from qtpy import QtCore, QtWidgets
from qtpy.QtWidgets import QLabel, QVBoxLayout

from annolid.behavior import prompting as behavior_prompting
from annolid.behavior.describe_timeline import (
    BEHAVIOR_SEGMENT_LABELS_SUFFIX,
    DEFAULT_BEHAVIOR_SAMPLE_COUNT,
    DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
    DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
    TIMELINE_CONFIRM_THRESHOLD_WINDOWS,
    TIMELINE_IMAGE_FORMAT,
    TIMELINE_JPEG_QUALITY,
    TIMELINE_SIDECAR_SUFFIX,
    TIMELINE_SIDECAR_VERSION,
    TIMESTAMP_CSV_SUFFIX,
    build_timeline_intervals,
    infer_behavior_label_from_description,
    load_timeline_from_disk,
    parse_timestamped_descriptions,
    sample_uniform_frame_indices,
    save_timeline_segment_log,
    save_timeline_sidecar,
    save_timeline_timestamp_csv,
    timeline_behavior_log_json_path,
    timeline_sidecar_path,
    timeline_timestamp_csv_path,
)
from annolid.behavior.segment_labeling import infer_behavior_subject_term
from annolid.core.media.video import CV2Video
from annolid.data.videos import extract_frames_from_video
from annolid.gui.widgets.behavior_describe_tasks import (
    BehaviorNarrativeTask,
    BehaviorTimelineTask,
    _register_widget_namespace,
)
from annolid.gui.widgets.behavior_segment_dialog import BehaviorSegmentDialog
from annolid.jobs.tracking_jobs import TrackingSegment
from annolid.services.caption_service import (
    CaptionCancelledError,
    describe_behavior_frames_with_provider,
)

if TYPE_CHECKING:
    from annolid.gui.widgets.caption import CaptionWidget

logger = logging.getLogger(__name__)

_register_widget_namespace(globals())

SEGMENT_PRE_EXTRACT_LIMIT = 8


@dataclass(frozen=True)
class BehaviorDescribeRequest:
    mode: str  # "summary" | "timeline"
    descriptor: str
    prompt: str
    video_description: str
    instance_count: Optional[int]
    experiment_context: str
    behavior_definitions: str
    focus_points: str
    start_time: QtCore.QTime
    end_time: QtCore.QTime
    start_frame: Optional[int]
    end_frame: Optional[int]
    sample_count: int
    timeline_step_seconds: int
    timeline_batch_size: int
    subject_term: str = "animal"
    overwrite_existing: bool = False


class BehaviorDescribeWidget(QtWidgets.QWidget):
    """Encapsulates the describe-behavior workflow and UI inside CaptionWidget."""

    def __init__(self, caption_widget: "CaptionWidget") -> None:
        super().__init__(caption_widget)
        self._caption = caption_widget
        self._behavior_buffer: str = ""
        self._caption_before_run: str = ""
        self._behavior_segment_notes: str = ""
        self._behavior_video_description: str = ""
        self._behavior_instance_count: Optional[int] = None
        self._behavior_experiment_context: str = ""
        self._behavior_definitions: str = ""
        self._behavior_focus_points: str = ""
        self._behavior_subject_term: str = ""
        self._segment_snapshot_paths: List[str] = []
        self._segment_snapshot_dirs: List[str] = []
        self._segment_snapshots: Dict[int, List[str]] = {}
        self._segment_snapshot_sample_count: Dict[int, int] = {}
        self._video_duration_ms: int = 0
        self._video_path: Optional[str] = None
        self._video_fps: float = 0.0
        self._video_num_frames: int = 0
        self._video_segments: List[TrackingSegment] = []
        self._last_segment_selection: Optional[int] = None
        self._pending_segment_extract: bool = False
        self._sample_count: int = DEFAULT_BEHAVIOR_SAMPLE_COUNT
        self._current_frame: Optional[int] = None
        self._timeline_intervals: List[Dict[str, Any]] = []
        self._timeline_interval_starts: List[int] = []
        self._timeline_points_by_timestamp: Dict[str, Dict[str, Any]] = {}
        self._timeline_loaded_video_path: Optional[str] = None
        self._timeline_synced_timestamps: set[str] = set()
        self._active_task: Optional[Any] = None
        self._run_counter: int = 0
        self._active_run_id: int = 0
        self._last_completion_status: str = ""
        self._last_completion_status_level: str = "info"

        self._button = caption_widget.create_button(
            icon_name="dialog-information",
            color="#7c3aed",
            hover_color="#6d28d9",
        )
        self._button.setToolTip(
            "Describe behavior from a segment, or generate a per-step timeline over long ranges."
        )
        self._label = QLabel("Behavior")
        self._label.setObjectName("captionActionLabel")
        self._label.setAlignment(QtCore.Qt.AlignCenter)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._button, alignment=QtCore.Qt.AlignCenter)
        layout.addWidget(self._label, alignment=QtCore.Qt.AlignCenter)
        self.setLayout(layout)

        self._button.clicked.connect(self._on_behavior_describe_clicked)
        self._set_idle_label()

    def is_running(self) -> bool:
        """Return True while a behavior narrative or timeline task is active."""
        return self._active_task is not None

    def cancel_active_run(self) -> bool:
        """Cooperatively cancel an in-flight behavior task."""
        task = self._active_task
        if task is None:
            return False
        cancel_fn = getattr(task, "request_cancel", None)
        if callable(cancel_fn):
            cancel_fn()
            return True
        return False

    def shutdown(self) -> None:
        """Cancel active tasks and remove temporary segment snapshots."""
        self.cancel_active_run()
        self._cleanup_segment_snapshots()

    def set_sample_count(self, n: int) -> None:
        """Set the number of frames to sample from a segment."""
        try:
            n = int(n)
        except Exception:
            n = DEFAULT_BEHAVIOR_SAMPLE_COUNT
        self._sample_count = max(1, n)

    def set_current_frame(self, frame_index: Optional[int]) -> None:
        """Record the app's current frame so the dialog and timeline caption stay synced."""
        if frame_index is None:
            self._current_frame = None
            return
        try:
            frame_index = int(frame_index)
        except Exception:
            return
        if frame_index < 0:
            return
        self._current_frame = frame_index
        self._apply_timeline_description_for_frame(frame_index)

    def set_video_context(
        self,
        video_path: Optional[str],
        fps: Optional[float],
        num_frames: Optional[int],
    ) -> None:
        normalized_fps = float(fps or 0.0)
        normalized_frames = int(num_frames or 0)
        if (
            video_path == self._video_path
            and normalized_fps == self._video_fps
            and normalized_frames == self._video_num_frames
            and (not video_path or self._timeline_loaded_video_path == video_path)
        ):
            return

        self._video_path = video_path
        self._video_fps = normalized_fps
        self._video_num_frames = normalized_frames
        if self._video_fps > 0 and self._video_num_frames > 0:
            self._video_duration_ms = int(
                (self._video_num_frames / self._video_fps) * 1000
            )
        else:
            self._video_duration_ms = 0
        self._cleanup_segment_snapshots()
        logger.info(
            "BehaviorDescribeWidget context updated: path=%s fps=%s frames=%s",
            video_path,
            self._video_fps,
            self._video_num_frames,
        )
        if not video_path:
            self._clear_timeline_cache()
            self.set_video_segments([])
        else:
            self._load_timeline_from_sidecar()
            if self._timeline_intervals:
                applied = False
                if self._current_frame is not None:
                    applied = self._apply_timeline_description_for_frame(
                        self._current_frame
                    )
                if not applied:
                    self._apply_timeline_description_for_frame(0)

    def set_video_segments(
        self, segments: Optional[Sequence["TrackingSegment"]]
    ) -> None:
        self._video_segments = list(segments or [])
        self._set_idle_label()
        self._last_segment_selection = 0 if self._video_segments else None
        # Defer frame decoding until the user explicitly launches behavior description
        # so opening a video with defined segments never stalls the GUI thread.
        self._pending_segment_extract = False
        logger.info(
            "BehaviorDescribeWidget loaded %s predefined segments for current video.",
            len(self._video_segments),
        )

    def _should_pre_extract_segments(self) -> bool:
        return len(self._video_segments) <= SEGMENT_PRE_EXTRACT_LIMIT

    def _pre_extract_segment_snapshots(self) -> None:
        """Explicitly pre-extract snapshots when requested by legacy callers."""
        self._cleanup_segment_snapshots()
        if (
            not self._video_path
            or not self._video_segments
            or self._video_fps <= 0
            or self._video_num_frames <= 0
        ):
            return
        self._segment_snapshots = {}
        for idx, segment in enumerate(self._video_segments):
            start_time = self._frame_to_time(segment.segment_start_frame)
            end_time = self._frame_to_time(segment.segment_end_frame + 1)
            frames = self._segment_frame_indices(
                start_time,
                end_time,
                segment.segment_start_frame,
                segment.segment_end_frame,
                self._sample_count,
            )
            if not frames:
                continue
            snapshot_dir = self._create_snapshot_dir(min(frames), max(frames))
            try:
                pattern = f"{Path(self._video_path).stem}_{{frame:09d}}.png"
                images = extract_frames_from_video(
                    self._video_path,
                    snapshot_dir,
                    frame_indices=frames,
                    name_pattern=pattern,
                )
                if images:
                    self._segment_snapshot_dirs.append(snapshot_dir)
                    self._segment_snapshot_paths.extend(images)
                    self._segment_snapshots[idx] = images
                    self._segment_snapshot_sample_count[idx] = self._sample_count
                else:
                    shutil.rmtree(snapshot_dir, ignore_errors=True)
            except Exception as exc:
                logger.warning("Failed to extract frames for segment %s: %s", idx, exc)
                shutil.rmtree(snapshot_dir, ignore_errors=True)

    def _create_snapshot_dir(self, seg_start_frame: int, seg_end_frame: int) -> str:
        temp_dir = tempfile.mkdtemp(
            prefix=f"annolid_segment_{seg_start_frame}_{seg_end_frame}_"
        )
        logger.info("BehaviorDescribeWidget snapshot directory (temp): %s", temp_dir)
        return temp_dir

    def _cleanup_segment_snapshots(self) -> None:
        for dir_path in self._segment_snapshot_dirs:
            shutil.rmtree(dir_path, ignore_errors=True)
        self._segment_snapshot_dirs.clear()
        self._segment_snapshot_paths.clear()
        self._segment_snapshots.clear()
        self._segment_snapshot_sample_count.clear()

    def _clear_timeline_cache(self) -> None:
        self._set_timeline_intervals([])
        self._timeline_points_by_timestamp = {}
        self._timeline_loaded_video_path = None
        self._timeline_synced_timestamps = set()

    def _set_timeline_intervals(self, intervals: Sequence[Dict[str, Any]]) -> None:
        ordered = sorted(
            list(intervals),
            key=lambda item: int(item.get("start_frame", 0)),
        )
        self._timeline_intervals = ordered
        self._timeline_interval_starts = [
            int(item.get("start_frame", 0)) for item in ordered
        ]

    def _set_timeline_points(
        self, points: Sequence[Dict[str, Any]], end_frame: int
    ) -> None:
        mapping: Dict[str, Dict[str, Any]] = {}
        cleaned_points: List[Dict[str, Any]] = []
        for point in points:
            if not isinstance(point, dict):
                continue
            ts = str(point.get("timestamp", "")).strip()
            desc = str(point.get("description", "")).strip()
            if not ts:
                continue
            try:
                frame = int(point.get("frame"))
            except Exception:
                continue
            row = {"frame": frame, "timestamp": ts, "description": desc}
            mapping[ts] = row
            cleaned_points.append(row)
        cleaned_points.sort(
            key=lambda item: (int(item["frame"]), str(item["timestamp"]))
        )
        self._timeline_points_by_timestamp = mapping
        self._timeline_synced_timestamps = set(mapping.keys())
        intervals = self._build_timeline_intervals(
            points=cleaned_points, end_frame=end_frame
        )
        self._set_timeline_intervals(intervals)

    def _timeline_sidecar_path(self) -> Optional[Path]:
        return timeline_sidecar_path(self._video_path)

    def _timeline_timestamp_csv_path(self) -> Optional[Path]:
        return timeline_timestamp_csv_path(self._video_path)

    def _timeline_behavior_log_json_path(self) -> Optional[Path]:
        return timeline_behavior_log_json_path(self._video_path)

    def _load_timeline_from_sidecar(self) -> None:
        self._clear_timeline_cache()
        if not self._video_path:
            return
        mapping, intervals = load_timeline_from_disk(
            self._video_path,
            fps=self._video_fps,
            num_frames=self._video_num_frames,
        )
        if mapping:
            self._timeline_points_by_timestamp = mapping
            self._timeline_synced_timestamps = set(mapping.keys())
        if intervals:
            self._set_timeline_intervals(intervals)
            self._timeline_loaded_video_path = self._video_path
            logger.info(
                "BehaviorDescribeWidget loaded %s timeline intervals for %s",
                len(intervals),
                self._video_path,
            )

    def _save_timeline_to_sidecar(
        self,
        *,
        intervals: Sequence[Dict[str, Any]],
        points: Sequence[Dict[str, Any]],
        end_frame: int,
        step_seconds: int,
        prompt: str,
    ) -> None:
        save_timeline_sidecar(
            self._video_path,
            fps=self._video_fps,
            num_frames=self._video_num_frames,
            intervals=intervals,
            points=points,
            end_frame=end_frame,
            step_seconds=step_seconds,
            prompt=prompt,
        )

    def _save_timeline_to_timestamp_csv(
        self, intervals: Sequence[Dict[str, Any]]
    ) -> None:
        save_timeline_timestamp_csv(
            self._video_path,
            intervals,
            fps=self._video_fps,
            subject="Subject 1",
        )

    @staticmethod
    def _safe_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except Exception:
            return int(default)

    def _known_behavior_labels(self, host: object) -> List[str]:
        labels: List[str] = []
        list_catalog = getattr(host, "list_behavior_catalog", None)
        if callable(list_catalog):
            try:
                payload = dict(list_catalog() or {})
                for item in list(payload.get("behavior_catalog") or []):
                    if not isinstance(item, dict):
                        continue
                    for key in ("name", "code"):
                        value = str(item.get(key) or "").strip()
                        if value:
                            labels.append(value)
            except (RuntimeError, TypeError, ValueError, KeyError, AttributeError):
                logger.debug(
                    "Failed reading behavior catalog labels from host", exc_info=True
                )
        behavior_controller = getattr(host, "behavior_controller", None)
        names_attr = getattr(behavior_controller, "behavior_names", None)
        if names_attr is not None:
            try:
                names = names_attr() if callable(names_attr) else names_attr
                labels.extend(
                    [str(name).strip() for name in names if str(name).strip()]
                )
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed reading behavior_names from behavior controller",
                    exc_info=True,
                )
        deduped: List[str] = []
        seen: set[str] = set()
        for label in labels:
            lowered = label.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            deduped.append(label)
        return deduped

    @staticmethod
    def _infer_behavior_from_description(
        description: str, candidates: Sequence[str]
    ) -> str:
        return infer_behavior_label_from_description(description, candidates)

    def _sync_point_to_annolid_gui(
        self,
        point: Dict[str, Any],
        *,
        next_frame: Optional[int],
        step_seconds: int,
    ) -> None:
        timestamp = str(point.get("timestamp", "")).strip()
        if not timestamp or timestamp in self._timeline_synced_timestamps:
            return
        description = str(point.get("description", "")).strip()
        if not description:
            return
        try:
            start_frame = int(point.get("frame"))
        except Exception:
            return
        if start_frame < 0:
            return

        self._timeline_synced_timestamps.add(timestamp)
        end_frame = int(start_frame)
        if next_frame is not None:
            try:
                next_frame_int = int(next_frame)
            except Exception:
                next_frame_int = start_frame
            if next_frame_int > start_frame:
                end_frame = max(start_frame, next_frame_int - 1)
        elif self._video_fps > 0 and step_seconds > 0:
            span = max(1, int(round(float(step_seconds) * float(self._video_fps))))
            end_frame = min(
                max(0, self._video_num_frames - 1),
                max(start_frame, start_frame + span - 1),
            )

        host = self._host_window()
        if host is None:
            return

        behavior_name = str(
            point.get("behavior_label") or point.get("label") or ""
        ).strip()
        if not behavior_name:
            behavior_name = self._infer_behavior_from_description(
                description,
                self._known_behavior_labels(host),
            )
        if not behavior_name:
            return

        behavior_controller = getattr(host, "behavior_controller", None)
        if behavior_controller is not None:
            create_interval = getattr(behavior_controller, "create_interval", None)
            if callable(create_interval):
                try:
                    create_interval(
                        behavior=str(behavior_name),
                        start_frame=int(start_frame),
                        end_frame=int(end_frame),
                        subject="Agent",
                        timestamp_provider=(
                            lambda frame: float(frame) / float(self._video_fps)
                            if self._video_fps > 0
                            else None
                        ),
                    )
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "Failed creating behavior interval in behavior controller",
                        exc_info=True,
                    )
            add_mark = getattr(behavior_controller, "add_generic_mark", None)
            if callable(add_mark):
                try:
                    add_mark(
                        int(start_frame),
                        mark_type="prediction_progress",
                        color="dodgerblue",
                    )
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "Failed adding prediction progress mark in behavior controller",
                        exc_info=True,
                    )

        refresh_log = getattr(host, "_refresh_behavior_log", None)
        if callable(refresh_log):
            try:
                refresh_log()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug("Failed refreshing behavior log widget", exc_info=True)
        timeline_panel = getattr(host, "timeline_panel", None)
        timeline_visible = False
        if timeline_panel is not None:
            is_visible = getattr(timeline_panel, "isVisible", None)
            if callable(is_visible):
                try:
                    timeline_visible = bool(is_visible())
                except Exception:
                    timeline_visible = False
        if timeline_panel is not None and timeline_visible:
            refresh_timeline = getattr(
                timeline_panel, "refresh_from_behavior_controller", None
            )
            if callable(refresh_timeline):
                try:
                    refresh_timeline()
                except (RuntimeError, TypeError, AttributeError):
                    logger.debug(
                        "Failed refreshing timeline panel from behavior controller",
                        exc_info=True,
                    )

    def _save_timeline_behavior_segment_log(
        self,
        *,
        intervals: Sequence[Dict[str, Any]],
        step_seconds: int,
        prompt: str,
        evaluated_segments: int,
        skipped_segments: int,
    ) -> Optional[Path]:
        host = self._host_window()
        known_labels = self._known_behavior_labels(host) if host is not None else []
        return save_timeline_segment_log(
            self._video_path,
            fps=self._video_fps,
            intervals=intervals,
            step_seconds=step_seconds,
            prompt=prompt,
            evaluated_segments=evaluated_segments,
            skipped_segments=skipped_segments,
            known_labels=known_labels,
        )

    @staticmethod
    def _parse_timestamped_descriptions(text: str) -> Dict[str, str]:
        return parse_timestamped_descriptions(text)

    @staticmethod
    def _build_timeline_intervals(
        *,
        points: Sequence[Dict[str, Any]],
        end_frame: int,
    ) -> List[Dict[str, Any]]:
        return build_timeline_intervals(points=points, end_frame=end_frame)

    def _timeline_interval_for_frame(
        self, frame_index: int
    ) -> Optional[Dict[str, Any]]:
        if not self._timeline_intervals or not self._timeline_interval_starts:
            return None
        pos = bisect_right(self._timeline_interval_starts, frame_index) - 1
        if pos < 0:
            return None
        interval = self._timeline_intervals[pos]
        if interval["start_frame"] <= frame_index <= interval["end_frame"]:
            return interval
        return None

    def _apply_timeline_description_for_frame(self, frame_index: int) -> bool:
        if frame_index is None or frame_index < 0:
            return False
        interval = self._timeline_interval_for_frame(frame_index)
        if not interval:
            return False
        description = str(interval.get("description", "")).strip()
        if not description:
            return False
        current_text = (self._caption.text_edit.toPlainText() or "").strip()
        if current_text == description:
            return True
        self._caption._allow_empty_caption = True
        self._caption.set_caption(description)
        self._caption._allow_empty_caption = False
        return True

    def apply_timeline_description(
        self,
        frame_index: Optional[int] = None,
        *,
        only_if_empty: bool = False,
    ) -> bool:
        """Try to apply cached timeline description to caption UI."""
        if only_if_empty:
            current_text = (self._caption.text_edit.toPlainText() or "").strip()
            if current_text:
                return False
        target = self._current_frame if frame_index is None else frame_index
        if target is None:
            target = 0
        return self._apply_timeline_description_for_frame(int(target))

    def _sorted_timeline_points(self) -> List[Dict[str, Any]]:
        points = list(self._timeline_points_by_timestamp.values())
        points.sort(
            key=lambda item: (int(item.get("frame", 0)), str(item.get("timestamp", "")))
        )
        return points

    @QtCore.Slot(str)
    def merge_timeline_result(self, payload_json: str) -> None:
        if not payload_json:
            return
        try:
            payload = json.loads(payload_json)
        except Exception:
            return
        if payload.get("video_path") != self._video_path:
            return
        payload_run_id = self._safe_int(payload.get("run_id"), 0)
        if (
            payload_run_id
            and self._active_run_id
            and payload_run_id != self._active_run_id
        ):
            return
        points = payload.get("points") or []
        if not isinstance(points, list):
            return
        try:
            end_frame = int(
                payload.get("end_frame", max(0, self._video_num_frames - 1))
            )
        except Exception:
            end_frame = max(0, self._video_num_frames - 1)

        if bool(payload.get("overwrite_existing", False)):
            merged: Dict[str, Dict[str, Any]] = {}
            self._timeline_synced_timestamps.clear()
        else:
            merged = dict(self._timeline_points_by_timestamp)

        step_seconds = self._safe_int(payload.get("step_seconds", 1), 1)
        payload_next_frame_raw = payload.get("next_frame")
        payload_next_frame: Optional[int] = None
        if str(payload_next_frame_raw or "").strip() != "":
            try:
                payload_next_frame = int(payload_next_frame_raw)
            except Exception:
                payload_next_frame = None

        cleaned_incoming: List[Dict[str, Any]] = []
        for point in points:
            if not isinstance(point, dict):
                continue
            ts = str(point.get("timestamp", "")).strip()
            desc = str(point.get("description", "")).strip()
            if not ts or not desc:
                continue
            try:
                frame = int(point.get("frame"))
            except Exception:
                continue
            cleaned_incoming.append(
                {
                    "frame": frame,
                    "timestamp": ts,
                    "description": desc,
                    "next_frame": point.get("next_frame"),
                    "behavior_label": point.get("behavior_label") or point.get("label"),
                }
            )

        for idx, point in enumerate(cleaned_incoming):
            frame = int(point["frame"])
            ts = str(point["timestamp"])
            desc = str(point["description"])
            merged[ts] = {"frame": frame, "timestamp": ts, "description": desc}

            # Resolve per-point next_frame accurately instead of stretching every point in the batch.
            point_next: Optional[int] = None
            raw_pt_next = point.get("next_frame")
            if str(raw_pt_next or "").strip() != "":
                try:
                    point_next = int(raw_pt_next)
                except Exception:
                    point_next = None
            if point_next is None and idx + 1 < len(cleaned_incoming):
                point_next = int(cleaned_incoming[idx + 1]["frame"])
            elif point_next is None and idx == len(cleaned_incoming) - 1:
                point_next = payload_next_frame

            self._sync_point_to_annolid_gui(
                point,
                next_frame=point_next,
                step_seconds=step_seconds,
            )

        self._timeline_points_by_timestamp = merged
        sorted_points = self._sorted_timeline_points()
        self._set_timeline_points(sorted_points, end_frame=end_frame)
        self._timeline_loaded_video_path = self._video_path
        if self._timeline_intervals:
            prompt_text = str(payload.get("prompt", "")).strip()
            evaluated_segments = self._safe_int(
                payload.get("total_points"),
                self._safe_int(
                    payload.get("evaluated_segments"),
                    len(self._timeline_points_by_timestamp),
                ),
            )
            skipped_segments = self._safe_int(payload.get("skipped_points"), 0)
            self._save_timeline_to_sidecar(
                intervals=self._timeline_intervals,
                points=sorted_points,
                end_frame=end_frame,
                step_seconds=step_seconds,
                prompt=prompt_text,
            )
            log_path = self._save_timeline_behavior_segment_log(
                intervals=self._timeline_intervals,
                step_seconds=step_seconds,
                prompt=prompt_text,
                evaluated_segments=evaluated_segments,
                skipped_segments=skipped_segments,
            )
            if bool(payload.get("final", False)):
                warning_text = str(payload.get("warning") or "").strip()
                csv_path = self._timeline_timestamp_csv_path()
                csv_name = csv_path.name if csv_path is not None else ""
                log_name = log_path.name if log_path is not None else ""
                if warning_text:
                    status_msg = warning_text
                    status_level = "error"
                elif csv_name and log_name:
                    status_msg = (
                        f"Behavior timeline complete ({len(self._timeline_intervals)} segments); "
                        f"saved {csv_name} and {log_name}."
                    )
                    status_level = "info"
                elif csv_name:
                    status_msg = (
                        f"Behavior timeline complete ({len(self._timeline_intervals)} segments); "
                        f"saved {csv_name}."
                    )
                    status_level = "info"
                else:
                    status_msg = f"Behavior timeline complete ({len(self._timeline_intervals)} segments)."
                    status_level = "info"
                self._last_completion_status = status_msg
                self._last_completion_status_level = status_level
                show_status = getattr(self._caption, "show_status", None)
                if callable(show_status):
                    show_status(
                        status_msg,
                        level=status_level,
                        auto_clear_ms=8000 if status_level == "error" else 6000,
                    )
                else:
                    self._label.setText(status_msg)
            if self._current_frame is not None:
                self._apply_timeline_description_for_frame(self._current_frame)

    def _set_idle_label(self) -> None:
        suffix = ""
        if self._video_segments:
            suffix = f" ({len(self._video_segments)})"
        self._label.setText(f"Behavior{suffix}")

    def _ensure_video_context(self) -> None:
        if self._video_path and self._video_fps > 0 and self._video_num_frames > 0:
            return
        if hasattr(self._caption, "video_context"):
            video_path, fps, num_frames = self._caption.video_context()
            logger.info(
                "BehaviorDescribeWidget attempting context rehydrate from caption: path=%s fps=%s frames=%s",
                video_path,
                fps,
                num_frames,
            )
            if video_path:
                self.set_video_context(video_path, fps, num_frames)
                if (
                    self._video_path
                    and self._video_fps > 0
                    and self._video_num_frames > 0
                ):
                    return
        try:
            img_path = getattr(self._caption, "get_image_path", lambda: None)()
        except Exception:
            img_path = None
        if not img_path:
            return
        try:
            from annolid.data import videos as videos_mod

            img_path = Path(img_path)
            base_dir = img_path.parent
            video_stem = base_dir.name
            search_dir = base_dir.parent
            candidates = []
            exts = (".mp4", ".mov", ".avi", ".mkv", ".mpg", ".mpeg", ".m4v")
            for ext in exts:
                cand = search_dir / f"{video_stem}{ext}"
                if cand.exists():
                    candidates.append(cand)
            if not candidates:
                for ext in exts:
                    cand = base_dir / f"{video_stem}{ext}"
                    if cand.exists():
                        candidates.append(cand)
            if not candidates:
                return
            real_video = str(candidates[0])
            try:
                cv2v = videos_mod.CV2Video(real_video)
                try:
                    fps = float(cv2v.get_fps() or 0.0)
                    total = int(cv2v.total_frames() or 0)
                finally:
                    cv2v.release()
            except Exception:
                fps = 0.0
                total = 0
            self.set_video_context(real_video, fps, total)
        except Exception as exc:
            logger.debug("BehaviorDescribeWidget video inference failed: %s", exc)

    def _default_segment_times(self) -> Tuple[QtCore.QTime, QtCore.QTime]:
        start = QtCore.QTime(0, 0, 0)
        if self._video_duration_ms > 0:
            clamped_ms = min(self._video_duration_ms, (24 * 60 * 60 * 1000) - 1)
            end = start.addMSecs(clamped_ms)
        else:
            end = start
        if not end.isValid():
            end = QtCore.QTime(23, 59, 59)
        return start, end

    def _default_subject_term(self) -> str:
        if self._behavior_subject_term:
            return self._behavior_subject_term
        return infer_behavior_subject_term(
            str(self._video_path or ""),
            context_text=" ".join(
                (
                    self._behavior_video_description,
                    self._behavior_experiment_context,
                    self._behavior_definitions,
                    self._behavior_focus_points,
                )
            ),
        )

    def _prompt_behavior_segment(
        self,
    ) -> Optional["BehaviorDescribeRequest"]:
        start_time, end_time = self._default_segment_times()
        default_subject = self._default_subject_term()
        default_descriptor = BehaviorSegmentDialog.compose_descriptor(
            start_time, end_time, self._behavior_segment_notes or ""
        )
        default_prompt = behavior_prompting.build_behavior_narrative_prompt(
            segment_label=default_descriptor,
            subject_term=default_subject,
            video_description=self._behavior_video_description,
            instance_count=self._behavior_instance_count,
            experiment_context=self._behavior_experiment_context,
            behavior_definitions=self._behavior_definitions,
            focus_points=self._behavior_focus_points,
        )
        segment_presets = self._segment_presets()
        initial_index = self._last_segment_selection or 0
        dialog = BehaviorSegmentDialog(
            parent=self._caption,
            start_time=start_time,
            end_time=end_time,
            notes=self._behavior_segment_notes,
            video_description=self._behavior_video_description,
            instance_count=self._behavior_instance_count,
            experiment_context=self._behavior_experiment_context,
            behavior_definitions=self._behavior_definitions,
            focus_points=self._behavior_focus_points,
            subject_term=default_subject,
            prompt_text=default_prompt,
            segment_presets=segment_presets,
            video_fps=self._video_fps,
            total_frames=self._video_num_frames,
            initial_preset_index=initial_index,
            current_frame=self._current_frame,
            sample_count_default=self._sample_count,
            timeline_step_default=DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
            timeline_batch_default=DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
            existing_timeline_count=len(self._timeline_points_by_timestamp),
            provider_name=str(getattr(self._caption, "selected_provider", "") or ""),
            model_name=str(getattr(self._caption, "selected_model", "") or ""),
        )
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None
        self._behavior_segment_notes = dialog.notes()
        self._behavior_video_description = dialog.video_description()
        self._behavior_instance_count = dialog.instance_count()
        self._behavior_experiment_context = dialog.experiment_context()
        self._behavior_definitions = dialog.behavior_definitions()
        self._behavior_focus_points = dialog.focus_points()
        self._behavior_subject_term = dialog.subject_term()
        if segment_presets:
            selected_preset = dialog.selected_preset_index()
            if selected_preset is not None:
                self._last_segment_selection = selected_preset
        descriptor = dialog.segment_descriptor()
        subject_term = dialog.subject_term() or "animal"
        prompt_text = dialog.prompt_text().strip()
        if not prompt_text:
            prompt_text = behavior_prompting.build_behavior_narrative_prompt(
                segment_label=descriptor,
                subject_term=subject_term,
                video_description=dialog.video_description(),
                instance_count=dialog.instance_count(),
                experiment_context=dialog.experiment_context(),
                behavior_definitions=dialog.behavior_definitions(),
                focus_points=dialog.focus_points(),
            )
        return BehaviorDescribeRequest(
            mode=dialog.run_mode(),
            descriptor=descriptor,
            prompt=prompt_text,
            video_description=dialog.video_description(),
            instance_count=dialog.instance_count(),
            experiment_context=dialog.experiment_context(),
            behavior_definitions=dialog.behavior_definitions(),
            focus_points=dialog.focus_points(),
            start_time=dialog.start_time(),
            end_time=dialog.end_time(),
            start_frame=dialog.start_frame_value(),
            end_frame=dialog.end_frame_value(),
            sample_count=dialog.sample_count(),
            timeline_step_seconds=dialog.timeline_step_seconds(),
            timeline_batch_size=dialog.timeline_batch_size(),
            subject_term=subject_term,
            overwrite_existing=dialog.overwrite_existing(),
        )

    def _segment_presets(self) -> List[Dict[str, Any]]:
        if not self._video_segments or self._video_fps <= 0:
            return []
        presets: List[Dict[str, Any]] = []
        for idx, segment in enumerate(self._video_segments, start=1):
            start = self._frame_to_time(segment.segment_start_frame)
            end = self._frame_to_time(segment.segment_end_frame + 1)
            label = f"{idx}. {start.toString('HH:mm:ss')}–{end.toString('HH:mm:ss')}"
            note = f"Segment {idx}, frames {segment.segment_start_frame}-{segment.segment_end_frame}"
            presets.append(
                {
                    "label": label,
                    "start": start,
                    "end": end,
                    "notes": note,
                    "start_frame": segment.segment_start_frame,
                    "end_frame": segment.segment_end_frame,
                }
            )
        return presets

    def _frame_to_time(self, frame_index: int) -> QtCore.QTime:
        if self._video_fps <= 0:
            return QtCore.QTime(0, 0, 0)
        total_msecs = int(round((frame_index / self._video_fps) * 1000))
        max_msecs = (24 * 60 * 60 * 1000) - 1
        clamped = max(0, min(total_msecs, max_msecs))
        base = QtCore.QTime(0, 0, 0)
        return base.addMSecs(clamped)

    def _time_to_frame_index(self, time_val: QtCore.QTime) -> int:
        if not time_val.isValid() or self._video_fps <= 0:
            return 0
        msecs = time_val.msecsSinceStartOfDay()
        frame = int(round((msecs / 1000.0) * self._video_fps))
        return max(0, min(frame, max(0, self._video_num_frames - 1)))

    def _segment_frame_indices(
        self,
        start_time: QtCore.QTime,
        end_time: QtCore.QTime,
        start_frame_override: Optional[int] = None,
        end_frame_override: Optional[int] = None,
        sample_count: Optional[int] = None,
    ) -> List[int]:
        """Compute uniformly sampled, inclusive frame indices for a segment."""
        if self._video_fps <= 0 or self._video_num_frames <= 0:
            return []
        if (
            start_frame_override is not None
            and end_frame_override is not None
            and 0 <= start_frame_override < self._video_num_frames
            and 0 <= end_frame_override
        ):
            start_frame = start_frame_override
            end_frame = min(end_frame_override, self._video_num_frames - 1)
        else:
            start_frame = self._time_to_frame_index(start_time)
            end_frame = self._time_to_frame_index(end_time)
        if end_frame < start_frame:
            start_frame, end_frame = end_frame, start_frame
        start_frame = max(0, min(start_frame, self._video_num_frames - 1))
        end_frame = max(0, min(end_frame, self._video_num_frames - 1))
        n = (
            sample_count
            if isinstance(sample_count, int) and sample_count > 0
            else self._sample_count
        )
        return sample_uniform_frame_indices(start_frame, end_frame, n)

    def _resolve_behavior_image_paths(
        self,
        start_time: QtCore.QTime,
        end_time: QtCore.QTime,
        start_frame: Optional[int],
        end_frame: Optional[int],
        segment_index: Optional[int] = None,
        *,
        sample_count: Optional[int] = None,
    ) -> List[str]:
        if segment_index is not None:
            cached_count = self._segment_snapshot_sample_count.get(segment_index)
            use_cache = not (
                sample_count is not None
                and cached_count is not None
                and cached_count != sample_count
            )
            if use_cache:
                pre_paths = [
                    path
                    for path in self._segment_snapshots.get(segment_index, [])
                    if os.path.exists(path)
                ]
                if pre_paths:
                    return pre_paths
        if self._video_path and self._video_fps > 0 and self._video_num_frames > 0:
            frames = self._segment_frame_indices(
                start_time,
                end_time,
                start_frame,
                end_frame,
                sample_count if sample_count is not None else self._sample_count,
            )
            if frames:
                seg_dir = self._create_snapshot_dir(min(frames), max(frames))
                try:
                    pattern = f"{Path(self._video_path).stem}_{{frame:09d}}.png"
                    images: List[str] = extract_frames_from_video(
                        self._video_path,
                        seg_dir,
                        frame_indices=frames,
                        name_pattern=pattern,
                    )
                except Exception as exc:
                    logger.warning(
                        "BehaviorDescribeWidget failed to extract frames %s: %s",
                        frames,
                        exc,
                    )
                    shutil.rmtree(seg_dir, ignore_errors=True)
                else:
                    if images:
                        self._segment_snapshot_dirs.append(seg_dir)
                        self._segment_snapshot_paths.extend(images)
                        if segment_index is not None:
                            self._segment_snapshots[segment_index] = list(images)
                            self._segment_snapshot_sample_count[segment_index] = (
                                sample_count
                                if sample_count is not None
                                else self._sample_count
                            )
                        return images
                    shutil.rmtree(seg_dir, ignore_errors=True)
        fallback = self._caption._resolve_image_for_description()
        return [fallback] if fallback else []

    def _is_stale_run(self, run_id: int) -> bool:
        return bool(
            run_id and self._active_run_id and int(run_id) != int(self._active_run_id)
        )

    @QtCore.Slot(str)
    def set_status_label(self, text: str) -> None:
        self._label.setText(text)

    @QtCore.Slot(int, str)
    def set_status_label_for_run(self, run_id: int, text: str) -> None:
        if self._is_stale_run(run_id):
            return
        self.set_status_label(text)

    def _host_window(self) -> Optional[object]:
        host = getattr(self._caption, "host_window_widget", None)
        if host is not None:
            return host
        try:
            return self._caption.window()
        except Exception:
            return None

    @QtCore.Slot(str)
    def update_timeline_gui_progress(self, payload_json: str) -> None:
        if not payload_json:
            return
        try:
            payload = json.loads(payload_json)
        except Exception:
            return
        if payload.get("video_path") != self._video_path:
            return
        payload_run_id = self._safe_int(payload.get("run_id"), 0)
        if (
            payload_run_id
            and self._active_run_id
            and payload_run_id != self._active_run_id
        ):
            return
        processed = self._safe_int(payload.get("processed_points"), 0)
        total = self._safe_int(payload.get("total_points"), 0)

        latest = payload.get("latest_point")
        next_frame_value = payload.get("next_frame")
        next_frame: Optional[int] = None
        if str(next_frame_value or "").strip() != "":
            try:
                next_frame = int(next_frame_value)
            except Exception:
                next_frame = None
        latest_frame: Optional[int] = None
        latest_timestamp = ""
        latest_description = ""
        if isinstance(latest, dict):
            try:
                latest_frame = int(latest.get("frame"))
            except Exception:
                latest_frame = None
            latest_timestamp = str(latest.get("timestamp", "")).strip()
            latest_description = str(latest.get("description", "")).strip()

        if latest_frame is not None and latest_frame >= 0:
            self._current_frame = int(latest_frame)
            if latest_description:
                self._caption._allow_empty_caption = True
                line = (
                    f"{latest_timestamp}: {latest_description}"
                    if latest_timestamp
                    else latest_description
                )
                self._caption.set_caption(line)
                self._caption._allow_empty_caption = False

            host = self._host_window()
            if host is not None:
                timeline_panel = getattr(host, "timeline_panel", None)
                set_current_frame = getattr(timeline_panel, "set_current_frame", None)
                if callable(set_current_frame):
                    set_current_frame(int(latest_frame))
                behavior_controller = getattr(host, "behavior_controller", None)
                add_mark = getattr(behavior_controller, "add_generic_mark", None)
                if callable(add_mark):
                    try:
                        add_mark(
                            int(latest_frame),
                            mark_type="prediction_progress",
                            color="dodgerblue",
                        )
                    except (RuntimeError, TypeError, ValueError, AttributeError):
                        logger.debug(
                            "Failed adding timeline progress mark for frame %s",
                            latest_frame,
                            exc_info=True,
                        )
                seekbar = getattr(host, "seekbar", None)
                if next_frame is not None and seekbar is not None:
                    try:
                        if int(next_frame) >= 0 and int(next_frame) <= int(
                            getattr(seekbar, "_val_max", int(next_frame))
                        ):
                            seekbar.setValue(int(next_frame))
                    except (RuntimeError, TypeError, ValueError, AttributeError):
                        logger.debug(
                            "Failed updating seekbar frame to %s during timeline progress",
                            next_frame,
                            exc_info=True,
                        )

        if total > 0:
            clamped = max(0, min(processed, total))
            self._label.setText(f"{clamped}/{total}")
            show_status = getattr(self._caption, "show_status", None)
            if callable(show_status):
                show_status(
                    f"Describing behavior timeline… {clamped}/{total} segments",
                    level="busy",
                    busy=True,
                )

    def _restore_caption_before_run(self) -> None:
        if self._caption_before_run and not self._behavior_buffer:
            self._caption._allow_empty_caption = False
            self._caption.set_caption(self._caption_before_run)
        self._caption_before_run = ""

    @QtCore.Slot()
    def finish_behavior_run(self) -> None:
        """Re-enable UI while preserving any completion banner."""
        self._active_task = None
        self._set_idle_label()
        self._button.setEnabled(True)
        self._caption._allow_empty_caption = False
        self._caption_before_run = ""
        if self._last_completion_status:
            msg = self._last_completion_status
            level = self._last_completion_status_level or "info"
            self._last_completion_status = ""
            self._last_completion_status_level = "info"
            show_status = getattr(self._caption, "show_status", None)
            if callable(show_status):
                show_status(
                    msg,
                    level=level,
                    busy=False,
                    auto_clear_ms=8000 if level == "error" else 6000,
                )
                return
        clear_status = getattr(self._caption, "clear_status", None)
        if callable(clear_status):
            clear_status()

    @QtCore.Slot(int)
    def finish_behavior_run_for_run(self, run_id: int) -> None:
        if self._is_stale_run(run_id):
            return
        self.finish_behavior_run()

    @QtCore.Slot()
    def on_behavior_cancelled(self) -> None:
        """Reset UI cleanly after cooperative cancellation."""
        self._active_task = None
        self._set_idle_label()
        self._button.setEnabled(True)
        self._caption._allow_empty_caption = False
        self._last_completion_status = ""
        self._last_completion_status_level = "info"
        self._restore_caption_before_run()
        show_status = getattr(self._caption, "show_status", None)
        if callable(show_status):
            show_status("Behavior description cancelled.", auto_clear_ms=2500)

    @QtCore.Slot(int)
    def on_behavior_cancelled_for_run(self, run_id: int) -> None:
        if self._is_stale_run(run_id):
            return
        self.on_behavior_cancelled()

    def _on_behavior_describe_clicked(self) -> None:
        if self._active_task is not None:
            return
        self._ensure_video_context()
        caption = self._caption
        refresh_fn = getattr(caption, "_refresh_runtime_llm_settings", None)
        if callable(refresh_fn):
            refresh_fn()
        ready_fn = getattr(caption, "_ensure_provider_ready", None)
        if callable(ready_fn) and not ready_fn():
            return

        image_path = caption._resolve_image_for_description()
        if not image_path and not self._video_path:
            self.update_behavior_status(
                "No image or video available for behavior description. Load media first.",
                True,
            )
            return

        if not caption.selected_model:
            self.update_behavior_status(
                "Select a vision-capable model before describing behavior.",
                True,
            )
            return

        request = self._prompt_behavior_segment()
        if request is None:
            self._set_idle_label()
            return

        # Validate timeline prerequisites BEFORE mutating caption or busy UI state.
        if request.mode == "timeline":
            if (
                not self._video_path
                or self._video_fps <= 0
                or self._video_num_frames <= 0
            ):
                self.update_behavior_status(
                    "Timeline mode requires an active video context. Load a video first.",
                    True,
                )
                return

        self._run_counter += 1
        self._active_run_id = self._run_counter
        self._last_completion_status = ""
        self._caption_before_run = (caption.text_edit.toPlainText() or "").strip()

        self._label.setText("Describing…")
        self._button.setEnabled(False)
        show_status = getattr(caption, "show_status", None)

        if request.mode == "timeline":
            self.begin_behavior_stream(
                f"Describing behavior timeline (every {request.timeline_step_seconds}s)…\n"
            )
            if callable(show_status):
                show_status(
                    f"Generating behavior timeline ({caption.selected_provider}:{caption.selected_model})…",
                    level="busy",
                    busy=True,
                )
            host = self._host_window()
            if host is not None:
                behavior_controller = getattr(host, "behavior_controller", None)
                clear_marks = getattr(behavior_controller, "clear_generic_marks", None)
                if callable(clear_marks):
                    try:
                        clear_marks(mark_type="prediction_progress")
                    except (RuntimeError, TypeError, AttributeError):
                        logger.debug(
                            "Failed clearing prediction progress marks before describe run",
                            exc_info=True,
                        )
            task = BehaviorTimelineTask(
                video_path=self._video_path,
                fps=self._video_fps,
                total_frames=self._video_num_frames,
                start_time=request.start_time,
                end_time=request.end_time,
                step_seconds=request.timeline_step_seconds,
                batch_size=request.timeline_batch_size,
                widget=self,
                base_prompt=request.prompt,
                model=caption.selected_model,
                provider=caption.selected_provider,
                settings=caption.llm_settings,
                subject_term=request.subject_term,
                overwrite_existing=request.overwrite_existing,
                run_id=self._active_run_id,
                video_cls=CV2Video,
                describe_fn=describe_behavior_frames_with_provider,
            )
            self._active_task = task
            caption.thread_pool.start(task)
            return

        # Summary mode: decode sampled frames lazily inside the background worker when
        # a video is loaded (zero GUI-thread stall, zero temp disk clutter).
        sampled_frames = (
            self._segment_frame_indices(
                request.start_time,
                request.end_time,
                request.start_frame,
                request.end_frame,
                request.sample_count,
            )
            if (self._video_path and self._video_fps > 0 and self._video_num_frames > 0)
            else []
        )
        fallback_images: List[str] = []
        if not sampled_frames:
            fallback_image = image_path or caption._resolve_image_for_description()
            if fallback_image:
                fallback_images = [fallback_image]
            else:
                self.update_behavior_status(
                    "Unable to capture frames for this segment.", True
                )
                return

        self.begin_behavior_stream()
        if callable(show_status):
            show_status(
                f"Describing behavior ({caption.selected_provider}:{caption.selected_model})…",
                level="busy",
                busy=True,
            )
        self.set_sample_count(request.sample_count)
        task = BehaviorNarrativeTask(
            image_paths=fallback_images,
            widget=self,
            prompt=request.prompt,
            model=caption.selected_model,
            provider=caption.selected_provider,
            settings=caption.llm_settings,
            video_path=self._video_path if sampled_frames else None,
            frame_indices=sampled_frames if sampled_frames else None,
            run_id=self._active_run_id,
            video_cls=CV2Video,
            describe_fn=describe_behavior_frames_with_provider,
        )
        self._active_task = task
        caption.thread_pool.start(task)

    def begin_behavior_stream(self, intro_text: str = "Describing behavior…") -> None:
        self._behavior_buffer = ""
        self._caption._allow_empty_caption = True
        if intro_text:
            self._caption.set_caption(intro_text)

    @QtCore.Slot(str)
    def append_behavior_stream_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        self._behavior_buffer += chunk
        self._caption._allow_empty_caption = False
        self._caption.set_caption(self._behavior_buffer)

    @QtCore.Slot(int, str)
    def append_behavior_stream_chunk_for_run(self, run_id: int, chunk: str) -> None:
        if self._is_stale_run(run_id):
            return
        self.append_behavior_stream_chunk(chunk)

    @QtCore.Slot(str, bool)
    def update_behavior_status(self, message: str, is_error: bool) -> None:
        self._active_task = None
        self._set_idle_label()
        self._button.setEnabled(True)
        self._caption._allow_empty_caption = False
        show_status = getattr(self._caption, "show_status", None)
        if is_error:
            self._behavior_buffer = ""
            self._restore_caption_before_run()
            if callable(show_status):
                show_status(message, level="error", auto_clear_ms=7000)
            else:
                self._caption.set_caption(message)
        else:
            self._behavior_buffer = message
            self._caption_before_run = ""
            try:
                self._caption.set_caption(message, mark_dirty=True)
            except TypeError:
                self._caption.set_caption(message)
            if callable(show_status):
                show_status(
                    "Behavior description complete (Ctrl+Z to undo).",
                    level="info",
                    auto_clear_ms=3000,
                )

    @QtCore.Slot(int, str, bool)
    def update_behavior_status_for_run(
        self, run_id: int, message: str, is_error: bool
    ) -> None:
        if self._is_stale_run(run_id):
            return
        self.update_behavior_status(message, is_error)


__all__ = [
    "BEHAVIOR_SEGMENT_LABELS_SUFFIX",
    "BehaviorDescribeRequest",
    "BehaviorDescribeWidget",
    "BehaviorNarrativeTask",
    "BehaviorSegmentDialog",
    "BehaviorTimelineTask",
    "CV2Video",
    "CaptionCancelledError",
    "DEFAULT_BEHAVIOR_SAMPLE_COUNT",
    "DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE",
    "DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS",
    "SEGMENT_PRE_EXTRACT_LIMIT",
    "TIMELINE_CONFIRM_THRESHOLD_WINDOWS",
    "TIMELINE_IMAGE_FORMAT",
    "TIMELINE_JPEG_QUALITY",
    "TIMELINE_SIDECAR_SUFFIX",
    "TIMELINE_SIDECAR_VERSION",
    "TIMESTAMP_CSV_SUFFIX",
    "describe_behavior_frames_with_provider",
]
