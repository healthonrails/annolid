from __future__ import annotations

import re
import statistics
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import cv2
import numpy as np

from annolid.realtime.config import Config
from annolid.utils.log_paths import resolve_annolid_realtime_logs_root
from annolid.utils.logger import logger


class PerformanceMetrics:
    """Enhanced metrics collection and reporting."""

    def __init__(self, report_interval: float = 5.0):
        self.report_interval = report_interval
        self.fps_history: deque = deque(maxlen=100)
        self.latency_history: deque = deque(maxlen=100)
        self.detection_count = 0
        self.frame_count = 0
        self.skipped_frame_count = 0
        self.last_report_time = time.monotonic()
        self.error_count = 0

    def record_frame(
        self, inference_time: float, detection_count: Optional[int]
    ) -> None:
        """Record metrics for a processed frame."""
        self.latency_history.append(float(inference_time))
        self.detection_count += int(detection_count or 0)
        self.frame_count += 1

    def record_skipped_frame(self) -> None:
        """Record a skipped frame (due to recording state)."""
        self.skipped_frame_count += 1

    def record_error(self) -> None:
        """Record an error occurrence."""
        self.error_count += 1

    def should_report(self) -> bool:
        """Check if it's time to generate a report."""
        return (time.monotonic() - self.last_report_time) >= self.report_interval

    def generate_report(
        self, source_state: str, recording_state: str
    ) -> Dict[str, Any]:
        """Generate performance report with recording state info."""
        current_time = time.monotonic()
        elapsed = current_time - self.last_report_time

        fps = self.frame_count / elapsed if elapsed > 0 else 0.0
        self.fps_history.append(fps)

        avg_latency = (
            statistics.mean(self.latency_history) if self.latency_history else 0.0
        )
        avg_fps = statistics.mean(self.fps_history) if self.fps_history else 0.0

        report = {
            "current_fps": f"{fps:.2f}",
            "average_fps": f"{avg_fps:.2f}",
            "avg_latency_ms": f"{avg_latency * 1000:.2f}",
            "total_detections": self.detection_count,
            "error_count": self.error_count,
            "source_state": source_state,
            "recording_state": recording_state,
            "frames_processed": self.frame_count,
            "frames_skipped": self.skipped_frame_count,
        }

        self.frame_count = 0
        self.skipped_frame_count = 0
        self.last_report_time = current_time

        return report


class DetectionSegmentRecorder:
    """Record MP4 clips around detection events for selected classes."""

    _ANIMAL_CLASSES: ClassVar[set[str]] = {
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    }

    def __init__(self, config: Config):
        self.enabled = bool(config.save_detection_segments)
        self.targets = [
            str(v).strip().lower() for v in config.detection_segment_targets
        ]
        self.prebuffer_sec = max(0.0, float(config.detection_segment_prebuffer_sec))
        self.postbuffer_sec = max(0.0, float(config.detection_segment_postbuffer_sec))
        self.min_duration_sec = max(
            0.0, float(config.detection_segment_min_duration_sec)
        )
        self.max_duration_sec = max(
            self.min_duration_sec + 1.0,
            float(config.detection_segment_max_duration_sec),
        )
        self.codec = str(config.detection_segment_codec or "mp4v")

        out_dir = str(config.detection_segment_output_dir or "").strip()
        if out_dir:
            self.output_dir = Path(out_dir).expanduser().resolve()
        else:
            self.output_dir = (
                resolve_annolid_realtime_logs_root() / "detection_segments"
            ).resolve()

        self._fps_hint = max(1.0, float(config.max_fps or 30.0))
        self._max_prebuffer_frames = min(
            600, max(30, int(self.prebuffer_sec * self._fps_hint) + 30)
        )
        self._lock = threading.Lock()
        self._prebuffer: deque = deque()
        self._writer = None
        self._segment_path: Optional[Path] = None
        self._base_segment_path: Optional[Path] = None
        self._writer_size: Optional[Tuple[int, int]] = None
        self._segment_labels: set[str] = set()
        self._recording = False
        self._segment_start_ts = 0.0
        self._last_trigger_ts = 0.0
        self._last_frame_ts = 0.0
        self._consecutive_write_errors = 0
        self._max_consecutive_write_errors = 10
        self._last_write_error_log_ts = 0.0
        self._completed_segments: deque = deque()

    def _matches_target(self, class_name: str) -> bool:
        name = str(class_name or "").strip().lower()
        if not name:
            return False
        if not self.targets or "*" in self.targets:
            return True
        if name in self.targets:
            return True
        if "person" in self.targets and name == "person":
            return True
        if "car" in self.targets and name in {"car", "truck", "bus", "motorcycle"}:
            return True
        if "animal" in self.targets and name in self._ANIMAL_CLASSES:
            return True
        return False

    def _append_prebuffer(self, frame: np.ndarray, timestamp: float) -> None:
        if self.prebuffer_sec <= 0.0:
            return
        frame_copy = np.ascontiguousarray(frame.copy())
        self._prebuffer.append((float(timestamp), frame_copy))
        cutoff = float(timestamp) - self.prebuffer_sec
        while self._prebuffer and (
            self._prebuffer[0][0] < cutoff
            or len(self._prebuffer) > self._max_prebuffer_frames
        ):
            self._prebuffer.popleft()

    def _build_segment_path(self, event_ts: float) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(event_ts))
        millis = int((event_ts - int(event_ts)) * 1000)
        return self.output_dir / f"segment_{stamp}_{millis:03d}.mp4"

    @staticmethod
    def _sanitize_label(class_name: str) -> str:
        name = str(class_name or "").strip().lower()
        if not name:
            return ""
        normalized = re.sub(r"[^a-z0-9]+", "_", name)
        return normalized.strip("_")

    def _collect_matched_labels(self, detected_classes: List[str]) -> set[str]:
        labels: set[str] = set()
        for class_name in detected_classes or []:
            if not self._matches_target(class_name):
                continue
            slug = self._sanitize_label(class_name)
            if slug:
                labels.add(slug)
        return labels

    def _segment_path_with_labels(self, path: Path, labels: set[str]) -> Path:
        if not labels:
            return path
        sorted_labels = sorted(labels)
        if len(sorted_labels) > 6:
            joined = "_".join(sorted_labels[:6]) + "_etc"
        else:
            joined = "_".join(sorted_labels)
        if len(joined) > 80:
            joined = joined[:80].rstrip("_")
        stem = path.stem
        if stem.endswith(f"_{joined}") or stem == joined:
            return path
        return path.with_name(f"{stem}_{joined}{path.suffix}")

    @staticmethod
    def _unique_destination_path(target: Path, current: Path) -> Path:
        if target == current or not target.exists():
            return target
        for idx in range(1, 1000):
            candidate = target.with_name(f"{target.stem}_{idx}{target.suffix}")
            if not candidate.exists():
                return candidate
        return target

    def _prepare_frame_for_writer(self, frame: np.ndarray) -> np.ndarray:
        if self._writer_size is None:
            return frame
        target_w, target_h = self._writer_size
        h, w = frame.shape[:2]
        if (w, h) != (target_w, target_h):
            return cv2.resize(
                frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )
        return frame

    def _open_writer(
        self,
        frame: np.ndarray,
        event_ts: float,
        labels: Optional[set[str]] = None,
        *,
        wall_ts: Optional[float] = None,
    ) -> bool:
        writer = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            h, w = int(frame.shape[0]), int(frame.shape[1])
            self._segment_labels = set(labels or set())
            path_ts = float(wall_ts) if wall_ts is not None else time.time()
            base_path = self._build_segment_path(path_ts)
            segment_path = self._segment_path_with_labels(
                base_path, self._segment_labels
            )
            fourcc = cv2.VideoWriter_fourcc(*self.codec[:4])
            writer = cv2.VideoWriter(
                str(segment_path),
                fourcc,
                float(self._fps_hint),
                (w, h),
            )
            if writer is None or not writer.isOpened():
                logger.error("Failed to open segment writer: %s", segment_path)
                return False
            self._writer = writer
            self._base_segment_path = base_path
            self._segment_path = segment_path
            self._writer_size = (w, h)
            self._recording = True
            self._segment_start_ts = float(event_ts)
            self._last_trigger_ts = float(event_ts)
            buffered_frames = list(self._prebuffer)
            self._prebuffer.clear()
            for _ts, buffered in buffered_frames:
                if not self._safe_write_frame(buffered, event_ts, wall_ts=wall_ts):
                    self._close_writer(event_ts, wall_ts=wall_ts)
                    logger.error(
                        "Aborting detection segment writer due to prebuffer write failures."
                    )
                    return False
            logger.info("Started detection segment recording: %s", segment_path)
            return True
        except Exception as exc:
            logger.error("Failed to start segment recording: %s", exc, exc_info=True)
            if writer is not None:
                try:
                    writer.release()
                except (cv2.error, OSError, RuntimeError, AttributeError):
                    logger.debug(
                        "Failed to release segment VideoWriter after start error",
                        exc_info=True,
                    )
            return False

    def _safe_write_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        *,
        wall_ts: Optional[float] = None,
    ) -> bool:
        writer = self._writer
        if writer is None:
            return False
        try:
            writer.write(self._prepare_frame_for_writer(frame))
            self._consecutive_write_errors = 0
            return True
        except Exception as exc:
            self._consecutive_write_errors += 1
            now = time.monotonic()
            if (
                self._consecutive_write_errors == 1
                or self._consecutive_write_errors >= self._max_consecutive_write_errors
                or (now - self._last_write_error_log_ts) >= 5.0
            ):
                logger.error(
                    "Detection segment write failed (%d/%d): %s",
                    self._consecutive_write_errors,
                    self._max_consecutive_write_errors,
                    exc,
                    exc_info=self._consecutive_write_errors == 1,
                )
                self._last_write_error_log_ts = now
            if self._consecutive_write_errors >= self._max_consecutive_write_errors:
                logger.error(
                    "Closing detection segment writer after repeated write failures."
                )
                self._close_writer(timestamp, wall_ts=wall_ts)
            return False

    def _close_writer(self, now_ts: float, *, wall_ts: Optional[float] = None) -> None:
        writer = self._writer
        path = self._segment_path
        base_path = self._base_segment_path or path
        duration = max(0.0, float(now_ts) - self._segment_start_ts)
        labels = set(self._segment_labels)
        self._writer = None
        self._segment_path = None
        self._base_segment_path = None
        self._writer_size = None
        self._segment_labels = set()
        self._recording = False
        self._segment_start_ts = 0.0
        self._last_trigger_ts = 0.0
        self._consecutive_write_errors = 0

        if writer is not None:
            try:
                writer.release()
            except (cv2.error, OSError, RuntimeError, AttributeError):
                logger.debug(
                    "Failed to release segment VideoWriter during close",
                    exc_info=True,
                )
        if path is None:
            return

        labeled_path = self._unique_destination_path(
            self._segment_path_with_labels(base_path or path, labels),
            path,
        )
        if labeled_path != path:
            try:
                path.rename(labeled_path)
                path = labeled_path
            except Exception:
                logger.warning(
                    "Failed to rename segment with labels: %s -> %s",
                    path,
                    labeled_path,
                )

        if duration < self.min_duration_sec:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.debug(
                    "Failed to delete short detection segment %s",
                    path,
                    exc_info=True,
                )
            logger.info(
                "Discarded short detection segment (< %.2fs): %s",
                self.min_duration_sec,
                path,
            )
            return

        logger.info("Saved detection segment (%.2fs): %s", duration, path)
        completed_ts = float(wall_ts) if wall_ts is not None else time.time()
        self._completed_segments.append(
            {
                "path": str(path),
                "duration_sec": float(duration),
                "labels": sorted(labels),
                "timestamp": completed_ts,
            }
        )

    def update(
        self,
        frame: np.ndarray,
        timestamp: Optional[float],
        detected_classes: List[str],
        *,
        wall_timestamp: Optional[float] = None,
    ) -> None:
        if not self.enabled:
            return
        if frame is None or frame.size == 0:
            return

        mono_ts = time.monotonic() if timestamp is None else float(timestamp)
        wall_ts = float(wall_timestamp) if wall_timestamp is not None else time.time()

        with self._lock:
            self._last_frame_ts = mono_ts
            matched_labels = self._collect_matched_labels(detected_classes or [])
            event_detected = bool(matched_labels)

            if not self._recording:
                if event_detected:
                    # Flush prior prebuffer frames first, then write the trigger frame once.
                    self._open_writer(
                        frame, mono_ts, labels=matched_labels, wall_ts=wall_ts
                    )
                else:
                    self._append_prebuffer(frame, mono_ts)
                    return

            if self._recording and self._writer is not None:
                if not self._safe_write_frame(frame, mono_ts, wall_ts=wall_ts):
                    return
                if event_detected:
                    self._last_trigger_ts = mono_ts
                    self._segment_labels.update(matched_labels)

                silence_sec = mono_ts - self._last_trigger_ts
                duration_sec = mono_ts - self._segment_start_ts
                if (
                    silence_sec >= self.postbuffer_sec
                    or duration_sec >= self.max_duration_sec
                ):
                    self._close_writer(mono_ts, wall_ts=wall_ts)

    def close(self) -> None:
        with self._lock:
            end_ts = (
                max(self._segment_start_ts, self._last_frame_ts)
                if self._recording
                else time.monotonic()
            )
            self._close_writer(end_ts, wall_ts=time.time())

    def pop_completed_segments(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._lock:
            while self._completed_segments:
                out.append(dict(self._completed_segments.popleft()))
        return out
