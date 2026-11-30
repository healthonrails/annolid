from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np


class EyeBlinkClassifier:
    """Pure-NumPy Eye Aspect Ratio (EAR) blink detector for MediaPipe face mesh."""

    RIGHT_EYE_IDX = (33, 160, 158, 133, 153, 144)
    LEFT_EYE_IDX = (362, 385, 387, 263, 373, 380)

    def __init__(
        self,
        *,
        enabled: bool = False,
        ear_threshold: float = 0.21,
        min_consecutive_frames: int = 2,
    ) -> None:
        self.enabled = bool(enabled)
        self.ear_threshold = max(0.05, min(0.6, float(ear_threshold)))
        self.min_consecutive_frames = max(1, min(30, int(min_consecutive_frames)))
        self.state: Dict[str, Any] = {
            "closed_frames": 0,
            "blink_count": 0,
            "eyes_closed": False,
        }

    def configure(
        self,
        *,
        enabled: bool,
        ear_threshold: float = 0.21,
        min_consecutive_frames: int = 2,
    ) -> None:
        self.enabled = bool(enabled)
        self.ear_threshold = max(0.05, min(0.6, float(ear_threshold)))
        self.min_consecutive_frames = max(1, min(30, int(min_consecutive_frames)))
        self.reset()

    def reset(self) -> None:
        self.state = {
            "closed_frames": 0,
            "blink_count": 0,
            "eyes_closed": False,
        }

    @staticmethod
    def _point_from_keypoints(keypoints: Any, idx: int) -> Optional[np.ndarray]:
        if not isinstance(keypoints, list):
            return None
        if idx < 0 or idx >= len(keypoints):
            return None
        point = keypoints[idx]
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            return np.array([float(point[0]), float(point[1])], dtype=np.float32)
        except Exception:
            return None

    @staticmethod
    def eye_aspect_ratio(
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
        p4: np.ndarray,
        p5: np.ndarray,
        p6: np.ndarray,
    ) -> float:
        horiz = float(np.linalg.norm(p1 - p4))
        if horiz <= 1e-6:
            return 0.0
        vert = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
        return vert / (2.0 * horiz)

    def classify_detection(self, detection: Dict[str, Any]) -> Dict[str, Any]:
        keypoints = detection.get("keypoints_pixels") or detection.get("keypoints")
        if not isinstance(keypoints, list) or len(keypoints) < 388:
            return detection

        right_pts = [
            self._point_from_keypoints(keypoints, idx) for idx in self.RIGHT_EYE_IDX
        ]
        left_pts = [
            self._point_from_keypoints(keypoints, idx) for idx in self.LEFT_EYE_IDX
        ]
        if any(pt is None for pt in right_pts) or any(pt is None for pt in left_pts):
            return detection

        right_ear = self.eye_aspect_ratio(*right_pts)  # type: ignore[arg-type]
        left_ear = self.eye_aspect_ratio(*left_pts)  # type: ignore[arg-type]
        ear = float((right_ear + left_ear) / 2.0)

        closed = ear < float(self.ear_threshold)
        behavior = "eyes_open"
        if closed:
            self.state["closed_frames"] = int(self.state.get("closed_frames", 0)) + 1
            self.state["eyes_closed"] = True
            behavior = "eyes_closed"
        else:
            was_closed = bool(self.state.get("eyes_closed", False))
            closed_frames = int(self.state.get("closed_frames", 0))
            if was_closed and closed_frames >= int(self.min_consecutive_frames):
                self.state["blink_count"] = int(self.state.get("blink_count", 0)) + 1
                behavior = "eye_blink"
            self.state["closed_frames"] = 0
            self.state["eyes_closed"] = False

        updated = dict(detection)
        updated["behavior"] = behavior
        metadata = dict(updated.get("metadata") or {})
        metadata["eye_aspect_ratio"] = ear
        metadata["eyes_closed"] = bool(closed)
        metadata["blink_count"] = int(self.state.get("blink_count", 0))
        metadata["blink_ear_threshold"] = float(self.ear_threshold)
        updated["metadata"] = metadata
        return updated

    def apply(self, detections: List[dict]) -> List[dict]:
        if not self.enabled:
            return list(detections or [])
        transformed: List[dict] = []
        for detection in detections or []:
            payload = dict(detection or {})
            label = str(payload.get("behavior", "") or "").lower()
            keypoint_labels = payload.get("keypoint_labels") or []
            is_face = "face" in label or (
                isinstance(keypoint_labels, list)
                and bool(keypoint_labels)
                and str(keypoint_labels[0]).startswith("face_")
            )
            if is_face:
                payload = self.classify_detection(payload)
            transformed.append(payload)
        return transformed


class RealtimeBotReportThrottle:
    """Rate-limit, deduplicate, and format realtime detection digests for Annolid Bot."""

    def __init__(self, *, dedup_window_sec: float = 20.0) -> None:
        self.enabled = False
        self.interval_sec = 5.0
        self.watch_labels: set[str] = set()
        self.email_report = False
        self.email_to = ""
        self.email_min_interval_sec = 60.0
        self.last_report_ts = 0.0
        self.last_email_request_ts = 0.0
        self.last_attempt_ts = 0.0
        self.last_busy_log_ts = 0.0
        self.report_signature = ""
        self.report_signature_ts = 0.0
        self.dedup_window_sec = max(0.0, float(dedup_window_sec))

    @staticmethod
    def normalize_watch_labels(watch_labels: Any) -> set[str]:
        normalized: set[str] = set()
        if isinstance(watch_labels, str):
            values = [p.strip() for p in watch_labels.split(",") if p.strip()]
        elif isinstance(watch_labels, (list, tuple, set)):
            values = [str(v).strip() for v in watch_labels if str(v).strip()]
        else:
            values = []
        for value in values:
            normalized.add(value.lower())
        return normalized

    @staticmethod
    def detection_label(detection: Dict[str, Any]) -> str:
        return str(detection.get("behavior", "") or "").strip()

    def configure(
        self,
        *,
        enabled: bool = False,
        interval_sec: float = 5.0,
        watch_labels: Any = None,
        email_report: bool = False,
        email_to: str = "",
        email_min_interval_sec: float = 60.0,
    ) -> None:
        self.enabled = bool(enabled)
        try:
            self.interval_sec = max(1.0, float(interval_sec))
        except Exception:
            self.interval_sec = 5.0
        self.watch_labels = self.normalize_watch_labels(watch_labels)
        self.email_report = bool(email_report)
        self.email_to = str(email_to or "").strip()
        try:
            self.email_min_interval_sec = max(
                10.0, float(email_min_interval_sec or 60.0)
            )
        except Exception:
            self.email_min_interval_sec = 60.0
        self.reset_timers()

    def reset_timers(self) -> None:
        self.last_report_ts = 0.0
        self.last_email_request_ts = 0.0
        self.last_attempt_ts = 0.0
        self.last_busy_log_ts = 0.0
        self.report_signature = ""
        self.report_signature_ts = 0.0

    def reset(self) -> None:
        self.enabled = False
        self.watch_labels = set()
        self.email_report = False
        self.email_to = ""
        self.email_min_interval_sec = 60.0
        self.reset_timers()

    def filter_detections(
        self, detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        if not detections:
            return []
        if not self.watch_labels:
            return list(detections)
        matched: List[Dict[str, Any]] = []
        for detection in detections:
            label = self.detection_label(detection).lower()
            if not label:
                continue
            if label in self.watch_labels or any(
                label.startswith(f"{watched}_") for watched in self.watch_labels
            ):
                matched.append(detection)
        return matched

    def build_signature(self, detections: List[Dict[str, Any]]) -> str:
        if not detections:
            return ""
        labels = [self.detection_label(d).lower() or "unknown" for d in detections]
        counts = Counter(labels)
        return "|".join(f"{label}:{count}" for label, count in sorted(counts.items()))

    def should_send(self, now_ts: float, detections: List[Dict[str, Any]]) -> bool:
        if not self.enabled or not detections:
            return False
        if now_ts - self.last_report_ts < self.interval_sec:
            return False
        if now_ts - self.last_attempt_ts < 1.0:
            return False
        signature = self.build_signature(detections)
        if (
            signature
            and signature == self.report_signature
            and (now_ts - self.report_signature_ts) < self.dedup_window_sec
        ):
            return False
        return True

    def should_request_email(self, now_ts: float) -> bool:
        return bool(self.email_report) and (
            (now_ts - self.last_email_request_ts) >= self.email_min_interval_sec
        )

    def mark_attempt(self, now_ts: float) -> None:
        self.last_attempt_ts = now_ts

    def mark_sent(
        self,
        now_ts: float,
        detections: List[Dict[str, Any]],
        *,
        email_requested: bool,
    ) -> None:
        self.last_report_ts = now_ts
        self.report_signature = self.build_signature(detections)
        self.report_signature_ts = now_ts
        if email_requested:
            self.last_email_request_ts = now_ts

    def build_prompt(
        self,
        metadata: Dict[str, Any],
        detections: List[Dict[str, Any]],
        *,
        request_email: bool,
    ) -> tuple[str, Counter]:
        labels = [self.detection_label(d).lower() or "unknown" for d in detections]
        counts = Counter(labels)
        summary_items = [f"{label}: {count}" for label, count in counts.most_common(8)]
        frame_index = metadata.get("frame_index")
        frame_ts = metadata.get("timestamp") or time.time()
        prompt = (
            "Realtime detection digest.\n"
            f"Frame: {frame_index if frame_index is not None else '?'}\n"
            f"Timestamp: {frame_ts}\n"
            f"Matched detections: {len(detections)}\n"
            f"Labels: {', '.join(summary_items) if summary_items else 'none'}\n\n"
            "Please analyze recent activity and write a concise report with notable events,"
            " possible behavior interpretation, and recommended follow-up checks.\n"
            "If tool calls are available, you may use them."
        )
        if request_email:
            safe_to = "configured recipient"
            raw_to = str(self.email_to or "").strip()
            if raw_to and "@" in raw_to and not any(ch.isspace() for ch in raw_to):
                safe_to = raw_to
            prompt += (
                f"\nAfter analysis, call the `email` tool to send the report to {safe_to}."
                "\nUse subject: Realtime detection report."
                "\nIn your chat reply, confirm whether email tool call succeeded."
            )
        return prompt, counts


def format_realtime_status_event(status: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    """Format a status payload into a human-readable summary and extracted telemetry dict."""
    event_name = str(status.get("event") or "status")
    camera_id = str(status.get("camera_id") or "").strip()
    source = str(status.get("source") or "").strip()
    reason = str(status.get("reason") or "").strip()
    error = str(status.get("error") or "").strip()
    cooldown = status.get("cooldown_sec")
    misses = status.get("misses")

    telemetry: Dict[str, Any] = {
        "event": event_name,
        "camera_id": camera_id,
    }

    if event_name == "performance_report":
        fps = status.get("current_fps", "0.00")
        latency_ms = status.get("avg_latency_ms", "0.00")
        total_dets = status.get("total_detections", 0)
        src_state = str(status.get("source_state") or "")
        rec_state = str(status.get("recording_state") or "")
        telemetry.update(
            {
                "fps": str(fps),
                "latency_ms": str(latency_ms),
                "total_detections": int(total_dets or 0),
                "source_state": src_state,
                "recording_state": rec_state,
                "error_count": int(status.get("error_count") or 0),
            }
        )
        message = f"Realtime {fps} FPS · {latency_ms} ms · detections: {total_dets}" + (
            f" · {src_state}" if src_state else ""
        )
    elif event_name == "detection_segment_saved":
        saved_path = str(status.get("path") or "").strip()
        duration = float(status.get("duration_sec") or 0.0)
        labels = [str(lbl) for lbl in (status.get("labels") or []) if str(lbl).strip()]
        telemetry.update(
            {
                "segment_path": saved_path,
                "segment_duration_sec": duration,
                "segment_labels": labels,
            }
        )
        label_text = f" ({', '.join(labels)})" if labels else ""
        message = f"Saved detection clip ({duration:.1f}s){label_text}"
    elif event_name in {
        "reconnect_remote_attempt",
        "reconnect_local_attempt",
        "reconnect_attempt",
    }:
        telemetry["state"] = "reconnecting"
        if event_name == "reconnect_remote_attempt":
            message = "Realtime reconnect: trying remote source"
        elif event_name == "reconnect_local_attempt":
            message = "Realtime reconnect: trying local source"
        else:
            message = "Realtime reconnect: attempting recovery"
        details: List[str] = []
        if source:
            details.append(f"source={source}")
        if reason:
            details.append(f"reason={reason}")
        if misses is not None:
            details.append(f"misses={misses}")
        if cooldown is not None:
            details.append(f"cooldown={cooldown}s")
        if details:
            message += " (" + ", ".join(details) + ")"
    elif event_name in {"reconnect_remote_success", "reconnect_local_success"}:
        telemetry["state"] = "running"
        telemetry["source_state"] = (
            "USING_REMOTE"
            if event_name == "reconnect_remote_success"
            else "USING_LOCAL"
        )
        if event_name == "reconnect_remote_success":
            message = "Realtime reconnect: remote source recovered"
        else:
            message = "Realtime reconnect: local source recovered"
        if source:
            message += f" [{source}]"
    elif event_name in {"reconnect_remote_failed", "reconnect_local_failed"}:
        telemetry["state"] = "reconnecting"
        if event_name == "reconnect_remote_failed":
            message = "Realtime reconnect: remote source failed"
        else:
            message = "Realtime reconnect: local source failed"
        details = []
        if source:
            details.append(f"source={source}")
        if error:
            details.append(f"error={error}")
        if cooldown is not None:
            details.append(f"retry_after={cooldown}s")
        if details:
            message += " (" + ", ".join(details) + ")"
    else:
        detail = status.get("recording_state", status.get("message", ""))
        message = f"Realtime {event_name}: {detail}"

    if camera_id:
        message = f"[{camera_id}] {message}"
    return message, telemetry
