"""Background QRunnable tasks for narrative and timeline behavior descriptions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
)

from qtpy import QtCore
from qtpy.QtCore import QRunnable

from annolid.behavior import prompting as behavior_prompting
from annolid.behavior.describe_timeline import (
    DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
    DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
    TIMELINE_SIDECAR_SUFFIX,
    call_describe_with_resilience,
    encode_frame_rgb_to_base64,
    load_existing_timeline_point_map,
    parse_batch_descriptions,
)
from annolid.behavior.segment_labeling import (
    BehaviorLabelRateLimitError,
    sleep_with_stop,
)
from annolid.behavior.timeline_sampling import compute_timeline_points, format_hhmmss
from annolid.core.media.video import CV2Video
from annolid.services.caption_service import (
    CaptionCancelledError,
    describe_behavior_frames_with_provider,
)

if TYPE_CHECKING:
    from annolid.gui.widgets.behavior_describe_widget import BehaviorDescribeWidget

logger = logging.getLogger(__name__)


_widget_namespace: Optional[Mapping[str, Any]] = None


def _register_widget_namespace(namespace: Optional[Mapping[str, Any]]) -> None:
    """Register the parent widget module namespace for monkeypatch-compatible lookup."""
    global _widget_namespace
    _widget_namespace = namespace


def _widget_module_attr(name: str, default: Any) -> Any:
    """Resolve attributes via ``behavior_describe_widget`` so monkeypatches keep working."""
    if _widget_namespace is not None and name in _widget_namespace:
        return _widget_namespace[name]
    return default


class BehaviorNarrativeTask(QRunnable):
    """Generate a natural-language behavior description via any configured VLM provider."""

    def __init__(
        self,
        image_paths: Sequence[str] = (),
        widget: Optional["BehaviorDescribeWidget"] = None,
        prompt: str = "",
        model: str = "qwen3-vl",
        provider: str = "ollama",
        settings: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        *,
        video_path: Optional[str] = None,
        frame_indices: Optional[Sequence[int]] = None,
        run_id: int = 0,
        video_cls: Optional[Any] = None,
        describe_fn: Optional[Callable[..., str]] = None,
    ):
        super().__init__()
        self.image_paths = [path for path in (image_paths or ()) if path]
        self.video_path = str(video_path or "").strip() or None
        self.frame_indices = [int(f) for f in (frame_indices or ())]
        self.widget = widget
        self.prompt = prompt
        self.model = model
        self.provider = provider
        self.settings = settings or {}
        self.cancel_event = cancel_event or threading.Event()
        self.run_id = int(run_id or 0)
        self._video_cls = video_cls
        self._describe_fn = describe_fn

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _invoke(self, slot_name: str, *args: Tuple[Any, Any]) -> bool:
        if self.widget is None:
            self.cancel_event.set()
            return False
        try:
            q_args = [QtCore.Q_ARG(arg_type, value) for arg_type, value in args]
            QtCore.QMetaObject.invokeMethod(
                self.widget,
                slot_name,
                QtCore.Qt.QueuedConnection,
                *q_args,
            )
            return True
        except RuntimeError:
            self.cancel_event.set()
            return False

    def _invoke_for_run(
        self,
        base_slot: str,
        run_slot: str,
        *args: Tuple[Any, Any],
    ) -> bool:
        if (
            self.run_id > 0
            and self.widget is not None
            and hasattr(self.widget, run_slot)
        ):
            return self._invoke(run_slot, (int, self.run_id), *args)
        return self._invoke(base_slot, *args)

    def _resolve_image_items(self) -> List[str]:
        if self.image_paths:
            return list(self.image_paths)
        if not self.video_path or not self.frame_indices:
            return []
        cv2_video_cls = self._video_cls or _widget_module_attr("CV2Video", CV2Video)
        video = cv2_video_cls(self.video_path)
        encoded_items: List[str] = []
        try:
            for frame_idx in self.frame_indices:
                if self.cancel_event.is_set():
                    raise CaptionCancelledError("Cancelled by user.")
                try:
                    frame_rgb = video.load_frame(frame_idx)
                    encoded_items.append(encode_frame_rgb_to_base64(frame_rgb))
                except Exception as exc:
                    logger.warning(
                        "Skipping unreadable narrative frame %s in %s: %s",
                        frame_idx,
                        self.video_path,
                        exc,
                    )
        finally:
            video.release()
        return encoded_items

    def run(self) -> None:
        try:
            if self.cancel_event.is_set():
                raise CaptionCancelledError("Cancelled by user.")
            image_items = self._resolve_image_items()
            if not image_items:
                raise ValueError("No images were provided for behavior description.")

            def _on_chunk(chunk: str) -> None:
                if not self.cancel_event.is_set():
                    self._invoke_for_run(
                        "append_behavior_stream_chunk",
                        "append_behavior_stream_chunk_for_run",
                        (str, chunk),
                    )

            describe_fn = self._describe_fn or _widget_module_attr(
                "describe_behavior_frames_with_provider",
                describe_behavior_frames_with_provider,
            )
            behavior_text = describe_fn(
                image_items=image_items,
                prompt=self.prompt,
                provider=self.provider,
                model=self.model,
                settings=self.settings,
                on_chunk=_on_chunk,
                cancel_event=self.cancel_event,
                ollama_module=None,
            )
            if self.cancel_event.is_set():
                raise CaptionCancelledError("Cancelled by user.")
            self._invoke_for_run(
                "update_behavior_status",
                "update_behavior_status_for_run",
                (str, behavior_text),
                (bool, False),
            )
        except CaptionCancelledError:
            self._invoke_for_run(
                "on_behavior_cancelled",
                "on_behavior_cancelled_for_run",
            )
        except Exception as exc:
            error_message = (
                f"An error occurred while generating the behavior description: {exc}."
            )
            self._invoke_for_run(
                "update_behavior_status",
                "update_behavior_status_for_run",
                (str, error_message),
                (bool, True),
            )


class BehaviorTimelineTask(QRunnable):
    """Generate a timestamped behavior timeline by sampling frames over a range."""

    def __init__(
        self,
        *,
        video_path: str,
        fps: float,
        total_frames: int,
        start_time: QtCore.QTime,
        end_time: QtCore.QTime,
        step_seconds: int,
        batch_size: int,
        widget: "BehaviorDescribeWidget",
        base_prompt: str,
        model: str = "qwen3-vl",
        provider: str = "ollama",
        settings: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        subject_term: str = "animal",
        overwrite_existing: bool = False,
        run_id: int = 0,
        sleep_fn: Callable[[Any, float], bool] = sleep_with_stop,
        max_rate_limit_retries: int = 1,
        video_cls: Optional[Any] = None,
        describe_fn: Optional[Callable[..., str]] = None,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.fps = float(fps or 0.0)
        self.total_frames = int(total_frames or 0)
        self.start_time = start_time
        self.end_time = end_time
        self.step_seconds = max(
            1, int(step_seconds or DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS)
        )
        self.batch_size = max(
            1, int(batch_size or DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE)
        )
        self.widget = widget
        self.base_prompt = (base_prompt or "").strip()
        self.model = model
        self.provider = provider
        self.settings = settings or {}
        self.cancel_event = cancel_event or threading.Event()
        self.subject_term = str(subject_term or "animal").strip() or "animal"
        self.overwrite_existing = bool(overwrite_existing)
        self.run_id = int(run_id or 0)
        self.sleep_fn = sleep_fn
        self.max_rate_limit_retries = max(0, int(max_rate_limit_retries))
        self._last_request_at = 0.0
        self._video_cls = video_cls
        self._describe_fn = describe_fn

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _timeline_points(self) -> List[Tuple[int, str]]:
        if self.fps <= 0 or self.total_frames <= 0:
            return []
        if not (self.start_time.isValid() and self.end_time.isValid()):
            return []
        if self.end_time < self.start_time:
            return []

        start_seconds = self.start_time.msecsSinceStartOfDay() / 1000.0
        end_seconds = self.end_time.msecsSinceStartOfDay() / 1000.0
        raw = compute_timeline_points(
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            step_seconds=self.step_seconds,
            fps=self.fps,
            total_frames=self.total_frames,
        )
        return [(frame_idx, format_hhmmss(t)) for frame_idx, t in raw]

    def _build_batch_prompt(self, timestamps: Sequence[str]) -> str:
        return behavior_prompting.build_behavior_timeline_batch_prompt(
            timestamps,
            base_prompt=self.base_prompt,
            subject_term=self.subject_term,
        )

    @staticmethod
    def _encode_frame_rgb_to_base64(frame_rgb: Any) -> str:
        return encode_frame_rgb_to_base64(frame_rgb)

    def _invoke_widget_slot(self, slot_name: str, *args: Tuple[Any, Any]) -> bool:
        """Safely invoke a Qt slot on ``self.widget``, cancelling if deleted."""
        if self.widget is None:
            self.cancel_event.set()
            return False
        try:
            q_args = [QtCore.Q_ARG(arg_type, value) for arg_type, value in args]
            QtCore.QMetaObject.invokeMethod(
                self.widget,
                slot_name,
                QtCore.Qt.QueuedConnection,
                *q_args,
            )
            return True
        except RuntimeError:
            self.cancel_event.set()
            return False

    def _invoke_for_run(
        self,
        base_slot: str,
        run_slot: str,
        *args: Tuple[Any, Any],
    ) -> bool:
        if (
            self.run_id > 0
            and self.widget is not None
            and hasattr(self.widget, run_slot)
        ):
            return self._invoke_widget_slot(run_slot, (int, self.run_id), *args)
        return self._invoke_widget_slot(base_slot, *args)

    def _send_batch(
        self,
        *,
        images: Sequence[str],
        timestamps: Sequence[str],
    ) -> str:
        prompt = self._build_batch_prompt(timestamps)
        describe_fn = self._describe_fn or _widget_module_attr(
            "describe_behavior_frames_with_provider",
            describe_behavior_frames_with_provider,
        )
        request_interval = (
            0.0 if describe_fn is not describe_behavior_frames_with_provider else None
        )
        merged, self._last_request_at, _ = call_describe_with_resilience(
            describe_fn=describe_fn,
            image_items=images,
            prompt=prompt,
            provider=self.provider,
            model=self.model,
            settings=self.settings,
            cancel_event=self.cancel_event,
            ollama_module=None,
            stream=False,
            last_request_at=self._last_request_at,
            request_interval_seconds=request_interval,
            max_rate_limit_retries=self.max_rate_limit_retries,
            sleep_fn=self.sleep_fn,
        )
        if merged and not self.cancel_event.is_set():
            self._invoke_for_run(
                "append_behavior_stream_chunk",
                "append_behavior_stream_chunk_for_run",
                (str, merged.rstrip() + "\n\n"),
            )
        return merged

    def _timeline_sidecar_path(self) -> Path:
        video = Path(self.video_path)
        return video.with_suffix(video.suffix + TIMELINE_SIDECAR_SUFFIX)

    def _load_existing_point_map(self) -> Dict[str, Dict[str, Any]]:
        if self.overwrite_existing:
            return {}
        return load_existing_timeline_point_map(self.video_path)

    @staticmethod
    def _next_frame_from_pairs(
        pairs: Sequence[Tuple[int, str]], index: int
    ) -> Optional[int]:
        next_index = int(index) + 1
        if next_index < 0 or next_index >= len(pairs):
            return None
        try:
            return int(pairs[next_index][0])
        except Exception:
            return None

    def _flush_batch(
        self,
        *,
        batch_images: Sequence[str],
        batch_timestamps: Sequence[str],
        batch_frames: Sequence[int],
        next_frame_by_ts: Dict[str, Optional[int]],
        skipped_count: int,
        pending_completed: int,
        total: int,
        end_frame: int,
        timeline_points: List[Dict[str, Any]],
    ) -> int:
        if not batch_images:
            return pending_completed
        target_done = min(total, skipped_count + pending_completed + len(batch_images))
        self._invoke_for_run(
            "set_status_label",
            "set_status_label_for_run",
            (str, f"{target_done}/{total}"),
        )
        batch_text = self._send_batch(
            images=batch_images,
            timestamps=batch_timestamps,
        )
        if self.cancel_event.is_set():
            raise CaptionCancelledError("Cancelled by user.")

        parsed = parse_batch_descriptions(batch_text, batch_timestamps)
        batch_results: List[Dict[str, Any]] = []
        for idx, ts in enumerate(batch_timestamps):
            description = str(parsed.get(ts, "")).strip()
            if not description:
                continue
            point_next_frame = next_frame_by_ts.get(ts)
            row: Dict[str, Any] = {
                "frame": int(batch_frames[idx]),
                "timestamp": ts,
                "description": description,
            }
            if point_next_frame is not None:
                row["next_frame"] = int(point_next_frame)
            batch_results.append(row)
            timeline_points.append(
                {
                    "frame": int(batch_frames[idx]),
                    "timestamp": ts,
                    "description": description,
                }
            )

        if batch_results:
            last_next_frame: Optional[int] = None
            for offset, row in enumerate(batch_results):
                last_next_frame = row.get("next_frame")
                processed_now = min(
                    total, skipped_count + pending_completed + offset + 1
                )
                progress_payload = json.dumps(
                    {
                        "video_path": self.video_path,
                        "run_id": self.run_id,
                        "total_points": int(total),
                        "processed_points": int(processed_now),
                        "latest_point": row,
                        "next_frame": last_next_frame,
                    },
                    ensure_ascii=False,
                )
                self._invoke_widget_slot(
                    "update_timeline_gui_progress", (str, progress_payload)
                )

            batch_payload = json.dumps(
                {
                    "video_path": self.video_path,
                    "run_id": self.run_id,
                    "step_seconds": self.step_seconds,
                    "prompt": self.base_prompt,
                    "end_frame": end_frame,
                    "points": batch_results,
                    "total_points": int(total),
                    "processed_points": int(target_done),
                    "skipped_points": int(skipped_count),
                    "next_frame": last_next_frame,
                },
                ensure_ascii=False,
            )
            self._invoke_widget_slot("merge_timeline_result", (str, batch_payload))
        return pending_completed + len(batch_images)

    def run(self) -> None:
        try:
            points = self._timeline_points()
            if not points:
                raise ValueError(
                    "No timeline points could be generated for the selected time range."
                )

            total = len(points)
            end_seconds = self.end_time.msecsSinceStartOfDay() / 1000.0
            end_frame = int(round(end_seconds * self.fps)) if self.fps > 0 else 0
            end_frame = max(0, min(end_frame, max(0, self.total_frames - 1)))

            # Map each timestamp to the exact next sampled frame across the full timeline.
            next_frame_by_ts: Dict[str, Optional[int]] = {}
            for idx, (_frame_idx, ts) in enumerate(points):
                next_frame_by_ts[ts] = self._next_frame_from_pairs(points, idx)

            existing_points = self._load_existing_point_map()
            pending_points: List[Tuple[int, str]] = []
            skipped_points: List[Dict[str, Any]] = []
            for frame_idx, timestamp in points:
                existing = existing_points.get(timestamp)
                if existing and str(existing.get("description", "")).strip():
                    skipped_points.append(existing)
                else:
                    pending_points.append((frame_idx, timestamp))

            skipped_count = len(skipped_points)
            if skipped_count > 0:
                self._invoke_for_run(
                    "append_behavior_stream_chunk",
                    "append_behavior_stream_chunk_for_run",
                    (
                        str,
                        f"Resuming timeline: skipped {skipped_count} existing results.\n\n",
                    ),
                )

            timeline_points: List[Dict[str, Any]] = list(skipped_points)
            if not pending_points:
                payload = json.dumps(
                    {
                        "video_path": self.video_path,
                        "run_id": self.run_id,
                        "step_seconds": self.step_seconds,
                        "prompt": self.base_prompt,
                        "end_frame": end_frame,
                        "points": timeline_points,
                        "total_points": int(total),
                        "processed_points": int(total),
                        "skipped_points": int(skipped_count),
                        "overwrite_existing": self.overwrite_existing,
                        "final": True,
                    },
                    ensure_ascii=False,
                )
                self._invoke_widget_slot("merge_timeline_result", (str, payload))
                self._invoke_for_run(
                    "finish_behavior_run",
                    "finish_behavior_run_for_run",
                )
                return

            cv2_video_cls = self._video_cls or _widget_module_attr("CV2Video", CV2Video)
            video = cv2_video_cls(self.video_path)
            batch_images: List[str] = []
            batch_timestamps: List[str] = []
            batch_frames: List[int] = []
            last_frame_idx: Optional[int] = None
            last_frame_image: Optional[str] = None
            pending_completed = 0
            rate_limited = False
            rate_limit_error = ""
            try:
                for frame_idx, timestamp in pending_points:
                    if self.cancel_event.is_set():
                        raise CaptionCancelledError("Cancelled by user.")
                    if frame_idx == last_frame_idx and last_frame_image is not None:
                        encoded = last_frame_image
                    else:
                        try:
                            frame_rgb = video.load_frame(frame_idx)
                            encoded = self._encode_frame_rgb_to_base64(frame_rgb)
                        except Exception as exc:
                            logger.warning(
                                "Skipping unreadable timeline frame %s (%s): %s",
                                frame_idx,
                                timestamp,
                                exc,
                            )
                            pending_completed += 1
                            continue
                        last_frame_idx = frame_idx
                        last_frame_image = encoded

                    batch_images.append(encoded)
                    batch_timestamps.append(timestamp)
                    batch_frames.append(frame_idx)

                    if len(batch_images) < self.batch_size:
                        continue

                    pending_completed = self._flush_batch(
                        batch_images=batch_images,
                        batch_timestamps=batch_timestamps,
                        batch_frames=batch_frames,
                        next_frame_by_ts=next_frame_by_ts,
                        skipped_count=skipped_count,
                        pending_completed=pending_completed,
                        total=total,
                        end_frame=end_frame,
                        timeline_points=timeline_points,
                    )
                    batch_images.clear()
                    batch_timestamps.clear()
                    batch_frames.clear()

                if batch_images:
                    if self.cancel_event.is_set():
                        raise CaptionCancelledError("Cancelled by user.")
                    pending_completed = self._flush_batch(
                        batch_images=batch_images,
                        batch_timestamps=batch_timestamps,
                        batch_frames=batch_frames,
                        next_frame_by_ts=next_frame_by_ts,
                        skipped_count=skipped_count,
                        pending_completed=pending_completed,
                        total=total,
                        end_frame=end_frame,
                        timeline_points=timeline_points,
                    )
            except BehaviorLabelRateLimitError as exc:
                rate_limited = True
                rate_limit_error = str(exc)
            finally:
                video.release()

            if rate_limited and not timeline_points:
                self._invoke_for_run(
                    "update_behavior_status",
                    "update_behavior_status_for_run",
                    (
                        str,
                        f"Provider rate limit reached while generating timeline: {rate_limit_error}",
                    ),
                    (bool, True),
                )
                return

            final_points = [
                {
                    **row,
                    **(
                        {"next_frame": next_frame_by_ts[row["timestamp"]]}
                        if next_frame_by_ts.get(row["timestamp"]) is not None
                        else {}
                    ),
                }
                for row in timeline_points
            ]
            payload_dict: Dict[str, Any] = {
                "video_path": self.video_path,
                "run_id": self.run_id,
                "step_seconds": self.step_seconds,
                "prompt": self.base_prompt,
                "end_frame": end_frame,
                "points": final_points,
                "total_points": int(total),
                "processed_points": int(min(total, skipped_count + pending_completed)),
                "skipped_points": int(skipped_count),
                "overwrite_existing": self.overwrite_existing,
                "final": True,
            }
            if rate_limited:
                payload_dict["rate_limited"] = True
                payload_dict["warning"] = (
                    f"Paused after provider rate limit ({len(final_points)}/{total} "
                    "point(s) saved; re-run to resume)."
                )
            payload = json.dumps(payload_dict, ensure_ascii=False)
            self._invoke_widget_slot("merge_timeline_result", (str, payload))
            self._invoke_for_run(
                "finish_behavior_run",
                "finish_behavior_run_for_run",
            )
        except CaptionCancelledError:
            self._invoke_for_run(
                "on_behavior_cancelled",
                "on_behavior_cancelled_for_run",
            )
        except Exception as exc:
            self._invoke_for_run(
                "update_behavior_status",
                "update_behavior_status_for_run",
                (str, f"An error occurred while generating the timeline: {exc}"),
                (bool, True),
            )
