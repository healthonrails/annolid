"""Worker orchestration and preview/fallback helpers for AIChatBehaviorMixin."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from qtpy import QtCore

from annolid.gui.qt_threads import anchor_thread, configure_worker_thread_stack
from annolid.gui.workers import FlexibleWorker

logger = logging.getLogger(__name__)

__all__ = [
    "_build_behavior_label_run_context",
    "_finalize_empty_behavior_predictions",
    "_handle_active_behavior_preview_stage",
    "_handle_skipped_behavior_preview",
    "_launch_behavior_segment_worker_thread",
    "_merge_fallback_behavior_predictions",
    "_resolve_video_metadata_for_behavior",
]


def _resolve_video_metadata_for_behavior(
    host: object, video_path: str
) -> tuple[str, int, float]:
    open_video = getattr(host, "openVideo", None)
    video_text = str(video_path or "").strip()
    if video_text:
        if not callable(open_video):
            raise RuntimeError("Video opening is unavailable.")
        open_video(
            from_video_list=True,
            video_path=video_text,
            programmatic_call=True,
        )
    resolved_video_path = str(getattr(host, "video_file", "") or "").strip()
    if not resolved_video_path:
        resolved_video_path = video_text
    if not resolved_video_path:
        raise RuntimeError("No video is loaded.")

    total_frames = int(getattr(host, "num_frames", 0) or 0)
    fps = float(getattr(host, "fps", 0.0) or 0.0)
    if total_frames <= 0 or fps <= 0.0:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(resolved_video_path))
        try:
            if total_frames <= 0 and cap.isOpened():
                total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            if fps <= 0.0 and cap.isOpened():
                fps = max(0.0, float(cap.get(cv2.CAP_PROP_FPS) or 0.0))
        finally:
            cap.release()
    if total_frames <= 0:
        raise RuntimeError("No video is loaded.")
    return resolved_video_path, total_frames, fps


def _build_behavior_label_run_context(
    widget: Any,
    *,
    host: object,
    behavior_controller: object,
    mode: str,
    labels: List[str],
    segment_frames: int,
    segment_seconds: float,
    sample_frames_per_segment: int,
    request_interval_seconds: float,
    evaluated_segments: int,
    resumed_predictions: List[Dict[str, Any]],
    resumed_skipped_predictions: List[Dict[str, Any]],
    use_defined_behavior_list: bool,
    subject: str,
    video_description: str,
    instance_count: Optional[int],
    experiment_context: str,
    behavior_definitions: str,
    focus_points: str,
    subject_term: str,
    resume_log_path: str,
    include_processed_offset: bool = False,
) -> Dict[str, Any]:
    processed = int(len(resumed_predictions) + len(resumed_skipped_predictions))
    ctx: Dict[str, Any] = {
        "host": host,
        "behavior_controller": behavior_controller,
        "mode": mode,
        "labels": list(labels),
        "segment_frames": int(segment_frames),
        "segment_seconds": float(segment_seconds),
        "sample_frames_per_segment": int(sample_frames_per_segment),
        "visual_input_mode": "frame_grid",
        "request_interval_seconds": float(request_interval_seconds),
        "evaluated_segments": int(evaluated_segments),
        "processed_segments": processed,
        "skipped_segments": int(len(resumed_skipped_predictions)),
        "predictions": list(resumed_predictions),
        "skipped_predictions": list(resumed_skipped_predictions),
        "use_defined_behavior_list": bool(use_defined_behavior_list),
        "default_subject": str(subject or "").strip() or None,
        "timestamp_provider": widget._behavior_label_timestamp_provider(host),
        "video_description": str(video_description or "").strip(),
        "instance_count": instance_count,
        "experiment_context": str(experiment_context or "").strip(),
        "behavior_definitions": str(behavior_definitions or "").strip(),
        "focus_points": str(focus_points or "").strip(),
        "subject_term": str(subject_term or "").strip(),
        "resumed_segments": int(len(resumed_predictions)),
        "resume_log_json": resume_log_path,
    }
    if include_processed_offset:
        ctx["processed_offset"] = processed
    return ctx


def _launch_behavior_segment_worker_thread(
    widget: Any,
    *,
    resolved_video_path: str,
    intervals: List[Dict[str, Any]],
    labels: List[str],
    sample_frames_per_segment: int,
    llm_profile: str,
    llm_provider: str,
    llm_model: str,
    video_description: str,
    normalized_instance_count: Optional[int],
    experiment_context: str,
    behavior_definitions: str,
    focus_points: str,
    subject_term: str,
    resumed_predictions: List[Dict[str, Any]],
    resumed_skipped_predictions: List[Dict[str, Any]],
    evaluated_segments: int,
) -> None:
    thread = configure_worker_thread_stack(QtCore.QThread())
    worker = FlexibleWorker(
        widget._run_behavior_segment_vlm_worker,
        video_path=str(resolved_video_path),
        intervals=list(intervals),
        labels=list(labels),
        sample_frames_per_segment=int(sample_frames_per_segment),
        llm_profile=str(llm_profile or ""),
        llm_provider=str(llm_provider or ""),
        llm_model=str(llm_model or ""),
        video_description=str(video_description or "").strip(),
        instance_count=normalized_instance_count,
        experiment_context=str(experiment_context or "").strip(),
        behavior_definitions=str(behavior_definitions or "").strip(),
        focus_points=str(focus_points or "").strip(),
        subject_term=str(subject_term or "").strip(),
        prior_predictions=list(resumed_predictions),
    )
    worker.moveToThread(thread)
    thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
    worker.progress_signal.connect(
        widget._on_behavior_label_progress, QtCore.Qt.QueuedConnection
    )
    worker.preview_signal.connect(
        widget._on_behavior_label_preview, QtCore.Qt.QueuedConnection
    )
    worker.finished_signal.connect(
        widget._on_behavior_label_finished, QtCore.Qt.QueuedConnection
    )
    worker.finished_signal.connect(thread.quit, QtCore.Qt.QueuedConnection)
    anchor_thread(
        thread,
        worker,
        on_finished=widget._clear_behavior_label_thread_refs,
    )

    widget._behavior_label_worker = worker
    widget._behavior_label_thread = thread
    widget._set_behavior_progress_ui(
        visible=True,
        percent=int(
            ((len(resumed_predictions) + len(resumed_skipped_predictions)) * 100)
            / max(1, evaluated_segments)
        ),
        text=f"Labeling {len(intervals)} segment(s)…",
    )
    thread.start()


def _handle_active_behavior_preview_stage(
    widget: Any,
    context: Dict[str, Any],
    payload: Dict[str, Any],
    status: str,
    evaluated_for_progress: int,
    progress_value: int,
) -> None:
    active_index = int(payload.get("index") or 0)
    total = int(payload.get("total") or evaluated_for_progress or 0)
    start_frame = int(payload.get("start_frame") or 0)
    end_frame = int(payload.get("end_frame") or start_frame)
    if status == "building_grid":
        message = (
            f"Preparing behavior grid {active_index}/{max(1, total)} "
            f"(frames {start_frame}-{end_frame}); {progress_value}% complete."
        )
    else:
        attempt = str(payload.get("attempt") or "model").strip()
        message = (
            f"Labeling behavior grid {active_index}/{max(1, total)} "
            f"with {attempt}; {progress_value}% complete."
        )
    widget._set_behavior_progress_ui(
        visible=True,
        percent=progress_value,
        text=f"Segment {active_index}/{max(1, total)} ({status.replace('_', ' ')})",
    )
    widget.status_label.setText(message)
    widget._set_bot_action_result(
        "label_behavior_segments",
        {
            "ok": True,
            "queued": False,
            "in_progress": True,
            "mode": str(context.get("mode") or "uniform"),
            "active_status": status,
            "active_segment": active_index,
            "active_attempt": str(payload.get("attempt") or ""),
            "evaluated_segments": int(context.get("evaluated_segments") or 0),
            "labeled_segments": len(context.get("predictions") or []),
            "skipped_segments": int(context.get("skipped_segments") or 0),
            "resumed_segments": int(context.get("resumed_segments") or 0),
            "remaining_segments": max(
                0,
                int(context.get("evaluated_segments") or 0)
                - int(context.get("resumed_segments") or 0),
            ),
            "labels_used": list(context.get("labels") or []),
        },
    )


def _handle_skipped_behavior_preview(
    widget: Any,
    context: Dict[str, Any],
    payload: Dict[str, Any],
    status: str,
    progress_value: int,
) -> None:
    context["skipped_segments"] = int(context["skipped_segments"]) + 1
    if status in {"no_behavior", "unclassified"}:
        skipped_prediction = payload.get("skipped_prediction")
        if isinstance(skipped_prediction, dict):
            widget._commit_behavior_label_skipped_prediction(
                context, skipped_prediction
            )
    if status == "rate_limited":
        context["rate_limited"] = True
        context["rate_limit_error"] = str(payload.get("error") or "")
        widget.status_label.setText(
            "Behavior labeling paused after provider rate limit; "
            f"{progress_value}% complete."
        )
    elif status == "empty_response":
        context["empty_response_error"] = str(payload.get("error") or "")
        widget.status_label.setText(
            "Behavior labeling received empty model responses; "
            f"{progress_value}% complete."
        )
    elif status == "no_behavior":
        widget.status_label.setText(
            f"Segment {context['processed_segments']}/{context.get('evaluated_segments')} has no listed behavior; {progress_value}% complete."
        )
    elif status == "unclassified":
        widget.status_label.setText(
            f"Segment {context['processed_segments']}/{context.get('evaluated_segments')} returned an unsupported label; saved model description; {progress_value}% complete."
        )
    else:
        widget.status_label.setText(
            f"Skipped segment {context['processed_segments']}/{context.get('evaluated_segments')}; {progress_value}% complete."
        )
    widget._save_behavior_segment_progress(force_timestamps=False)


def _merge_fallback_behavior_predictions(
    widget: Any,
    context: Dict[str, Any],
    payload: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    predictions = list(context.get("predictions") or [])
    skipped_predictions = list(context.get("skipped_predictions") or [])

    def _range_key(item: Dict[str, Any]) -> tuple[int, int]:
        try:
            return (
                int(item.get("start_frame") or -1),
                int(item.get("end_frame") or -1),
            )
        except Exception:
            return (-1, -1)

    fallback_predictions = list(payload.get("predictions") or [])
    if fallback_predictions:
        existing_ranges = {_range_key(pred) for pred in predictions}
        for pred in fallback_predictions:
            pred_range = _range_key(pred)
            if pred_range not in existing_ranges:
                normalized = widget._commit_behavior_label_prediction(context, pred)
                if normalized is not None:
                    predictions.append(normalized)
                    existing_ranges.add(pred_range)
        context["predictions"] = predictions

    fallback_skipped = list(payload.get("skipped_predictions") or [])
    if fallback_skipped:
        existing_skipped = {
            _range_key(pred) for pred in skipped_predictions if isinstance(pred, dict)
        }
        for pred in fallback_skipped:
            pred_range = _range_key(pred)
            if pred_range not in existing_skipped:
                normalized = widget._commit_behavior_label_skipped_prediction(
                    context, pred
                )
                if normalized is not None:
                    skipped_predictions.append(normalized)
                    existing_skipped.add(pred_range)
        context["skipped_predictions"] = skipped_predictions

    return predictions, skipped_predictions


def _finalize_empty_behavior_predictions(
    widget: Any,
    context: Dict[str, Any],
    payload: Dict[str, Any],
    skipped_predictions: List[Dict[str, Any]],
) -> None:
    if skipped_predictions:
        context["skipped_segments"] = max(
            int(context.get("skipped_segments") or 0),
            int(payload.get("skipped_segments") or 0),
            len(skipped_predictions),
        )
        widget._behavior_label_run_context = context
        save_result = widget._save_behavior_segment_progress(force_timestamps=True)
        widget._behavior_label_run_context = {}
        behavior_log_result = dict(save_result.get("behavior_log_result") or {})
        widget._set_bot_action_result(
            "label_behavior_segments",
            {
                "ok": True,
                "queued": False,
                "in_progress": False,
                "mode": str(context.get("mode") or "uniform"),
                "labeled_segments": 0,
                "evaluated_segments": int(context.get("evaluated_segments") or 0),
                "skipped_segments": int(context.get("skipped_segments") or 0),
                "behavior_log_json": str(behavior_log_result.get("path") or ""),
                "behavior_log_rows": int(behavior_log_result.get("rows") or 0),
                "behavior_log_skipped_rows": int(
                    behavior_log_result.get("skipped_rows") or 0
                ),
            },
        )
        widget.status_label.setText(
            "Behavior labeling finished with no listed behaviors detected; saved segment log."
        )
        return
    if bool(context.get("rate_limited")):
        error_text = str(
            context.get("rate_limit_error") or "Provider rate limit reached."
        )
        widget._set_bot_action_result(
            "label_behavior_segments",
            {"ok": False, "rate_limited": True, "error": error_text},
        )
        widget.status_label.setText(
            "Behavior labeling paused after provider rate limit."
        )
        return
    if bool(context.get("empty_response_paused")):
        error_text = str(
            context.get("empty_response_error")
            or "Provider returned empty behavior-label responses."
        )
        widget._set_bot_action_result(
            "label_behavior_segments",
            {"ok": False, "empty_response_paused": True, "error": error_text},
        )
        widget.status_label.setText(
            "Behavior labeling paused after empty model responses."
        )
        return
    widget._set_bot_action_result(
        "label_behavior_segments",
        {
            "ok": False,
            "error": "Model did not return usable labels for any segment.",
        },
    )
    widget.status_label.setText("Bot action failed: no usable segment labels.")
