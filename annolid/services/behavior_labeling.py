"""Non-Qt behavior segment labeling helpers, interval builders, and CSV/JSON exporters."""

from __future__ import annotations

import csv
from datetime import datetime
import io
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from annolid.behavior.event_utils import (
    aggregate_aggression_bout_summary,
    aggression_sub_event_schema,
    parse_aggression_sub_event_counts,
)
from annolid.behavior.labels import behavior_label_key
from annolid.behavior.segment_labeling import (
    behavior_segment_resume_key,
    normalize_behavior_segment_prediction_for_log,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = [
    "behavior_ranges_from_events",
    "build_behavior_label_action_payload",
    "build_grid_description_fallback",
    "build_uniform_intervals",
    "filter_resumed_intervals",
    "is_placeholder_behavior_label",
    "normalize_committed_behavior_prediction",
    "save_behavior_segment_labeling_log",
    "save_behavior_timestamps_csv",
    "select_label_by_motion_affinity",
    "uniform_segment_frame_indices",
]

_VIDEO_EXT_TOKENS = frozenset({"mp4", "avi", "mov", "mkv", "m4v", "wmv", "flv"})
_ACTIVE_MOTION_HINTS = (
    "walk",
    "run",
    "move",
    "rear",
    "jump",
    "climb",
    "chase",
    "aggress",
    "attack",
    "explor",
    "travel",
    "locomot",
)
_PASSIVE_MOTION_HINTS = (
    "rest",
    "sleep",
    "still",
    "idle",
    "freeze",
    "groom",
    "sit",
    "eat",
    "drink",
    "sniff",
)


def is_placeholder_behavior_label(label: str) -> bool:
    """Return True when ``label`` looks like an auto-generated placeholder name."""
    value = str(label or "").strip().lower()
    if not value:
        return True
    key = behavior_label_key(value)
    if re.fullmatch(r"behavior[_\-\s]?\d+", value):
        return True
    if re.fullmatch(r"behavior_\d+", key):
        return True
    if (
        value.startswith(("behavior in ", "behaviour in "))
        or key.startswith(("behavior_in_", "behaviour_in_"))
    ) and (
        re.search(r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b", value) is not None
        or bool(_VIDEO_EXT_TOKENS.intersection(key.split("_")))
    ):
        return True
    return value in {"behavior", "behaviour", "label", "placeholder"}


def behavior_ranges_from_events(events: List[object]) -> List[Dict[str, Any]]:
    """Convert start/end timeline behavior events into sorted frame intervals."""
    grouped: Dict[tuple, List[object]] = {}
    for event in events:
        behavior = str(getattr(event, "behavior", "") or "").strip()
        if not behavior:
            continue
        subject = getattr(event, "subject", None)
        grouped.setdefault((behavior, subject), []).append(event)

    ranges: List[Dict[str, Any]] = []
    for (behavior, subject), group in grouped.items():
        group_sorted = sorted(
            group,
            key=lambda evt: (
                int(getattr(evt, "frame", 0)),
                str(getattr(evt, "event", "")),
            ),
        )
        open_frame: Optional[int] = None
        for evt in group_sorted:
            label = str(getattr(evt, "event", "") or "").strip().lower()
            frame = int(getattr(evt, "frame", 0))
            if label == "start":
                open_frame = frame
            elif label == "end":
                start = frame if open_frame is None else open_frame
                end = frame
                if end < start:
                    start, end = end, start
                ranges.append(
                    {
                        "start_frame": int(start),
                        "end_frame": int(end),
                        "subject": subject,
                        "seed_behavior": behavior,
                    }
                )
                open_frame = None
        if open_frame is not None:
            ranges.append(
                {
                    "start_frame": int(open_frame),
                    "end_frame": int(open_frame),
                    "subject": subject,
                    "seed_behavior": behavior,
                }
            )
    return sorted(
        ranges, key=lambda item: (int(item["start_frame"]), int(item["end_frame"]))
    )


def build_uniform_intervals(
    total_frames: int, segment_frames: int
) -> List[Dict[str, Any]]:
    """Build contiguous uniform frame intervals spanning ``[0, total_frames - 1]``."""
    intervals: List[Dict[str, Any]] = []
    last = int(total_frames) - 1
    step = max(1, int(segment_frames))
    start = 0
    while start <= last:
        end = min(last, start + step - 1)
        intervals.append(
            {
                "start_frame": int(start),
                "end_frame": int(end),
                "subject": None,
                "seed_behavior": None,
            }
        )
        start = end + 1
    return intervals


def filter_resumed_intervals(
    intervals: List[Dict[str, Any]],
    resumed_predictions: List[Dict[str, Any]],
    resumed_skipped_predictions: List[Dict[str, Any]],
    *,
    default_subject: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter resumed predictions to ``intervals`` and return remaining intervals."""
    if not (resumed_predictions or resumed_skipped_predictions):
        return list(intervals), [], []

    subj = str(default_subject or "").strip()

    def _resume_key(record: Dict[str, Any]):
        return behavior_segment_resume_key(record, default_subject=subj)

    current_ranges = {_resume_key(item) for item in intervals}
    kept_predictions = [
        pred for pred in resumed_predictions if _resume_key(pred) in current_ranges
    ]
    kept_skipped = [
        pred
        for pred in resumed_skipped_predictions
        if _resume_key(pred) in current_ranges
    ]
    existing_ranges = {_resume_key(pred) for pred in [*kept_predictions, *kept_skipped]}
    remaining = [item for item in intervals if _resume_key(item) not in existing_ranges]
    return remaining, kept_predictions, kept_skipped


def uniform_segment_frame_indices(
    start_frame: int, end_frame: int, sample_count: int
) -> List[int]:
    """Return sorted unique frame indices evenly sampled across a segment."""
    start = int(start_frame)
    end = int(end_frame)
    if end < start:
        start, end = end, start
    if start == end:
        return [start]
    count = max(1, int(sample_count))
    span = end - start + 1
    count = min(count, span)
    if count == span:
        return list(range(start, end + 1))
    step = (end - start) / float(max(1, count - 1))
    frames = [int(round(start + (idx * step))) for idx in range(count)]
    return sorted({max(start, min(end, frame)) for frame in frames})


def select_label_by_motion_affinity(
    *,
    labels: List[str],
    motion_score: float,
) -> Optional[str]:
    """Heuristically select an active vs. passive behavior label by motion score."""
    if not labels:
        return None

    def _score(label: str) -> float:
        text = str(label).strip().lower()
        active = float(sum(1 for token in _ACTIVE_MOTION_HINTS if token in text))
        passive = float(sum(1 for token in _PASSIVE_MOTION_HINTS if token in text))
        return active - passive

    ranked = sorted(
        (str(label), _score(str(label))) for label in labels if str(label).strip()
    )
    if not ranked:
        return None
    if motion_score >= 2.0:
        return max(ranked, key=lambda item: item[1])[0]
    return min(ranked, key=lambda item: item[1])[0]


def build_grid_description_fallback(
    *,
    segment_text: str,
    motion_score: float,
    mean_delta: float,
) -> str:
    return (
        f"{segment_text} Observed temporal change across tiles "
        f"(motion_score={motion_score:.2f}, mean_delta={mean_delta:.2f})."
    )


def save_behavior_timestamps_csv(
    video_file: str,
    behavior_controller: Any,
    *,
    timestamp_estimator: Callable[[int], Optional[float]],
) -> Dict[str, Any]:
    """Atomically export timeline behavior events to ``<video_stem>_timestamps.csv``."""
    if behavior_controller is None:
        return {"ok": False, "error": "Behavior controller unavailable."}
    video_text = str(video_file or "").strip()
    if not video_text:
        return {"ok": False, "error": "No video file is loaded."}

    video_path = Path(video_text)
    output_path = video_path.with_name(f"{video_path.stem}_timestamps.csv")
    rows = behavior_controller.export_rows(
        timestamp_fallback=lambda evt: timestamp_estimator(evt.frame)
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Trial time", "Recording time", "Subject", "Behavior", "Event"])
    for row in rows:
        writer.writerow(row)
    atomic_write_text(output_path, buf.getvalue(), encoding="utf-8")
    return {"ok": True, "path": str(output_path), "rows": len(rows)}


def save_behavior_segment_labeling_log(
    video_file: str,
    *,
    mode: str,
    labels_used: List[str],
    segment_frames: int,
    segment_seconds: float,
    sample_frames_per_segment: int,
    evaluated_segments: int,
    skipped_segments: int,
    predictions: List[Dict[str, Any]],
    skipped_predictions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Atomically write ``<video_stem>_behavior_segment_labels.json``."""
    video_text = str(video_file or "").strip()
    if not video_text:
        return {"ok": False, "error": "No video file is loaded."}
    try:
        video_path = Path(video_text)
        output_path = video_path.with_name(
            f"{video_path.stem}_behavior_segment_labels.json"
        )
        normalized_predictions = [
            normalize_behavior_segment_prediction_for_log(pred) for pred in predictions
        ]
        normalized_skipped_predictions = [
            normalize_behavior_segment_prediction_for_log(pred)
            for pred in list(skipped_predictions or [])
        ]
        aggression_summary = aggregate_aggression_bout_summary(normalized_predictions)
        payload: Dict[str, Any] = {
            "video_path": str(video_path),
            "mode": str(mode or "uniform"),
            "labels_used": list(labels_used),
            "segment_frames": int(segment_frames),
            "segment_seconds": float(segment_seconds),
            "sample_frames_per_segment": int(sample_frames_per_segment),
            "visual_input_mode": "frame_grid",
            "evaluated_segments": int(evaluated_segments),
            "labeled_segments": int(len(normalized_predictions)),
            "skipped_segments": int(skipped_segments),
            "predictions": list(normalized_predictions),
            "skipped_predictions": list(normalized_skipped_predictions),
            "event_schema": aggression_sub_event_schema(),
            "aggression_bout_summary": aggression_summary,
            "generated_at": datetime.now().isoformat(),
        }
        atomic_write_json(output_path, payload, indent=2, ensure_ascii=False)
        return {
            "ok": True,
            "path": str(output_path),
            "rows": len(normalized_predictions),
            "skipped_rows": len(normalized_skipped_predictions),
        }
    except Exception as exc:
        logger.debug(
            "Failed saving behavior segment labeling log for %s: %s",
            video_file,
            exc,
            exc_info=True,
        )
        return {"ok": False, "error": str(exc)}


def normalize_committed_behavior_prediction(
    prediction: Dict[str, Any],
    *,
    resolved_subject: Any,
) -> Dict[str, Any]:
    """Normalize a single VLM behavior prediction dict for timeline commit/logging."""
    label = str(prediction.get("label") or "").strip()
    start_frame = int(prediction.get("start_frame") or 0)
    end_frame = int(prediction.get("end_frame") or start_frame)
    normalized: Dict[str, Any] = {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "subject": resolved_subject,
        "label": label,
        "classification": label,
        "confidence": float(prediction.get("confidence") or 0.0),
        "description": str(prediction.get("description") or "").strip(),
        "model_description": str(prediction.get("model_description") or "").strip(),
        "description_source": str(prediction.get("description_source") or "").strip(),
        "grid_image_path": str(prediction.get("grid_image_path") or "").strip(),
        "grid_frame_description": str(
            prediction.get("grid_frame_description") or ""
        ).strip(),
        "aggression_sub_events": parse_aggression_sub_event_counts(
            prediction.get("aggression_sub_events")
            or prediction.get("sub_events")
            or prediction.get("subevents")
        ),
    }
    visual_evidence = prediction.get("visual_evidence")
    if isinstance(visual_evidence, dict):
        normalized["visual_evidence"] = dict(visual_evidence)
        if not normalized["grid_image_path"]:
            normalized["grid_image_path"] = str(
                visual_evidence.get("grid_image_path") or ""
            ).strip()
        if not normalized["grid_frame_description"]:
            normalized["grid_frame_description"] = str(
                visual_evidence.get("grid_frame_description") or ""
            ).strip()
    return normalized


def build_behavior_label_action_payload(
    context: Dict[str, Any],
    *,
    queued: bool,
    in_progress: bool,
    labeled_segments: Optional[int] = None,
    timestamp_result: Optional[Dict[str, Any]] = None,
    behavior_log_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a structured bot-action result payload for behavior labeling runs."""
    evaluated = int(context.get("evaluated_segments") or 0)
    resumed = int(context.get("resumed_segments") or 0)
    payload: Dict[str, Any] = {
        "ok": True,
        "queued": bool(queued),
        "in_progress": bool(in_progress),
        "mode": str(context.get("mode") or "uniform"),
        "labeled_segments": (
            int(labeled_segments)
            if labeled_segments is not None
            else len(context.get("predictions") or [])
        ),
        "evaluated_segments": evaluated,
        "skipped_segments": int(context.get("skipped_segments") or 0),
        "resumed_segments": resumed,
        "remaining_segments": max(0, evaluated - resumed),
        "segment_frames": int(context.get("segment_frames") or 1),
        "segment_seconds": float(context.get("segment_seconds") or 0.0),
        "sample_frames_per_segment": int(context.get("sample_frames_per_segment") or 4),
        "visual_input_mode": str(context.get("visual_input_mode") or "frame_grid"),
        "use_defined_behavior_list": bool(
            context.get("use_defined_behavior_list", True)
        ),
        "labels_used": list(context.get("labels") or []),
        "video_description": str(context.get("video_description") or ""),
        "instance_count": context.get("instance_count"),
        "experiment_context": str(context.get("experiment_context") or ""),
        "behavior_definitions": str(context.get("behavior_definitions") or ""),
        "focus_points": str(context.get("focus_points") or ""),
    }
    if timestamp_result is not None:
        payload["timestamps_csv"] = str(timestamp_result.get("path") or "")
        payload["timestamps_rows"] = int(timestamp_result.get("rows") or 0)
    if behavior_log_result is not None:
        payload["behavior_log_json"] = str(behavior_log_result.get("path") or "")
        payload["behavior_log_rows"] = int(behavior_log_result.get("rows") or 0)
    return payload
