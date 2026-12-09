"""Headless behavior-description and timeline persistence helpers.

This module contains Qt-free utilities shared by ``BehaviorDescribeWidget``,
background GUI tasks, and Annolid Bot tools for open-ended narrative and
timestamped timeline behavior description.
"""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import inspect
import io
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.behavior import prompting as behavior_prompting
from annolid.behavior.segment_labeling import (
    BehaviorLabelRateLimitError,
    behavior_label_provider_request_interval,
    behavior_label_rate_limit_backoff_seconds,
    infer_behavior_subject_term,
    sleep_with_stop,
)
from annolid.behavior.timeline_sampling import (
    compute_timeline_points,
    format_hhmmss,
    timeline_intervals_to_timestamp_rows,
    timestamp_rows_to_timeline_intervals,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

# Default sampling and persistence constants shared with GUI widgets/tasks.
DEFAULT_BEHAVIOR_SAMPLE_COUNT = 5
DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS = 1
DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE = 12
TIMELINE_CONFIRM_THRESHOLD_WINDOWS = 1800  # ~30 minutes at 1 Hz
TIMELINE_SIDECAR_SUFFIX = ".behavior_timeline.json"
TIMESTAMP_CSV_SUFFIX = "_timestamps.csv"
BEHAVIOR_SEGMENT_LABELS_SUFFIX = "_behavior_segment_labels.json"
TIMELINE_SIDECAR_VERSION = 1
TIMELINE_IMAGE_FORMAT = ".jpg"
TIMELINE_JPEG_QUALITY = 85

_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s+|\d+[.)]\s+)?[\[*_`]*\s*"
    r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})"
    r"\s*[\]*_`]*\s*(?::|[-–—]|(?<=\]))\s*(?P<desc>.+?)\s*$"
)


def sample_uniform_frame_indices(
    start_frame: int,
    end_frame: int,
    sample_count: int,
) -> List[int]:
    """Return sorted, unique, inclusive frame indices uniformly across a range."""
    start = int(start_frame)
    end = int(end_frame)
    if end < start:
        start, end = end, start
    if start == end:
        return [start]
    count = max(1, int(sample_count))
    span = end - start + 1
    if count == 1:
        return [start]
    count = min(count, span)
    if count == span:
        return list(range(start, end + 1))
    step = (end - start) / float(max(1, count - 1))
    selected: List[int] = []
    seen: set[int] = set()
    for idx in range(count):
        frame = max(start, min(end, int(round(start + idx * step))))
        if frame not in seen:
            seen.add(frame)
            selected.append(frame)
    cursor = start
    while len(selected) < count and cursor <= end:
        if cursor not in seen:
            seen.add(cursor)
            selected.append(cursor)
        cursor += 1
    return sorted(selected)


def parse_timestamped_descriptions(text: str) -> Dict[str, str]:
    """Parse ``HH:MM:SS: description`` lines, tolerating bullets/bold/brackets/dashes."""
    parsed: Dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _TIMESTAMP_LINE_RE.match(line)
        if not match:
            continue
        hh = int(match.group("h"))
        mm = int(match.group("m"))
        ss = int(match.group("s"))
        desc = str(match.group("desc") or "").strip()
        if not desc:
            continue
        ts = f"{hh:02d}:{mm:02d}:{ss:02d}"
        parsed[ts] = desc
    return parsed


def parse_batch_descriptions(
    text: str,
    batch_timestamps: Sequence[str],
) -> Dict[str, str]:
    """Parse timestamped descriptions with safe single-frame prose fallback."""
    parsed = parse_timestamped_descriptions(text)
    if parsed or len(batch_timestamps) != 1:
        return parsed
    cleaned = " ".join(
        line.strip().lstrip("-*• ").strip()
        for line in (text or "").splitlines()
        if line.strip() and not line.strip().startswith("```")
    ).strip()
    if cleaned:
        return {str(batch_timestamps[0]): cleaned}
    return {}


def call_describe_with_resilience(
    *,
    describe_fn: Callable[..., str],
    image_items: Sequence[str],
    prompt: str,
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    stream: bool = False,
    last_request_at: float = 0.0,
    request_interval_seconds: Optional[float] = None,
    max_rate_limit_retries: int = 1,
    sleep_fn: Callable[[Any, float], bool] = sleep_with_stop,
) -> Tuple[str, float, int]:
    """Invoke a VLM describe function with pacing and bounded cancellable 429 retry.

    Returns ``(response_text, updated_last_request_at, rate_limit_backoffs)``.
    """
    from annolid.services.caption_service import CaptionCancelledError

    interval = (
        float(request_interval_seconds)
        if request_interval_seconds is not None
        else behavior_label_provider_request_interval(provider, model)
    )
    retries_left = max(0, int(max_rate_limit_retries))
    backoffs = 0
    last_ts = float(last_request_at or 0.0)

    accepts_stream = False
    try:
        sig = inspect.signature(describe_fn)
        accepts_stream = any(
            param.kind == inspect.Parameter.VAR_KEYWORD or name == "stream"
            for name, param in sig.parameters.items()
        )
    except (TypeError, ValueError):
        accepts_stream = False

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise CaptionCancelledError("Cancelled by user.")
        if interval > 0.0 and last_ts > 0.0:
            elapsed = time.monotonic() - last_ts
            wait_s = max(0.0, interval - elapsed)
            if wait_s > 0.0 and sleep_fn(cancel_event, wait_s):
                raise CaptionCancelledError("Cancelled by user.")
        call_kwargs: Dict[str, Any] = {
            "image_items": image_items,
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "settings": settings,
            "cancel_event": cancel_event,
        }
        if ollama_module is not None:
            call_kwargs["ollama_module"] = ollama_module
        if accepts_stream:
            call_kwargs["stream"] = stream
        try:
            text = describe_fn(**call_kwargs)
            last_ts = time.monotonic()
            return str(text or ""), last_ts, backoffs
        except CaptionCancelledError:
            raise
        except Exception as exc:
            last_ts = time.monotonic()
            backoff = behavior_label_rate_limit_backoff_seconds(exc)
            if backoff is None:
                raise
            backoffs += 1
            if retries_left <= 0:
                rate_exc = BehaviorLabelRateLimitError(
                    f"Provider rate limit reached ({provider}:{model}): {exc}"
                )
                setattr(rate_exc, "rate_limit_backoffs", int(backoffs))
                raise rate_exc from exc
            retries_left -= 1
            logger.warning(
                "Behavior describe hit rate limit on %s:%s; backing off %.1fs before retry.",
                provider,
                model,
                backoff,
            )
            if sleep_fn(cancel_event, backoff):
                raise CaptionCancelledError("Cancelled by user.") from exc


def _parse_hhmmss_seconds(timestamp: str) -> Optional[float]:
    parts = [p.strip() for p in str(timestamp or "").strip().split(":")]
    if len(parts) not in (2, 3):
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if len(vals) == 2:
        return vals[0] * 60.0 + vals[1]
    return vals[0] * 3600.0 + vals[1] * 60.0 + vals[2]


def build_timeline_intervals(
    *,
    points: Sequence[Mapping[str, Any]],
    end_frame: int,
    fps: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Convert ordered timestamped points into inclusive non-overlapping intervals."""
    intervals: List[Dict[str, Any]] = []
    if not points:
        return intervals
    ordered: List[Dict[str, Any]] = []
    for point in points:
        if not isinstance(point, Mapping):
            continue
        try:
            frame = int(point.get("frame"))  # type: ignore[arg-type]
        except Exception:
            continue
        description = str(point.get("description", "")).strip()
        if not description:
            continue
        ordered.append(
            {
                "frame": max(0, frame),
                "timestamp": str(point.get("timestamp", "")).strip(),
                "description": description,
            }
        )
    ordered.sort(key=lambda item: (int(item["frame"]), str(item["timestamp"])))
    if not ordered:
        return intervals

    resolved_fps: Optional[float] = None
    if fps is not None:
        try:
            fps_val = float(fps)
            if fps_val > 0.0:
                resolved_fps = fps_val
        except (TypeError, ValueError):
            resolved_fps = None
    if resolved_fps is None and len(ordered) >= 2:
        t0 = _parse_hhmmss_seconds(ordered[0]["timestamp"])
        t1 = _parse_hhmmss_seconds(ordered[-1]["timestamp"])
        df = int(ordered[-1]["frame"]) - int(ordered[0]["frame"])
        if t0 is not None and t1 is not None and (t1 - t0) > 0.0 and df > 0:
            resolved_fps = float(df) / float(t1 - t0)

    max_end = max(int(end_frame), int(ordered[-1]["frame"]))
    for idx, point in enumerate(ordered):
        start_frame = int(point["frame"])
        next_frame = max_end
        if idx + 1 < len(ordered):
            next_frame = int(ordered[idx + 1]["frame"]) - 1
        next_frame = max(start_frame, min(next_frame, max_end))
        if idx + 1 < len(ordered):
            end_time = ordered[idx + 1]["timestamp"]
        elif next_frame > start_frame and resolved_fps is not None:
            end_time = format_hhmmss(float(next_frame) / resolved_fps)
        else:
            end_time = point["timestamp"]
        intervals.append(
            {
                "start_frame": start_frame,
                "end_frame": next_frame,
                "start_time": point["timestamp"],
                "end_time": end_time,
                "description": point["description"],
            }
        )
    return intervals


def infer_behavior_label_from_description(
    description: str,
    candidates: Sequence[str],
) -> str:
    """Match a free-form description to a known behavior label when possible."""
    desc = str(description or "").strip()
    if not desc:
        return ""
    lowered_desc = desc.lower()
    cleaned_candidates = [
        str(c or "").strip() for c in candidates if str(c or "").strip()
    ]
    for cand in cleaned_candidates:
        if lowered_desc == cand.lower():
            return cand
    # Check longer multi-word candidates first so e.g. "front groom" wins over "groom".
    for cand in sorted(cleaned_candidates, key=len, reverse=True):
        if re.search(rf"\b{re.escape(cand.lower())}\b", lowered_desc):
            return cand
    return desc


def timeline_sidecar_path(video_path: Optional[str | Path]) -> Optional[Path]:
    if not video_path:
        return None
    video = Path(video_path)
    return video.with_suffix(video.suffix + TIMELINE_SIDECAR_SUFFIX)


def timeline_timestamp_csv_path(video_path: Optional[str | Path]) -> Optional[Path]:
    if not video_path:
        return None
    video = Path(video_path)
    return video.parent / f"{video.stem}{TIMESTAMP_CSV_SUFFIX}"


def timeline_behavior_log_json_path(video_path: Optional[str | Path]) -> Optional[Path]:
    if not video_path:
        return None
    video = Path(video_path)
    return video.parent / f"{video.stem}{BEHAVIOR_SEGMENT_LABELS_SUFFIX}"


def load_existing_timeline_point_map(
    video_path: Optional[str | Path],
) -> Dict[str, Dict[str, Any]]:
    """Load saved per-timestamp descriptions from the timeline sidecar JSON."""
    sidecar = timeline_sidecar_path(video_path)
    if sidecar is None or not sidecar.exists():
        return {}
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    points = payload.get("points")
    if not isinstance(points, list):
        return {}
    mapping: Dict[str, Dict[str, Any]] = {}
    for point in points:
        if not isinstance(point, dict):
            continue
        ts = str(point.get("timestamp", "")).strip()
        desc = str(point.get("description", "")).strip()
        if not ts or not desc:
            continue
        try:
            frame = int(point.get("frame"))  # type: ignore[arg-type]
        except Exception:
            continue
        mapping[ts] = {"frame": frame, "timestamp": ts, "description": desc}
    return mapping


def load_timeline_from_disk(
    video_path: Optional[str | Path],
    *,
    fps: float,
    num_frames: int,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Load cached timeline points and intervals from sidecar JSON or CSV fallback."""
    sidecar = timeline_sidecar_path(video_path)
    if sidecar is not None and sidecar.exists():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                raw_points = payload.get("points")
                if isinstance(raw_points, list):
                    try:
                        end_frame = int(
                            payload.get("end_frame", max(0, int(num_frames) - 1))
                        )
                    except Exception:
                        end_frame = max(0, int(num_frames) - 1)
                    mapping: Dict[str, Dict[str, Any]] = {}
                    cleaned_points: List[Dict[str, Any]] = []
                    for point in raw_points:
                        if not isinstance(point, dict):
                            continue
                        ts = str(point.get("timestamp", "")).strip()
                        desc = str(point.get("description", "")).strip()
                        if not ts:
                            continue
                        try:
                            frame = int(point.get("frame"))  # type: ignore[arg-type]
                        except Exception:
                            continue
                        row = {"frame": frame, "timestamp": ts, "description": desc}
                        mapping[ts] = row
                        cleaned_points.append(row)
                    saved_fps: Optional[float] = None
                    try:
                        raw_fps = payload.get("fps")
                        if raw_fps is not None and float(raw_fps) > 0.0:
                            saved_fps = float(raw_fps)
                    except Exception:
                        saved_fps = None
                    intervals = build_timeline_intervals(
                        points=cleaned_points,
                        end_frame=end_frame,
                        fps=saved_fps,
                    )
                    if intervals:
                        return mapping, intervals
                entries = payload.get("entries")
                if isinstance(entries, list):
                    intervals = []
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        try:
                            start_frame = int(entry.get("start_frame", -1))
                            end_frame = int(entry.get("end_frame", -1))
                        except Exception:
                            continue
                        if start_frame < 0 or end_frame < start_frame:
                            continue
                        text = str(entry.get("description", "")).strip()
                        if not text:
                            continue
                        intervals.append(
                            {
                                "start_frame": start_frame,
                                "end_frame": end_frame,
                                "start_time": str(entry.get("start_time", "")),
                                "end_time": str(entry.get("end_time", "")),
                                "description": text,
                            }
                        )
                    if intervals:
                        intervals.sort(key=lambda item: int(item["start_frame"]))
                        return {}, intervals
        except Exception as exc:
            logger.warning("Failed to load timeline sidecar %s: %s", sidecar, exc)

    csv_path = timeline_timestamp_csv_path(video_path)
    if csv_path is not None and csv_path.exists():
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            intervals = timestamp_rows_to_timeline_intervals(rows, fps=fps)
            if intervals:
                return {}, intervals
        except Exception as exc:
            logger.warning("Failed to load timestamp CSV %s: %s", csv_path, exc)
    return {}, []


def save_timeline_timestamp_csv(
    video_path: Optional[str | Path],
    intervals: Sequence[Mapping[str, Any]],
    *,
    fps: float,
    subject: str = "Subject 1",
) -> Optional[Path]:
    """Atomically export timeline intervals to Annolid ``_timestamps.csv``."""
    csv_path = timeline_timestamp_csv_path(video_path)
    if csv_path is None:
        return None
    rows = timeline_intervals_to_timestamp_rows(
        intervals,
        fps=fps,
        subject=subject,
    )
    if not rows:
        return None
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Trial time", "Recording time", "Subject", "Behavior", "Event"])
    for row in rows:
        writer.writerow(row)
    atomic_write_text(csv_path, buf.getvalue(), encoding="utf-8")
    return csv_path


def save_timeline_sidecar(
    video_path: Optional[str | Path],
    *,
    fps: float,
    num_frames: int,
    intervals: Sequence[Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
    end_frame: int,
    step_seconds: int,
    prompt: str,
    subject: str = "Subject 1",
) -> Tuple[Optional[Path], Optional[Path]]:
    """Atomically persist timeline sidecar JSON and timestamp CSV."""
    sidecar = timeline_sidecar_path(video_path)
    if sidecar is None:
        return None, None
    payload = {
        "version": TIMELINE_SIDECAR_VERSION,
        "video_path": str(video_path),
        "fps": float(fps),
        "num_frames": int(num_frames),
        "step_seconds": int(step_seconds),
        "generated_at": datetime.now(timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec="seconds")
        + "Z",
        "prompt": str(prompt or ""),
        "end_frame": int(end_frame),
        "points": [dict(p) for p in points],
        "entries": [dict(i) for i in intervals],
    }
    saved_sidecar: Optional[Path] = None
    try:
        atomic_write_json(sidecar, payload, indent=2, ensure_ascii=False)
        saved_sidecar = sidecar
    except Exception as exc:
        logger.warning("Failed to save timeline sidecar %s: %s", sidecar, exc)

    saved_csv: Optional[Path] = None
    try:
        saved_csv = save_timeline_timestamp_csv(
            video_path,
            intervals,
            fps=fps,
            subject=subject,
        )
    except Exception as exc:
        logger.warning("Failed to save timeline timestamp CSV: %s", exc)
    return saved_sidecar, saved_csv


def save_timeline_segment_log(
    video_path: Optional[str | Path],
    *,
    fps: float,
    intervals: Sequence[Mapping[str, Any]],
    step_seconds: int,
    prompt: str,
    evaluated_segments: int,
    skipped_segments: int,
    subject: str = "Subject 1",
    known_labels: Sequence[str] = (),
) -> Optional[Path]:
    """Atomically persist timeline descriptions to ``_behavior_segment_labels.json``."""
    log_path = timeline_behavior_log_json_path(video_path)
    if log_path is None:
        return None
    fps_val = float(fps or 0.0)
    segment_frames = (
        max(1, int(round(float(step_seconds) * fps_val)))
        if fps_val > 0 and step_seconds > 0
        else 1
    )
    predictions: List[Dict[str, Any]] = []
    for item in intervals:
        try:
            start_frame = int(item.get("start_frame", 0))
            end_frame = int(item.get("end_frame", start_frame))
        except Exception:
            continue
        description = str(item.get("description", "")).strip()
        if not description:
            continue
        inferred_label = (
            infer_behavior_label_from_description(description, known_labels)
            if known_labels
            else description
        )
        predictions.append(
            {
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "subject": str(subject or "Subject 1"),
                "label": inferred_label,
                "description": description,
                "timestamp": str(item.get("start_time", "")).strip(),
                "confidence": 1.0,
            }
        )
    payload: Dict[str, Any] = {
        "video_path": str(video_path or ""),
        "mode": "timeline_describe",
        "labels_used": list(known_labels),
        "segment_frames": int(segment_frames),
        "segment_seconds": float(max(1, int(step_seconds))),
        "sample_frames_per_segment": 1,
        "evaluated_segments": int(max(0, evaluated_segments)),
        "labeled_segments": int(len(predictions)),
        "skipped_segments": int(max(0, skipped_segments)),
        "predictions": predictions,
        "prompt": str(prompt or "").strip(),
        "generated_at": datetime.now().isoformat(),
    }
    try:
        atomic_write_json(log_path, payload, indent=2, ensure_ascii=False)
        return log_path
    except Exception as exc:
        logger.warning("Failed to save timeline segment log %s: %s", log_path, exc)
        return None


def encode_frame_rgb_to_base64(
    frame_rgb: Any,
    *,
    image_format: str = TIMELINE_IMAGE_FORMAT,
    jpeg_quality: int = TIMELINE_JPEG_QUALITY,
) -> str:
    """Encode an RGB numpy array into a base64-encoded image string."""
    if frame_rgb is None:
        raise ValueError("Empty frame cannot be encoded.")
    import cv2  # type: ignore

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    fmt = str(image_format or TIMELINE_IMAGE_FORMAT)
    if fmt.lower() in {".jpg", ".jpeg"}:
        ok, encoded = cv2.imencode(
            fmt,
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
    else:
        ok, encoded = cv2.imencode(fmt, frame_bgr)
    if not ok:
        raise RuntimeError("Failed to encode video frame.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _run_behavior_summary_mode(
    *,
    video: Any,
    resolved_video: Path,
    resolved_start: int,
    resolved_end: int,
    sample_count: int,
    base_prompt: str,
    resolved_provider: str,
    resolved_model: str,
    inferred_subject: str,
    cfg_settings: Dict[str, Any],
    describe_fn: Callable[..., str],
    request_interval: Optional[float],
    max_rate_limit_retries: int,
    sleep_fn: Callable[[Any, float], bool],
    cancel_event: Optional[threading.Event],
    emit_progress: Callable[[Dict[str, Any]], None],
    caption_cancelled_cls: type[Exception],
) -> Dict[str, Any]:
    sampled_frames = sample_uniform_frame_indices(
        resolved_start,
        resolved_end,
        max(1, int(sample_count or DEFAULT_BEHAVIOR_SAMPLE_COUNT)),
    )
    emit_progress(
        {
            "stage": "decoding_frames",
            "percent": 20,
            "processed_points": 0,
            "total_points": len(sampled_frames),
        }
    )
    encoded_images: List[str] = []
    decoded_frames: List[int] = []
    for frame_idx in sampled_frames:
        if cancel_event is not None and cancel_event.is_set():
            raise caption_cancelled_cls("Cancelled by user.")
        try:
            frame_rgb = video.load_frame(frame_idx)
            encoded_images.append(encode_frame_rgb_to_base64(frame_rgb))
            decoded_frames.append(frame_idx)
        except Exception as exc:
            logger.warning(
                "Skipping unreadable frame %s in %s: %s",
                frame_idx,
                resolved_video,
                exc,
            )
    if not encoded_images:
        return {
            "ok": False,
            "error": "Unable to decode frames for behavior description.",
            "video_path": str(resolved_video),
        }
    emit_progress(
        {
            "stage": "model_request",
            "percent": 60,
            "processed_points": len(decoded_frames),
            "total_points": len(sampled_frames),
        }
    )
    description, _, _ = call_describe_with_resilience(
        describe_fn=describe_fn,
        image_items=encoded_images,
        prompt=base_prompt,
        provider=resolved_provider,
        model=resolved_model,
        settings=cfg_settings,
        cancel_event=cancel_event,
        stream=False,
        request_interval_seconds=request_interval,
        max_rate_limit_retries=max_rate_limit_retries,
        sleep_fn=sleep_fn,
    )
    emit_progress(
        {
            "stage": "complete",
            "percent": 100,
            "processed_points": len(decoded_frames),
            "total_points": len(sampled_frames),
        }
    )
    return {
        "ok": True,
        "mode": "summary",
        "video_path": str(resolved_video),
        "provider": resolved_provider,
        "model": resolved_model,
        "subject_term": inferred_subject,
        "start_frame": int(resolved_start),
        "end_frame": int(resolved_end),
        "sampled_frames": list(decoded_frames),
        "description": str(description or "").strip(),
    }


def _run_behavior_timeline_mode(
    *,
    video: Any,
    resolved_video: Path,
    total_frames: int,
    fps: float,
    resolved_start: int,
    resolved_end: int,
    start_s: float,
    end_s: float,
    step_seconds: int,
    batch_size: int,
    overwrite_existing: bool,
    base_prompt: str,
    resolved_provider: str,
    resolved_model: str,
    inferred_subject: str,
    cfg_settings: Dict[str, Any],
    known_labels: Sequence[str],
    describe_fn: Callable[..., str],
    request_interval: Optional[float],
    max_rate_limit_retries: int,
    sleep_fn: Callable[[Any, float], bool],
    cancel_event: Optional[threading.Event],
    emit_progress: Callable[[Dict[str, Any]], None],
    caption_cancelled_cls: type[Exception],
) -> Dict[str, Any]:
    if fps <= 0:
        return {
            "ok": False,
            "error": "Video FPS is unavailable; timeline mode requires valid FPS.",
            "video_path": str(resolved_video),
        }
    step_s = max(1, int(step_seconds or DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS))
    batch_n = max(1, int(batch_size or DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE))
    raw_points = compute_timeline_points(
        start_seconds=start_s,
        end_seconds=end_s,
        step_seconds=step_s,
        fps=fps,
        total_frames=total_frames,
    )
    if not raw_points:
        return {
            "ok": False,
            "error": "No timeline points could be computed for the requested range.",
            "video_path": str(resolved_video),
        }
    points = [(frame_idx, format_hhmmss(t)) for frame_idx, t in raw_points]
    total_points = len(points)
    existing_map = (
        {}
        if bool(overwrite_existing)
        else load_existing_timeline_point_map(resolved_video)
    )
    pending: List[Tuple[int, str]] = []
    skipped_points: List[Dict[str, Any]] = []
    for frame_idx, ts in points:
        existing = existing_map.get(ts)
        if existing and str(existing.get("description", "")).strip():
            skipped_points.append(existing)
        else:
            pending.append((frame_idx, ts))

    timeline_points: List[Dict[str, Any]] = list(skipped_points)
    last_frame_idx: Optional[int] = None
    last_encoded: Optional[str] = None
    last_request_at = 0.0
    total_backoffs = 0
    pending_done = 0
    batch_images: List[str] = []
    batch_timestamps: List[str] = []
    batch_frames: List[int] = []

    def _persist_snapshot() -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        Optional[Path],
        Optional[Path],
        Optional[Path],
    ]:
        by_ts: Dict[str, Dict[str, Any]] = {}
        for row in timeline_points:
            by_ts[str(row["timestamp"])] = dict(row)
        sorted_pts = sorted(
            by_ts.values(),
            key=lambda item: (int(item["frame"]), str(item["timestamp"])),
        )
        intervals = build_timeline_intervals(
            points=sorted_pts,
            end_frame=resolved_end,
            fps=fps,
        )
        sidecar_p: Optional[Path] = None
        csv_p: Optional[Path] = None
        log_p: Optional[Path] = None
        if sorted_pts:
            sidecar_p, csv_p = save_timeline_sidecar(
                resolved_video,
                fps=fps,
                num_frames=total_frames,
                intervals=intervals,
                points=sorted_pts,
                end_frame=resolved_end,
                step_seconds=step_s,
                prompt=base_prompt,
            )
            log_p = save_timeline_segment_log(
                resolved_video,
                fps=fps,
                intervals=intervals,
                step_seconds=step_s,
                prompt=base_prompt,
                evaluated_segments=total_points,
                skipped_segments=len(skipped_points),
                known_labels=known_labels,
            )
        return sorted_pts, intervals, sidecar_p, csv_p, log_p

    newly_described = 0

    def _flush() -> None:
        nonlocal last_request_at, total_backoffs, pending_done, newly_described
        if not batch_images:
            return
        batch_prompt = behavior_prompting.build_behavior_timeline_batch_prompt(
            batch_timestamps,
            base_prompt=base_prompt,
            subject_term=inferred_subject,
        )
        batch_text, last_request_at, backoffs = call_describe_with_resilience(
            describe_fn=describe_fn,
            image_items=batch_images,
            prompt=batch_prompt,
            provider=resolved_provider,
            model=resolved_model,
            settings=cfg_settings,
            cancel_event=cancel_event,
            stream=False,
            last_request_at=last_request_at,
            request_interval_seconds=request_interval,
            max_rate_limit_retries=max_rate_limit_retries,
            sleep_fn=sleep_fn,
        )
        total_backoffs += backoffs
        parsed = parse_batch_descriptions(batch_text, batch_timestamps)
        latest_row: Optional[Dict[str, Any]] = None
        for idx_in_batch, ts_val in enumerate(batch_timestamps):
            desc_val = str(parsed.get(ts_val, "")).strip()
            if not desc_val:
                continue
            latest_row = {
                "frame": int(batch_frames[idx_in_batch]),
                "timestamp": ts_val,
                "description": desc_val,
            }
            timeline_points.append(latest_row)
            newly_described += 1
        pending_done += len(batch_images)
        _persist_snapshot()
        processed_now = min(total_points, len(skipped_points) + pending_done)
        pct = int((processed_now * 100) / max(1, total_points))
        emit_progress(
            {
                "stage": "batch_complete",
                "percent": pct,
                "processed_points": processed_now,
                "total_points": total_points,
                "skipped_points": len(skipped_points),
                "latest_point": latest_row,
            }
        )

    emit_progress(
        {
            "stage": "starting",
            "percent": int((len(skipped_points) * 100) / max(1, total_points)),
            "processed_points": len(skipped_points),
            "total_points": total_points,
            "skipped_points": len(skipped_points),
        }
    )

    rate_limited = False
    rate_limit_error = ""
    try:
        for frame_idx, ts in pending:
            if cancel_event is not None and cancel_event.is_set():
                raise caption_cancelled_cls("Cancelled by user.")
            if frame_idx == last_frame_idx and last_encoded is not None:
                encoded = last_encoded
            else:
                try:
                    frame_rgb = video.load_frame(frame_idx)
                    encoded = encode_frame_rgb_to_base64(frame_rgb)
                except Exception as exc:
                    logger.warning(
                        "Skipping unreadable timeline frame %s (%s): %s",
                        frame_idx,
                        ts,
                        exc,
                    )
                    pending_done += 1
                    continue
                last_frame_idx = frame_idx
                last_encoded = encoded
            batch_images.append(encoded)
            batch_timestamps.append(ts)
            batch_frames.append(frame_idx)
            if len(batch_images) >= batch_n:
                _flush()
                batch_images.clear()
                batch_timestamps.clear()
                batch_frames.clear()
        if batch_images:
            if cancel_event is not None and cancel_event.is_set():
                raise caption_cancelled_cls("Cancelled by user.")
            _flush()
    except BehaviorLabelRateLimitError as exc:
        total_backoffs += int(getattr(exc, "rate_limit_backoffs", 1) or 1)
        rate_limited = True
        rate_limit_error = str(exc)
    except caption_cancelled_cls:
        sorted_points, intervals, sidecar_path, csv_path, log_path = _persist_snapshot()
        return {
            "ok": False,
            "cancelled": True,
            "partial": bool(sorted_points),
            "mode": "timeline",
            "error": "Behavior description cancelled.",
            "video_path": str(resolved_video),
            "described_points": int(len(sorted_points)),
            "total_points": int(total_points),
            "points": sorted_points,
            "intervals": intervals,
            "sidecar_json": str(sidecar_path) if sidecar_path else "",
            "timestamps_csv": str(csv_path) if csv_path else "",
            "behavior_log_json": str(log_path) if log_path else "",
        }

    sorted_points, intervals, sidecar_path, csv_path, log_path = _persist_snapshot()
    lines = [f"{row['timestamp']}: {row['description']}" for row in sorted_points]
    result_payload: Dict[str, Any] = {
        "ok": (not rate_limited) or (newly_described > 0),
        "mode": "timeline",
        "video_path": str(resolved_video),
        "provider": resolved_provider,
        "model": resolved_model,
        "subject_term": inferred_subject,
        "start_frame": int(resolved_start),
        "end_frame": int(resolved_end),
        "step_seconds": int(step_s),
        "total_points": int(total_points),
        "skipped_points": int(len(skipped_points)),
        "described_points": int(len(sorted_points)),
        "rate_limit_backoffs": int(total_backoffs),
        "points": sorted_points,
        "intervals": intervals,
        "description": "\n".join(lines),
        "sidecar_json": str(sidecar_path) if sidecar_path else "",
        "timestamps_csv": str(csv_path) if csv_path else "",
        "behavior_log_json": str(log_path) if log_path else "",
    }
    if rate_limited:
        result_payload["rate_limited"] = True
        result_payload["partial"] = True
        result_payload["warning"] = (
            f"Paused after provider rate limit with {len(sorted_points)}/{total_points} "
            "point(s) saved; re-run to resume."
        )
        if newly_described == 0:
            result_payload["error"] = rate_limit_error
    return result_payload


def describe_video_behavior_headless(
    *,
    video_path: str | Path,
    mode: str = "summary",
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    sample_count: int = DEFAULT_BEHAVIOR_SAMPLE_COUNT,
    step_seconds: int = DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
    batch_size: int = DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
    subject_term: str = "",
    video_description: str = "",
    instance_count: Optional[int] = None,
    experiment_context: str = "",
    behavior_definitions: str = "",
    focus_points: str = "",
    prompt: str = "",
    overwrite_existing: bool = False,
    provider: str = "",
    model: str = "",
    settings: Optional[Mapping[str, Any]] = None,
    known_labels: Sequence[str] = (),
    cancel_event: Optional[threading.Event] = None,
    provider_fn: Optional[Callable[..., str]] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    sleep_fn: Callable[[Any, float], bool] = sleep_with_stop,
    max_rate_limit_retries: int = 1,
) -> Dict[str, Any]:
    """Run narrative summary or stepped timeline behavior description headlessly."""
    from annolid.core.media.video import CV2Video, resolve_segment_frame_bounds
    from annolid.services.caption_service import (
        CaptionCancelledError,
        describe_behavior_frames_with_provider,
    )
    from annolid.utils.llm_settings import load_llm_settings, resolve_llm_config

    resolved_video = Path(video_path).expanduser().resolve()
    if not resolved_video.exists() or not resolved_video.is_file():
        return {
            "ok": False,
            "error": f"Video file not found: {video_path}",
            "video_path": str(video_path),
        }

    mode_norm = str(mode or "summary").strip().lower()
    if mode_norm not in {"summary", "timeline"}:
        return {
            "ok": False,
            "error": "mode must be 'summary' or 'timeline'",
            "video_path": str(resolved_video),
        }

    cfg_settings = dict(settings) if settings is not None else load_llm_settings()
    resolved_provider = str(provider or "").strip()
    resolved_model = str(model or "").strip()
    if not resolved_provider or not resolved_model:
        llm_cfg = resolve_llm_config(
            provider=resolved_provider or None,
            model=resolved_model or None,
            persist=False,
        )
        resolved_provider = resolved_provider or llm_cfg.provider
        resolved_model = resolved_model or llm_cfg.model

    inferred_subject = infer_behavior_subject_term(
        str(resolved_video),
        explicit_subject_term=subject_term,
        context_text=" ".join(
            str(v or "")
            for v in (
                video_description,
                experiment_context,
                behavior_definitions,
                focus_points,
            )
        ),
    )
    describe_fn = provider_fn or describe_behavior_frames_with_provider
    request_interval = 0.0 if provider_fn is not None else None

    def _emit_progress(info: Dict[str, Any]) -> None:
        if callable(on_progress):
            try:
                on_progress(dict(info))
            except (
                RuntimeError,
                TypeError,
                ValueError,
                OSError,
                AttributeError,
                KeyError,
            ):
                logger.debug(
                    "Behavior timeline progress callback failed",
                    exc_info=True,
                )

    video = CV2Video(resolved_video)
    try:
        total_frames = int(video.total_frames() or 0)
        fps = float(video.get_fps() or 0.0)
        if total_frames <= 0:
            return {
                "ok": False,
                "error": "Video contains no readable frames.",
                "video_path": str(resolved_video),
            }
        resolved_start, resolved_end = resolve_segment_frame_bounds(
            total_frames=total_frames,
            fps=fps,
            start_frame=start_frame,
            end_frame=end_frame,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        if resolved_end < resolved_start:
            resolved_start, resolved_end = resolved_end, resolved_start

        start_s = float(resolved_start) / fps if fps > 0 else 0.0
        end_s = float(resolved_end) / fps if fps > 0 else 0.0
        segment_label = (
            f"{format_hhmmss(start_s)}-{format_hhmmss(end_s)} "
            f"(frames {resolved_start}-{resolved_end})"
        )
        base_prompt = str(prompt or "").strip() or (
            behavior_prompting.build_behavior_narrative_prompt(
                segment_label=segment_label,
                subject_term=inferred_subject,
                video_description=video_description,
                instance_count=instance_count,
                experiment_context=experiment_context,
                behavior_definitions=behavior_definitions,
                focus_points=focus_points,
            )
        )

        if mode_norm == "summary":
            return _run_behavior_summary_mode(
                video=video,
                resolved_video=resolved_video,
                resolved_start=resolved_start,
                resolved_end=resolved_end,
                sample_count=sample_count,
                base_prompt=base_prompt,
                resolved_provider=resolved_provider,
                resolved_model=resolved_model,
                inferred_subject=inferred_subject,
                cfg_settings=cfg_settings,
                describe_fn=describe_fn,
                request_interval=request_interval,
                max_rate_limit_retries=max_rate_limit_retries,
                sleep_fn=sleep_fn,
                cancel_event=cancel_event,
                emit_progress=_emit_progress,
                caption_cancelled_cls=CaptionCancelledError,
            )

        return _run_behavior_timeline_mode(
            video=video,
            resolved_video=resolved_video,
            total_frames=total_frames,
            fps=fps,
            resolved_start=resolved_start,
            resolved_end=resolved_end,
            start_s=start_s,
            end_s=end_s,
            step_seconds=step_seconds,
            batch_size=batch_size,
            overwrite_existing=overwrite_existing,
            base_prompt=base_prompt,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
            inferred_subject=inferred_subject,
            cfg_settings=cfg_settings,
            known_labels=known_labels,
            describe_fn=describe_fn,
            request_interval=request_interval,
            max_rate_limit_retries=max_rate_limit_retries,
            sleep_fn=sleep_fn,
            cancel_event=cancel_event,
            emit_progress=_emit_progress,
            caption_cancelled_cls=CaptionCancelledError,
        )
    except CaptionCancelledError:
        return {
            "ok": False,
            "cancelled": True,
            "error": "Behavior description cancelled.",
            "video_path": str(resolved_video),
        }
    except BehaviorLabelRateLimitError as exc:
        return {
            "ok": False,
            "rate_limited": True,
            "error": str(exc),
            "video_path": str(resolved_video),
        }
    finally:
        video.release()
