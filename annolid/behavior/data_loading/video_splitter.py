from __future__ import annotations

import bisect
from collections import defaultdict
import csv
import inspect
import itertools
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annolid.datasets._utils import sanitize_filename_component
from annolid.utils.atomic_io import atomic_write_text

logger = logging.getLogger(__name__)

# Constants for file paths and split ratio
BASE_FOLDER = "behavior_videos"
OUTPUT_VIDEO_FOLDER = "behavior_video_clips"
TRAIN_JSONL_PATH = "train_video_annotations.jsonl"
TEST_JSONL_PATH = "test_video_annotations.jsonl"
TRAIN_SPLIT_RATIO = 0.97
_SUPPORTED_VIDEO_EXTS = (
    ".mpg",
    ".mpeg",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
)


def _open_video_file_clip(video_file_path: str):
    try:
        from moviepy import VideoFileClip
    except ImportError:
        from moviepy.editor import VideoFileClip
    return VideoFileClip(video_file_path)


def _probe_video_duration_seconds(video_file_path: str | Path) -> float:
    """Probe video duration via OpenCV metadata first, falling back to MoviePy."""
    try:
        from annolid.utils.video_probe import probe_video_metadata

        meta = probe_video_metadata(video_file_path)
        if (
            meta is not None
            and meta.frame_count > 0
            and math.isfinite(float(meta.fps))
            and float(meta.fps) > 0.0
        ):
            dur = float(meta.frame_count) / float(meta.fps)
            if math.isfinite(dur) and dur > 0.0:
                return dur
    except Exception:
        logger.debug(
            "OpenCV duration probe failed for %s; falling back to MoviePy",
            video_file_path,
            exc_info=True,
        )

    with _open_video_file_clip(str(video_file_path)) as video:
        raw_dur = float(getattr(video, "duration", 0.0) or 0.0)
        if not math.isfinite(raw_dur) or raw_dur <= 0.0:
            raise ValueError(
                f"Unable to determine valid positive duration for video {video_file_path}."
            )
        return raw_dur


def _format_sec(value: float) -> str:
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _unique_segment_path(
    output_folder: str | Path,
    base_name: str,
    used_paths: Optional[set[str]] = None,
) -> str:
    folder = Path(output_folder)
    candidate = folder / f"{base_name}.mp4"
    if used_paths is None:
        return str(candidate)
    norm = os.path.normcase(str(candidate))
    idx = 1
    while norm in used_paths:
        candidate = folder / f"{base_name}_{idx}.mp4"
        norm = os.path.normcase(str(candidate))
        idx += 1
    used_paths.add(norm)
    return str(candidate)


def extract_video_segment(
    video_file_path,
    start_time,
    end_time,
    output_path,
    *,
    timeout: Optional[float] = 300.0,
):
    """Atomically extract a video segment between ``start_time`` and ``end_time``."""
    s_val = float(start_time)
    e_val = float(end_time)
    if not (math.isfinite(s_val) and math.isfinite(e_val)):
        raise ValueError(
            f"start_time ({start_time}) and end_time ({end_time}) must be finite."
        )
    if s_val < 0.0 or e_val <= s_val:
        raise ValueError(
            f"Expected 0 <= start_time < end_time, got [{s_val}, {e_val}]."
        )

    src_path = Path(video_file_path).expanduser().resolve()
    dst_path = Path(output_path).expanduser().resolve()
    if src_path == dst_path:
        raise ValueError("output_path must differ from video_file_path.")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = dst_path.suffix or ".mp4"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst_path.parent),
        prefix=f".{dst_path.stem}.",
        suffix=f".tmp{suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.unlink(missing_ok=True)

    ffmpeg_bin: Optional[str] = None
    try:
        from annolid.core.media.audio import _resolve_ffmpeg_binary

        ffmpeg_bin = _resolve_ffmpeg_binary()
    except Exception:
        ffmpeg_bin = None

    try:
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{s_val:.6f}",
                "-i",
                str(src_path),
                "-t",
                f"{(e_val - s_val):.6f}",
                "-c",
                "copy",
                str(tmp_path),
            ]
            run_kwargs: dict[str, Any] = {
                "capture_output": True,
                "stdin": subprocess.DEVNULL,
            }
            if os.name == "nt":
                run_kwargs["creationflags"] = 0x08000000
            proc = subprocess.run(cmd, timeout=timeout, check=False, **run_kwargs)
            if proc.returncode != 0:
                err_msg = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                raise OSError(f"ffmpeg failed extracting segment: {err_msg}")
        else:
            from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

            sig_params = inspect.signature(ffmpeg_extract_subclip).parameters
            if "outputfile" in sig_params:
                ffmpeg_extract_subclip(
                    str(src_path), s_val, e_val, outputfile=str(tmp_path)
                )
            else:
                ffmpeg_extract_subclip(
                    str(src_path), s_val, e_val, targetname=str(tmp_path)
                )

        if tmp_path.exists():
            os.replace(tmp_path, dst_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def create_annotation_entry(
    behavior, video_segment_path, prompt="<video> What is the behavior in the video?"
):
    """Creates a JSONL entry for a video segment."""
    return {"query": prompt, "response": behavior, "videos": [video_segment_path]}


def _normalize_event_token(raw_event: object) -> str:
    text = str(raw_event or "").strip().lower()
    if text in {"state start", "start", "point", "b", "begin"}:
        return "start"
    if text in {"state stop", "stop", "e", "end"}:
        return "stop"
    return text


def _parse_event_time(raw_time: object) -> Optional[float]:
    if raw_time is None:
        return None
    text = str(raw_time).strip()
    if not text:
        return None
    try:
        from annolid.behavior.events import parse_recording_seconds

        val = parse_recording_seconds(text)
        if val is not None and math.isfinite(float(val)):
            return float(val)
    except (ImportError, TypeError, ValueError):
        pass
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_behavior_events(csv_path):
    """Parses start and stop events from a behavior CSV file (UTF-8 / UTF-8-SIG safe)."""
    start_events, stop_events = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            if not row:
                continue
            parsed_time = _parse_event_time(
                row.get("Recording time", row.get("Time", row.get("Trial time")))
            )
            if parsed_time is None:
                continue
            behavior = str(row.get("Behavior") or "").strip()
            if not behavior:
                continue
            event_kind = _normalize_event_token(row.get("Event"))
            subject = str(row.get("Subject") or "").strip()
            entry: Dict[str, Any] = {"time": parsed_time, "behavior": behavior}
            if subject:
                entry["subject"] = subject
            if event_kind == "start":
                start_events.append(entry)
            elif event_kind == "stop":
                stop_events.append(entry)
    return start_events, stop_events


def _pair_behavior_intervals(
    start_events: Sequence[Dict[str, Any]],
    stop_events: Sequence[Dict[str, Any]],
    *,
    video_duration: Optional[float] = None,
    close_unmatched_to_duration: bool = False,
) -> List[Tuple[Dict[str, Any], float, float]]:
    """Pair start and stop events in O(N log N) without mutating caller lists."""
    stops_by_key: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for stop in stop_events:
        try:
            t_stop = float(stop["time"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(t_stop):
            continue
        key = (str(stop.get("subject") or ""), str(stop.get("behavior") or ""))
        stops_by_key[key].append(t_stop)
    for times in stops_by_key.values():
        times.sort()

    ordered_starts = []
    for start in start_events:
        try:
            t_start = float(start["time"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(t_start):
            ordered_starts.append((t_start, start))
    ordered_starts.sort(key=lambda pair: pair[0])

    paired: List[Tuple[Dict[str, Any], float, float]] = []
    for start_time, start_event in ordered_starts:
        key = (
            str(start_event.get("subject") or ""),
            str(start_event.get("behavior") or ""),
        )
        cand_stops = stops_by_key.get(key)
        end_time: Optional[float] = None
        if cand_stops:
            pos = bisect.bisect_right(cand_stops, start_time)
            if pos < len(cand_stops):
                end_time = cand_stops.pop(pos)
        if (
            end_time is None
            and close_unmatched_to_duration
            and video_duration is not None
            and math.isfinite(float(video_duration))
            and start_time < float(video_duration)
        ):
            end_time = float(video_duration)
        if end_time is not None:
            lo = max(0.0, start_time)
            hi = (
                min(float(video_duration), end_time)
                if video_duration is not None and math.isfinite(float(video_duration))
                else end_time
            )
            if hi > lo:
                paired.append((start_event, lo, hi))
    return paired


def find_gaps(start_events, stop_events, video_duration, gap_duration):
    """Finds gaps between behavior events to sample as 'Others'."""
    vid_dur = float(video_duration)
    gap_d = float(gap_duration)
    if not math.isfinite(vid_dur) or vid_dur < 0.0:
        raise ValueError(
            f"video_duration must be finite and non-negative, got {video_duration!r}."
        )
    if not math.isfinite(gap_d) or gap_d <= 0.0:
        raise ValueError(
            f"gap_duration must be finite and positive, got {gap_duration!r}."
        )

    paired = _pair_behavior_intervals(
        start_events,
        stop_events,
        video_duration=vid_dur,
        close_unmatched_to_duration=True,
    )
    intervals = [(lo, hi) for _evt, lo, hi in paired]

    # Merge overlapping active spans so an earlier-ending nested event never
    # creates a false 'Others' gap inside a longer ongoing behavior.
    merged: list[tuple[float, float]] = []
    for s_t, e_t in sorted(intervals):
        if e_t <= s_t:
            continue
        if merged and s_t <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_t))
        else:
            merged.append((s_t, e_t))

    gaps = []
    last_end_time = 0.0
    for s_t, e_t in merged:
        if (s_t - last_end_time) + 1e-9 >= gap_d:
            gaps.append((last_end_time, s_t))
        last_end_time = max(last_end_time, e_t)

    if (vid_dur - last_end_time) + 1e-9 >= gap_d:
        gaps.append((last_end_time, vid_dur))

    return gaps


def sample_segments_from_gaps(
    gaps,
    video_file_path,
    video_name,
    gap_duration,
    behavior_label="Others",
    *,
    output_folder: Optional[str | Path] = None,
):
    """Samples segments from the gaps and returns annotation entries for 'Others' behavior."""
    gap_d = float(gap_duration)
    if not math.isfinite(gap_d) or gap_d <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    safe_video = sanitize_filename_component(video_name, fallback="video")
    target_dir = OUTPUT_VIDEO_FOLDER if output_folder is None else output_folder
    used_paths: set[str] = set()
    entries = []
    for start, end in gaps:
        num_segments = max(
            0, int(math.floor((float(end) - float(start)) / gap_d + 1e-9))
        )
        for i in range(num_segments):
            segment_start = float(start) + i * gap_d
            segment_end = min(float(end), segment_start + gap_d)
            if segment_end <= segment_start:
                continue
            segment_path = _unique_segment_path(
                target_dir,
                f"{safe_video}_other_{_format_sec(segment_start)}-{_format_sec(segment_end)}",
                used_paths,
            )
            extract_video_segment(
                video_file_path, segment_start, segment_end, segment_path
            )
            entries.append(create_annotation_entry(behavior_label, segment_path))
    return entries


def sample_limited_segments_from_gaps(
    gaps,
    video_file_path,
    video_name,
    gap_duration,
    max_count,
    behavior_label="Others",
    *,
    output_folder: Optional[str | Path] = None,
):
    """Samples segments from the gaps with a limit on the number of segments for 'Others' behavior."""
    gap_d = float(gap_duration)
    if not math.isfinite(gap_d) or gap_d <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    limit = int(max_count)
    if limit <= 0:
        return []
    safe_video = sanitize_filename_component(video_name, fallback="video")
    target_dir = OUTPUT_VIDEO_FOLDER if output_folder is None else output_folder
    used_paths: set[str] = set()
    entries = []
    for start, end in gaps:
        num_segments = max(
            0, int(math.floor((float(end) - float(start)) / gap_d + 1e-9))
        )
        for i in range(min(num_segments, limit - len(entries))):
            segment_start = float(start) + i * gap_d
            segment_end = min(float(end), segment_start + gap_d)
            if segment_end <= segment_start:
                continue
            segment_path = _unique_segment_path(
                target_dir,
                f"{safe_video}_other_{_format_sec(segment_start)}-{_format_sec(segment_end)}",
                used_paths,
            )
            extract_video_segment(
                video_file_path, segment_start, segment_end, segment_path
            )
            entries.append(create_annotation_entry(behavior_label, segment_path))
            if len(entries) >= limit:
                break
        if len(entries) >= limit:
            break
    return entries


def process_video_file(
    csv_path,
    video_file_path,
    gap_duration=5,
    *,
    output_folder: Optional[str | Path] = None,
    video_name_prefix: Optional[str] = None,
):
    """Processes a video file by extracting labeled and limited 'Others' segments."""
    gap_d = float(gap_duration)
    if not math.isfinite(gap_d) or gap_d <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    start_events, stop_events = parse_behavior_events(csv_path)
    video_duration = _probe_video_duration_seconds(video_file_path)

    raw_video_name = (
        video_name_prefix
        if video_name_prefix
        else os.path.splitext(os.path.basename(video_file_path))[0]
    )
    video_name = sanitize_filename_component(raw_video_name, fallback="video")
    target_dir = OUTPUT_VIDEO_FOLDER if output_folder is None else output_folder
    used_paths: set[str] = set()

    # Extract labeled segments clamped to [0, video_duration]
    labeled_entries = []
    behavior_counts = defaultdict(int)
    for start_event, start_time, end_time in _pair_behavior_intervals(
        start_events,
        stop_events,
        video_duration=video_duration,
        close_unmatched_to_duration=False,
    ):
        behavior = start_event["behavior"]
        safe_behavior = sanitize_filename_component(behavior, fallback="behavior")
        segment_path = _unique_segment_path(
            target_dir,
            f"{video_name}_{safe_behavior}_{_format_sec(start_time)}-{_format_sec(end_time)}",
            used_paths,
        )
        extract_video_segment(video_file_path, start_time, end_time, segment_path)
        labeled_entries.append(create_annotation_entry(behavior, segment_path))
        behavior_counts[behavior] += 1

    # Determine max count among labeled behaviors
    max_behavior_count = max(behavior_counts.values(), default=0)

    # Extract "Others" segments, limited by max_behavior_count
    gaps = find_gaps(start_events, list(stop_events), video_duration, gap_d)
    other_entries = sample_limited_segments_from_gaps(
        gaps,
        video_file_path,
        video_name,
        gap_d,
        max_behavior_count,
        output_folder=target_dir,
    )

    return labeled_entries + other_entries


def _write_jsonl_atomic(path: str | Path, records: list[dict]) -> None:
    payload = (
        "\n".join(json.dumps(entry) for entry in records) + "\n" if records else ""
    )
    atomic_write_text(Path(path), payload, encoding="utf-8")


def _safe_split_index(n: int, train_ratio: float) -> int:
    ratio = float(train_ratio)
    if not math.isfinite(ratio):
        raise ValueError(f"train_ratio must be finite, got {train_ratio!r}.")
    if n <= 0:
        return 0
    if n == 1:
        return 1 if ratio > 0.0 else 0
    if ratio <= 0.0:
        return 0
    if ratio >= 1.0:
        return n
    idx = int(round(n * ratio))
    return max(1, min(n - 1, idx))


def split_and_save_annotations(
    entries, train_path, test_path, train_ratio=0.97, *, seed=None
):
    """Splits annotations into train and test sets and saves them atomically."""
    rng = random.Random(seed) if seed is not None else random
    shuffled = list(entries)
    rng.shuffle(shuffled)
    split_index = _safe_split_index(len(shuffled), train_ratio)
    train_entries, test_entries = shuffled[:split_index], shuffled[split_index:]
    _write_jsonl_atomic(train_path, train_entries)
    _write_jsonl_atomic(test_path, test_entries)


def stratified_split_and_save_annotations(
    entries, train_path, test_path, train_ratio=0.97, *, seed=None
):
    """Splits annotations into stratified train and test sets by behavior atomically."""
    rng = random.Random(seed) if seed is not None else random
    behavior_groups = defaultdict(list)
    for entry in entries:
        behavior = entry["response"]
        behavior_groups[behavior].append(entry)

    train_entries, test_entries = [], []
    for _behavior, group_entries in sorted(behavior_groups.items()):
        bucket = list(group_entries)
        rng.shuffle(bucket)
        split_index = _safe_split_index(len(bucket), train_ratio)
        train_entries.extend(bucket[:split_index])
        test_entries.extend(bucket[split_index:])

    _write_jsonl_atomic(train_path, train_entries)
    _write_jsonl_atomic(test_path, test_entries)


def stratified_interleaved_split_and_save_annotations(
    entries, train_path, test_path, train_ratio=0.97, *, seed=None
):
    """Splits annotations into stratified, interleaved train and test sets atomically."""
    rng = random.Random(seed) if seed is not None else random
    behavior_groups = defaultdict(list)
    for entry in entries:
        behavior = entry["response"]
        behavior_groups[behavior].append(entry)

    train_entries, test_entries = [], []
    for _behavior, group_entries in sorted(behavior_groups.items()):
        bucket = list(group_entries)
        rng.shuffle(bucket)
        split_index = _safe_split_index(len(bucket), train_ratio)
        train_entries.append(bucket[:split_index])
        test_entries.append(bucket[split_index:])

    interleaved_train = [
        entry
        for entry in itertools.chain.from_iterable(
            itertools.zip_longest(*train_entries)
        )
        if entry is not None
    ]
    interleaved_test = [
        entry
        for entry in itertools.chain.from_iterable(itertools.zip_longest(*test_entries))
        if entry is not None
    ]

    _write_jsonl_atomic(train_path, interleaved_train)
    _write_jsonl_atomic(test_path, interleaved_test)


def process_dataset(
    base_folder: str | Path = BASE_FOLDER,
    output_video_folder: str | Path = OUTPUT_VIDEO_FOLDER,
    train_jsonl_path: str | Path = TRAIN_JSONL_PATH,
    test_jsonl_path: str | Path = TEST_JSONL_PATH,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    *,
    gap_duration: float = 5.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Process a folder of behavior videos/CSVs into group-safe train/test JSONL splits."""
    root = Path(base_folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Base behavior video folder not found: {root}")

    entries_by_source: Dict[str, List[Dict[str, Any]]] = {}
    for subdir in sorted(os.listdir(root)):
        subdir_path = root / subdir
        if not subdir_path.is_dir():
            continue
        for file_name in sorted(os.listdir(subdir_path)):
            if not file_name.lower().endswith(".csv"):
                continue
            csv_path = subdir_path / file_name
            matched_video: Optional[Path] = None
            for ext in _SUPPORTED_VIDEO_EXTS:
                cand = csv_path.with_suffix(ext)
                if cand.is_file():
                    matched_video = cand
                    break
            if matched_video is None:
                continue
            prefix = f"{subdir}_{matched_video.stem}"
            entries = process_video_file(
                str(csv_path),
                str(matched_video),
                gap_duration=gap_duration,
                output_folder=output_video_folder,
                video_name_prefix=prefix,
            )
            if entries:
                entries_by_source[str(matched_video.resolve())] = entries

    if len(entries_by_source) >= 2:
        from collections import Counter

        from annolid.services.dataset_split import assign_groups_to_splits

        group_sizes = {src: len(items) for src, items in entries_by_source.items()}
        group_labels = {
            src: Counter(str(item["response"]) for item in items)
            for src, items in entries_by_source.items()
        }
        val_r = max(0.0, min(0.99, 1.0 - float(train_ratio)))
        assignment = assign_groups_to_splits(
            group_sizes,
            group_label_counts=group_labels,
            val_ratio=val_r,
            test_ratio=0.0,
            seed=int(seed),
        )
        train_entries: List[Dict[str, Any]] = []
        test_entries: List[Dict[str, Any]] = []
        for src, items in entries_by_source.items():
            if assignment.get(src) == "val":
                test_entries.extend(items)
            else:
                train_entries.extend(items)
        _write_jsonl_atomic(train_jsonl_path, train_entries)
        _write_jsonl_atomic(test_jsonl_path, test_entries)
    else:
        all_entries = [item for items in entries_by_source.values() for item in items]
        stratified_interleaved_split_and_save_annotations(
            all_entries,
            train_jsonl_path,
            test_jsonl_path,
            train_ratio,
            seed=seed,
        )
        train_entries = []
        test_entries = []
        if Path(train_jsonl_path).is_file():
            train_entries = [
                json.loads(ln)
                for ln in Path(train_jsonl_path)
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
        if Path(test_jsonl_path).is_file():
            test_entries = [
                json.loads(ln)
                for ln in Path(test_jsonl_path).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

    logger.info(
        "Conversion complete. Saved %d train and %d test entries.",
        len(train_entries),
        len(test_entries),
    )
    return train_entries, test_entries
