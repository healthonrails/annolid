from __future__ import annotations

import bisect
import itertools
import json
import logging
import math
import os
from pathlib import Path
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from annolid.datasets._utils import sanitize_filename_component
from annolid.domain.datasets import Config, FilePaths, ProcessingConfig
from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "AnnotationEntry",
    "BehaviorEvent",
    "Config",
    "FilePaths",
    "ProcessingConfig",
    "create_annotation_entry",
    "extract_video_segment",
    "find_gaps",
    "parse_behavior_events",
    "process_dataset",
    "process_video_file",
    "register_hydra_config",
    "sample_limited_segments_from_gaps",
    "sample_segments_from_gaps",
    "stratified_interleaved_split_and_save_annotations",
]

_CLIP_TIMESTAMP_SUFFIX_RE = re.compile(r"_\d+(?:\.\d+)?-\d+(?:\.\d+)?$")
_VIDEO_EXTENSIONS: Tuple[str, ...] = (
    ".mpg",
    ".mpeg",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
)


def register_hydra_config() -> None:
    """Register :class:`Config` in Hydra's ConfigStore on demand."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(name="config", node=Config)


# --- Data Models ---


@dataclass
class BehaviorEvent:
    time: float
    behavior: str
    event: str


@dataclass
class AnnotationEntry:
    query: str
    response: str
    videos: List[str]
    source_video: Optional[str] = None


# --- Utility Functions ---


def extract_video_segment(
    video_file_path: str, start_time: float, end_time: float, output_path: str
) -> None:
    """Extracts a video segment from a file between start and end times."""
    try:
        from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip
    except ImportError as exc:
        raise ImportError(
            "extract_video_segment requires optional dependency 'moviepy'."
        ) from exc

    try:
        ffmpeg_extract_subclip(
            video_file_path, start_time, end_time, targetname=output_path
        )
    except Exception as e:
        logger.error(
            "Error extracting segment from %s (%s-%s): %s",
            video_file_path,
            start_time,
            end_time,
            e,
        )
        raise


def create_annotation_entry(
    behavior: str,
    video_segment_path: str,
    prompt: str = "<video> What is the behavior in the video?",
    *,
    source_video: Optional[str] = None,
) -> AnnotationEntry:
    """Creates an AnnotationEntry object for a video segment."""
    return AnnotationEntry(
        query=prompt,
        response=behavior,
        videos=[video_segment_path],
        source_video=source_video,
    )


def _open_video_file_clip(video_file_path: str):
    try:
        from moviepy import VideoFileClip
    except ImportError:
        try:
            from moviepy.editor import VideoFileClip
        except ImportError as exc:
            raise ImportError(
                "process_video_file requires optional dependency 'moviepy'."
            ) from exc
    return VideoFileClip(video_file_path)


# --- Data Parsing ---


def parse_behavior_events(csv_path: str) -> pd.DataFrame:
    """Parses behavior events from a CSV file using pandas."""
    import pandas as pd

    try:
        df = pd.read_csv(csv_path)
        if not all(
            col in df.columns for col in ["Recording time", "Behavior", "Event"]
        ):
            raise ValueError(f"CSV file {csv_path} is missing required columns.")
        return df
    except FileNotFoundError:
        logger.error("CSV file not found: %s", csv_path)
        raise
    except ValueError as e:
        logger.error("Error parsing CSV file %s: %s", csv_path, e)
        raise


# --- Gap Finding ---


def _build_stop_times_by_behavior(df: pd.DataFrame) -> Dict[Any, List[float]]:
    """Group and sort ``state stop`` timestamps by behavior for O(log N) lookups."""
    stops_by_behavior: Dict[Any, List[float]] = defaultdict(list)
    stop_df = df[df["Event"] == "state stop"]
    for behavior, rec_time in zip(stop_df["Behavior"], stop_df["Recording time"]):
        try:
            stops_by_behavior[behavior].append(float(rec_time))
        except (TypeError, ValueError):
            continue
    for times in stops_by_behavior.values():
        times.sort()
    return stops_by_behavior


def _find_earliest_stop(
    stops_by_behavior: Dict[Any, List[float]], behavior: Any, start_time: float
) -> Optional[float]:
    """Return the earliest stop timestamp strictly greater than ``start_time``."""
    stop_times = stops_by_behavior.get(behavior)
    if not stop_times:
        return None
    idx = bisect.bisect_right(stop_times, start_time)
    if idx < len(stop_times):
        return stop_times[idx]
    return None


def find_gaps(
    df: pd.DataFrame, video_duration: float, gap_duration: float
) -> List[Tuple[float, float]]:
    """Finds gaps between behavior events to sample as 'Others'."""
    if gap_duration <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    gaps: List[Tuple[float, float]] = []
    last_end_time = 0.0

    stops_by_behavior = _build_stop_times_by_behavior(df)
    start_df = df[df["Event"] == "state start"].copy()
    start_times = []
    for rec_time, behavior in zip(start_df["Recording time"], start_df["Behavior"]):
        try:
            t_val = float(rec_time)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t_val):
            start_times.append((t_val, behavior))
    start_times.sort(key=lambda item: item[0])

    for start_time, behavior in start_times:
        if start_time - last_end_time >= gap_duration:
            gaps.append((last_end_time, start_time))

        stop_time = _find_earliest_stop(stops_by_behavior, behavior, start_time)
        if stop_time is not None:
            last_end_time = max(last_end_time, stop_time)
        else:
            last_end_time = max(last_end_time, start_time)

    # Check for a gap after the last behavior
    if video_duration - last_end_time >= gap_duration:
        gaps.append((last_end_time, video_duration))

    return gaps


# --- Segment Sampling ---


def sample_segments_from_gaps(
    gaps: List[Tuple[float, float]],
    video_file_path: str,
    video_name: str,
    gap_duration: float,
    behavior_label: str = "Others",
    *,
    config: Optional[Config] = None,
) -> List[AnnotationEntry]:
    """Samples segments from the gaps and returns annotation entries for 'Others' behavior."""
    if gap_duration <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    cfg = config or Config()
    safe_video = sanitize_filename_component(video_name, fallback="video")
    entries: List[AnnotationEntry] = []
    for start, end in gaps:
        num_segments = int((end - start) // gap_duration)
        for i in range(num_segments):
            segment_start = start + i * gap_duration
            segment_end = segment_start + gap_duration
            segment_path = os.path.join(
                cfg.file_paths.output_video_folder,
                f"{safe_video}_other_{segment_start:.2f}-{segment_end:.2f}.mp4",
            )
            extract_video_segment(
                video_file_path, segment_start, segment_end, segment_path
            )
            entries.append(
                create_annotation_entry(
                    behavior_label,
                    segment_path,
                    source_video=video_name,
                )
            )
    return entries


def sample_limited_segments_from_gaps(
    gaps: List[Tuple[float, float]],
    video_file_path: str,
    video_name: str,
    gap_duration: float,
    max_count: int,
    behavior_label: str = "Others",
    *,
    config: Optional[Config] = None,
    seed: Optional[int] = None,
) -> List[AnnotationEntry]:
    """Samples up to *max_count* segments uniformly across all candidate gaps."""
    if gap_duration <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    if max_count <= 0:
        return []
    cfg = config or Config()
    safe_video = sanitize_filename_component(video_name, fallback="video")
    rng = random.Random(seed) if seed is not None else random

    all_candidate_starts: List[float] = []
    for start, end in gaps:
        num_possible = int((end - start) // gap_duration)
        for i in range(num_possible):
            all_candidate_starts.append(start + i * gap_duration)
    if not all_candidate_starts:
        return []

    sample_n = min(len(all_candidate_starts), int(max_count))
    sampled_starts = sorted(rng.sample(all_candidate_starts, sample_n))
    entries: List[AnnotationEntry] = []
    for segment_start in sampled_starts:
        segment_end = segment_start + gap_duration
        segment_path = os.path.join(
            cfg.file_paths.output_video_folder,
            f"{safe_video}_other_{segment_start:.2f}-{segment_end:.2f}.mp4",
        )
        extract_video_segment(video_file_path, segment_start, segment_end, segment_path)
        entries.append(
            create_annotation_entry(
                behavior_label,
                segment_path,
                source_video=video_name,
            )
        )
    return entries


# --- Video Processing ---


def process_video_file(
    csv_path: str,
    video_file_path: str,
    *,
    config: Optional[Config] = None,
) -> List[AnnotationEntry]:
    """Processes a single video file, extracting behavior segments and 'Others'."""
    cfg = config or Config()
    try:
        df_events = parse_behavior_events(csv_path)
        video_name = sanitize_filename_component(
            os.path.splitext(os.path.basename(video_file_path))[0],
            fallback="video",
        )
        output_video_folder = cfg.file_paths.output_video_folder
        os.makedirs(output_video_folder, exist_ok=True)

        with _open_video_file_clip(video_file_path) as video:
            video_duration = video.duration

        labeled_entries: List[AnnotationEntry] = []
        behavior_counts: Dict[str, int] = defaultdict(int)

        stops_by_behavior = _build_stop_times_by_behavior(df_events)
        start_df = df_events[df_events["Event"] == "state start"]

        for rec_time, behavior in zip(start_df["Recording time"], start_df["Behavior"]):
            try:
                start_time = float(rec_time)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(start_time) or start_time < 0.0:
                continue
            if behavior not in stops_by_behavior:
                logger.warning(
                    "No stop events found for behavior '%s' in %s",
                    behavior,
                    csv_path,
                )
                continue
            end_time = _find_earliest_stop(stops_by_behavior, behavior, start_time)
            if end_time is not None and end_time > start_time:
                safe_behavior = sanitize_filename_component(
                    behavior, fallback="behavior"
                )
                segment_path = os.path.join(
                    output_video_folder,
                    f"{video_name}_{safe_behavior}_{start_time:.2f}-{end_time:.2f}.mp4",
                )
                extract_video_segment(
                    video_file_path, start_time, end_time, segment_path
                )
                labeled_entries.append(
                    create_annotation_entry(
                        behavior,
                        segment_path,
                        source_video=video_name,
                    )
                )
                behavior_counts[behavior] += 1
            else:
                logger.warning(
                    "No matching stop event found for behavior '%s' at %s in %s",
                    behavior,
                    start_time,
                    csv_path,
                )

        max_behavior_count = max(behavior_counts.values(), default=0)
        gaps = find_gaps(df_events, video_duration, cfg.processing.gap_duration)
        other_entries = sample_limited_segments_from_gaps(
            gaps,
            video_file_path,
            video_name,
            cfg.processing.gap_duration,
            max_behavior_count,
            config=cfg,
        )
        return labeled_entries + other_entries

    except FileNotFoundError:
        logger.error(
            "Video or CSV file not found for %s or %s", video_file_path, csv_path
        )
        return []
    except Exception as e:
        logger.error("Error processing %s: %s", video_file_path, e)
        return []


# --- Data Splitting ---


def _infer_source_video_group(entry: AnnotationEntry) -> str:
    if entry.source_video:
        return str(entry.source_video)
    if not entry.videos:
        return ""
    stem = Path(entry.videos[0]).stem
    prefix = _CLIP_TIMESTAMP_SUFFIX_RE.sub("", stem)
    behavior_suffix = f"_{entry.response.replace(' ', '_')}"
    if behavior_suffix != "_" and prefix.endswith(behavior_suffix):
        prefix = prefix[: -len(behavior_suffix)]
    elif prefix.lower().endswith("_other"):
        prefix = prefix[:-6]
    return prefix or stem


def _interleave_by_behavior(
    entries: List[AnnotationEntry], rng: random.Random
) -> List[AnnotationEntry]:
    behavior_groups: Dict[str, List[AnnotationEntry]] = defaultdict(list)
    for entry in entries:
        behavior_groups[entry.response].append(entry)

    grouped_lists: List[List[AnnotationEntry]] = []
    for key in sorted(behavior_groups):
        group = list(behavior_groups[key])
        rng.shuffle(group)
        grouped_lists.append(group)

    interleaved = list(
        itertools.chain.from_iterable(itertools.zip_longest(*grouped_lists))
    )
    return [entry for entry in interleaved if entry is not None]


def stratified_interleaved_split_and_save_annotations(
    entries: List[AnnotationEntry],
    train_path: str,
    test_path: str,
    train_ratio: float,
    *,
    seed: Optional[int] = None,
) -> None:
    """Splits annotations by source video group into interleaved train and test sets."""
    rng = random.Random(seed) if seed is not None else random
    video_groups: Dict[str, List[AnnotationEntry]] = defaultdict(list)
    for entry in entries:
        video_groups[_infer_source_video_group(entry)].append(entry)

    group_keys = list(video_groups.keys())
    rng.shuffle(group_keys)

    if not group_keys:
        train_keys: List[str] = []
        test_keys: List[str] = []
    elif train_ratio <= 0.0:
        train_keys = []
        test_keys = group_keys
    elif train_ratio >= 1.0 or len(group_keys) == 1:
        train_keys = group_keys
        test_keys = []
    else:
        split_index = int(round(len(group_keys) * train_ratio))
        split_index = max(1, min(len(group_keys) - 1, split_index))
        train_keys = group_keys[:split_index]
        test_keys = group_keys[split_index:]

    train_raw = [entry for key in train_keys for entry in video_groups[key]]
    test_raw = [entry for key in test_keys for entry in video_groups[key]]

    train_entries = _interleave_by_behavior(train_raw, rng)
    test_entries = _interleave_by_behavior(test_raw, rng)

    def write_jsonl(records: List[AnnotationEntry], path: str) -> None:
        lines = [
            json.dumps(
                {
                    "query": entry.query,
                    "response": entry.response,
                    "videos": entry.videos,
                }
            )
            for entry in records
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        atomic_write_text(Path(path), payload, encoding="utf-8")

    write_jsonl(train_entries, train_path)
    write_jsonl(test_entries, test_path)


def _find_matching_video_file(csv_path: Path) -> Optional[Path]:
    """Locate a sibling video matching ``csv_path`` across common video extensions."""
    for ext in _VIDEO_EXTENSIONS:
        candidate = csv_path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    stem_lower = csv_path.stem.lower()
    ext_rank = {ext: idx for idx, ext in enumerate(_VIDEO_EXTENSIONS)}
    best: Optional[Tuple[int, Path]] = None
    try:
        for child in sorted(csv_path.parent.iterdir()):
            if not child.is_file():
                continue
            rank = ext_rank.get(child.suffix.lower())
            if rank is not None and child.stem.lower() == stem_lower:
                if best is None or rank < best[0]:
                    best = (rank, child)
    except OSError:
        return None
    return best[1] if best is not None else None


# --- Main Execution ---


def process_dataset(*, config: Optional[Config] = None) -> None:
    """Processes the entire dataset and creates train/test JSONL files."""
    cfg = config or Config()
    all_entries: List[AnnotationEntry] = []
    base_folder = cfg.file_paths.base_folder
    train_split_ratio = cfg.processing.train_split_ratio

    for subdir in sorted(os.listdir(base_folder)):
        subdir_path = os.path.join(base_folder, subdir)
        if os.path.isdir(subdir_path):
            for file in sorted(os.listdir(subdir_path)):
                if file.lower().endswith(".csv"):
                    csv_path = os.path.join(subdir_path, file)
                    video_match = _find_matching_video_file(Path(csv_path))
                    if video_match is not None:
                        entries = process_video_file(
                            csv_path, str(video_match), config=cfg
                        )
                        all_entries.extend(entries)

    stratified_interleaved_split_and_save_annotations(
        all_entries,
        cfg.file_paths.train_jsonl_path,
        cfg.file_paths.test_jsonl_path,
        train_split_ratio,
    )
    logger.info(
        "Conversion complete. Grouped interleaved training and testing datasets created."
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    register_hydra_config()
    from hydra import compose, initialize

    with initialize(version_base=None, config_path="."):
        composed = compose(config_name="config")
        runtime_config = Config(
            file_paths=composed.file_paths,
            processing=composed.processing,
        )
    process_dataset(config=runtime_config)
