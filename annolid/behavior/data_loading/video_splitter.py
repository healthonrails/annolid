import os
import random
import csv
import json
import itertools
from collections import defaultdict
from pathlib import Path

from annolid.datasets._utils import sanitize_filename_component
from annolid.utils.atomic_io import atomic_write_text

# Constants for file paths and split ratio
BASE_FOLDER = "behavior_videos"
OUTPUT_VIDEO_FOLDER = "behavior_video_clips"
TRAIN_JSONL_PATH = "train_video_annotations.jsonl"
TEST_JSONL_PATH = "test_video_annotations.jsonl"
TRAIN_SPLIT_RATIO = 0.97


def _open_video_file_clip(video_file_path: str):
    try:
        from moviepy import VideoFileClip
    except ImportError:
        from moviepy.editor import VideoFileClip
    return VideoFileClip(video_file_path)


def extract_video_segment(video_file_path, start_time, end_time, output_path):
    """Extracts a video segment from a file between start and end times."""
    from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ffmpeg_extract_subclip(
        video_file_path, start_time, end_time, targetname=output_path
    )


def create_annotation_entry(
    behavior, video_segment_path, prompt="<video> What is the behavior in the video?"
):
    """Creates a JSONL entry for a video segment."""
    return {"query": prompt, "response": behavior, "videos": [video_segment_path]}


def parse_behavior_events(csv_path):
    """Parses start and stop events from a behavior CSV file."""
    start_events, stop_events = [], []
    with open(csv_path, "r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            time = float(row["Recording time"])
            behavior = row["Behavior"]
            event = row["Event"]
            if event == "state start":
                start_events.append({"time": time, "behavior": behavior})
            elif event == "state stop":
                stop_events.append({"time": time, "behavior": behavior})
    return start_events, stop_events


def find_gaps(start_events, stop_events, video_duration, gap_duration):
    """Finds gaps between behavior events to sample as 'Others'."""
    remaining_stops = sorted(list(stop_events), key=lambda s: float(s["time"]))
    ordered_starts = sorted(list(start_events), key=lambda s: float(s["time"]))
    intervals: list[tuple[float, float]] = []
    for start_event in ordered_starts:
        start_time = float(start_event["time"])
        matching_stop = next(
            (
                s
                for s in remaining_stops
                if s["behavior"] == start_event["behavior"]
                and float(s["time"]) > start_time
            ),
            None,
        )
        if matching_stop is not None:
            end_time = float(matching_stop["time"])
            remaining_stops.remove(matching_stop)
            intervals.append(
                (max(0.0, start_time), min(float(video_duration), end_time))
            )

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
        if s_t - last_end_time >= gap_duration:
            gaps.append((last_end_time, s_t))
        last_end_time = max(last_end_time, e_t)

    if float(video_duration) - last_end_time >= gap_duration:
        gaps.append((last_end_time, float(video_duration)))

    return gaps


def sample_segments_from_gaps(
    gaps, video_file_path, video_name, gap_duration, behavior_label="Others"
):
    """Samples segments from the gaps and returns annotation entries for 'Others' behavior."""
    if float(gap_duration) <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    safe_video = sanitize_filename_component(video_name, fallback="video")
    entries = []
    for start, end in gaps:
        num_segments = int((end - start) // gap_duration)
        for i in range(num_segments):
            segment_start = start + i * gap_duration
            segment_end = segment_start + gap_duration
            segment_path = os.path.join(
                OUTPUT_VIDEO_FOLDER,
                f"{safe_video}_other_{segment_start}-{segment_end}.mp4",
            )
            extract_video_segment(
                video_file_path, segment_start, segment_end, segment_path
            )
            entries.append(create_annotation_entry(behavior_label, segment_path))
    return entries


def sample_limited_segments_from_gaps(
    gaps, video_file_path, video_name, gap_duration, max_count, behavior_label="Others"
):
    """Samples segments from the gaps with a limit on the number of segments for 'Others' behavior."""
    if float(gap_duration) <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    if int(max_count) <= 0:
        return []
    safe_video = sanitize_filename_component(video_name, fallback="video")
    entries = []
    for start, end in gaps:
        num_segments = int((end - start) // gap_duration)
        for i in range(min(num_segments, max_count - len(entries))):
            segment_start = start + i * gap_duration
            segment_end = segment_start + gap_duration
            segment_path = os.path.join(
                OUTPUT_VIDEO_FOLDER,
                f"{safe_video}_other_{segment_start}-{segment_end}.mp4",
            )
            extract_video_segment(
                video_file_path, segment_start, segment_end, segment_path
            )
            entries.append(create_annotation_entry(behavior_label, segment_path))
            if len(entries) >= max_count:  # Stop if we reach the max limit
                break
        if len(entries) >= max_count:
            break
    return entries


def process_video_file(csv_path, video_file_path, gap_duration=5):
    """Processes a video file by extracting labeled and limited 'Others' segments."""
    if float(gap_duration) <= 0.0:
        raise ValueError(f"gap_duration must be positive, got {gap_duration!r}")
    start_events, stop_events = parse_behavior_events(csv_path)
    ordered_starts = sorted(start_events, key=lambda s: float(s["time"]))
    remaining_stops = sorted(stop_events, key=lambda s: float(s["time"]))

    video_name = sanitize_filename_component(
        os.path.splitext(os.path.basename(video_file_path))[0],
        fallback="video",
    )

    # Extract labeled segments and count occurrences of each behavior
    labeled_entries = []
    behavior_counts = defaultdict(int)
    for start_event in ordered_starts:
        start_time = start_event["time"]
        behavior = start_event["behavior"]
        matching_stop = next(
            (
                stop
                for stop in remaining_stops
                if stop["behavior"] == behavior and stop["time"] > start_time
            ),
            None,
        )

        if matching_stop:
            end_time = matching_stop["time"]
            remaining_stops.remove(matching_stop)
            safe_behavior = sanitize_filename_component(behavior, fallback="behavior")
            segment_path = os.path.join(
                OUTPUT_VIDEO_FOLDER,
                f"{video_name}_{safe_behavior}_{start_time}-{end_time}.mp4",
            )
            extract_video_segment(video_file_path, start_time, end_time, segment_path)
            labeled_entries.append(create_annotation_entry(behavior, segment_path))
            behavior_counts[behavior] += 1

    # Determine max count among labeled behaviors
    max_behavior_count = max(behavior_counts.values(), default=0)

    # Extract "Others" segments, limited by max_behavior_count
    with _open_video_file_clip(video_file_path) as video:
        video_duration = video.duration
    gaps = find_gaps(start_events, list(stop_events), video_duration, gap_duration)
    other_entries = sample_limited_segments_from_gaps(
        gaps, video_file_path, video_name, gap_duration, max_behavior_count
    )

    return labeled_entries + other_entries


def _write_jsonl_atomic(path: str, records: list[dict]) -> None:
    payload = (
        "\n".join(json.dumps(entry) for entry in records) + "\n" if records else ""
    )
    atomic_write_text(Path(path), payload, encoding="utf-8")


def _safe_split_index(n: int, train_ratio: float) -> int:
    if n <= 0:
        return 0
    if n == 1:
        return 1 if float(train_ratio) > 0.0 else 0
    idx = int(round(n * float(train_ratio)))
    if float(train_ratio) <= 0.0:
        return 0
    if float(train_ratio) >= 1.0:
        return n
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


def process_dataset():
    """Processes the entire dataset and creates stratified interleaved train/test JSONL files."""
    all_entries = []
    for subdir in sorted(os.listdir(BASE_FOLDER)):
        subdir_path = os.path.join(BASE_FOLDER, subdir)
        if os.path.isdir(subdir_path):
            for file in sorted(os.listdir(subdir_path)):
                if file.lower().endswith(".csv"):
                    csv_path = os.path.join(subdir_path, file)
                    video_file_path = str(Path(csv_path).with_suffix(".mpg"))
                    if os.path.exists(video_file_path):
                        entries = process_video_file(csv_path, video_file_path)
                        all_entries.extend(entries)

    # Use the interleaved function to split and save annotations
    stratified_interleaved_split_and_save_annotations(
        all_entries, TRAIN_JSONL_PATH, TEST_JSONL_PATH, TRAIN_SPLIT_RATIO
    )
    print(
        "Conversion complete. Stratified interleaved training and testing datasets created."
    )
