"""Frame filename, LabelMe JSON discovery, and manual-seed lookup utilities."""

from __future__ import annotations

import glob
import logging
import os
import os.path as osp
import re
from datetime import datetime, timedelta
from pathlib import Path

from annolid.utils.annotation_store import AnnotationStore

logger = logging.getLogger(__name__)

__all__ = [
    "construct_filename",
    "count_json_files",
    "count_recent_json_files",
    "find_manual_labeled_json_files",
    "find_manual_seed_json_files",
    "find_most_recent_file",
    "get_frame_number_from_json",
    "get_future_frame_from_mask",
    "has_frame_annotation",
    "has_manual_labeled_frame",
    "is_duplicate",
    "remove_custom_duplicates",
    "should_start_predictions_from_frame0",
]


def get_future_frame_from_mask(dir_path, current_frame):
    """
    Look in the provided directory for PNG files following the pattern:
    _<9-digit-frame-number>_mask.png
    Returns the smallest future frame number (greater than current_frame)
    found in these filenames. If none is found, returns None.
    """
    mask_pattern = osp.join(str(dir_path), "*_mask.png")
    mask_files = glob.glob(mask_pattern)
    frames = []
    for file in mask_files:
        basename = osp.basename(file)
        m = re.search(r"(\d{9})_mask\.png$", basename)
        if m:
            try:
                frame_num = int(m.group(1))
                if frame_num > current_frame:
                    frames.append(frame_num)
            except ValueError:
                continue
    if frames:
        return min(frames)
    return None


def construct_filename(results_folder, frame_number, extension="png", padding=9):
    """
    Constructs a filename for saving video frame results.

    Args:
        results_folder (Path or str): The folder where video results are stored.
        frame_number (int): The current frame number.
        extension (str): The file extension for the output file (default is "png").
        padding (int): The number of digits to pad the frame number with (default is 9).

    Returns:
        Path: The constructed filename as a Path object.

    Raises:
        TypeError: If results_folder is not a Path or a valid string.
    """
    if not isinstance(results_folder, Path):
        if isinstance(results_folder, str):
            results_folder = Path(results_folder)
        else:
            raise TypeError(
                "results_folder must be a Path object or a string representing a path."
            )

    return (
        results_folder
        / f"{str(results_folder.name)}_{frame_number:0{padding}}.{extension}"
    )


def count_recent_json_files(folder_path, last_minute=1):
    """
    Count the number of JSON files saved in the last minute within a folder.

    Args:
        folder_path (str): Path to the folder containing JSON files.
        last_minute (int, optional): Number of minutes to consider as "recent". Defaults to 1.

    Returns:
        int: The number of JSON files saved in the last minute.
    """
    # Get the current time
    current_time = datetime.now()
    # Define the threshold for "recent" files based on last_minute
    recent_threshold = current_time - timedelta(minutes=last_minute)

    # Use os.scandir for potentially faster directory iteration
    recent_json_count = 0
    with os.scandir(folder_path) as entries:
        for entry in entries:
            # Check for regular files only (avoid directories and special files)
            if entry.is_file() and entry.name.endswith(".json"):
                # Get file modification time without full path construction
                file_mtime = datetime.fromtimestamp(entry.stat().st_mtime)
                # Check for recent files
                if file_mtime >= recent_threshold:
                    recent_json_count += 1

    return recent_json_count


def find_manual_labeled_json_files(folder_path):
    """
    Find manually labeled JSON files that correspond to PNG
      files in the given folder, falling back to AnnotationStore frames only
      when no discrete manual PNG+JSON sidecar files exist.

    Args:
        folder_path (str): Path to the folder
        containing PNG and JSON files.

    Returns:
        list: List of manually labeled JSON filenames.
    """
    from annolid.datasets.labelme_collection import resolve_image_path

    manually_labeled_files: set[str] = set()

    # Check if the folder exists
    if not os.path.exists(folder_path):
        return []

    folder_path_obj = Path(folder_path)

    # Use robust discovery from labelme_collection
    # We scan for all JSONs, but only keep those that have a valid sidecar image
    for json_file in folder_path_obj.glob("*.json"):
        if resolve_image_path(json_file) is not None:
            manually_labeled_files.add(json_file.name)

    # Only fall back to AnnotationStore when no discrete manual PNG+JSON seed
    # files exist on disk; otherwise auto-tracked store frames would masquerade
    # as manual seeds and break manual-seed codebook anchoring.
    if not manually_labeled_files:
        store = AnnotationStore.for_frame_path(
            folder_path_obj / f"{folder_path_obj.name}_000000000.json"
        )
        if store.store_path.exists():
            for frame in sorted(store.iter_frame_numbers_fast()):
                manually_labeled_files.add(f"{folder_path_obj.name}_{frame:09d}.json")

    return sorted(manually_labeled_files)


def find_manual_seed_json_files(folder_path):
    """
    Find manual seed JSON files that have explicit PNG+JSON sidecar pairs.

    Unlike `find_manual_labeled_json_files`, this helper does not fall back to
    the annotation store. It is intended for seed discovery, where only manual
    polygon/shape pairs should be treated as authoritative inputs.
    """
    from annolid.datasets.labelme_collection import resolve_image_path

    manual_seed_files = []
    if not os.path.exists(folder_path):
        return manual_seed_files

    folder_path_obj = Path(folder_path)
    stem_prefix = f"{folder_path_obj.name}_".lower()

    for png_path in folder_path_obj.glob("*.png"):
        stem = png_path.stem.lower()
        if not stem.startswith(stem_prefix):
            continue
        suffix = stem[len(stem_prefix) :]
        if len(suffix) != 9 or not suffix.isdigit():
            continue
        json_path = png_path.with_suffix(".json")
        if not json_path.exists():
            continue
        if resolve_image_path(json_path) is None:
            continue
        manual_seed_files.append(json_path.name)

    return sorted(manual_seed_files)


def has_manual_labeled_frame(folder_path, frame_number: int) -> bool:
    """Return True if `folder_path` contains a manually labeled frame.

    Manual labels are detected via explicit PNG+JSON pairs. AnnotationStore
    records are prediction outputs and do not count as manual seed frames.
    """
    try:
        target = int(frame_number)
    except Exception:
        return False
    try:
        manual_files = find_manual_seed_json_files(str(folder_path))
    except Exception:
        return False
    for name in manual_files:
        try:
            if int(get_frame_number_from_json(name)) == target:
                return True
        except Exception:
            continue
    return False


def has_frame_annotation(folder_path, frame_number: int) -> bool:
    """Return True if `folder_path` already contains any annotation for a frame.

    Checks both the modern "<folder>_000000123.json" naming convention and the
    legacy "000000123.json" convention, plus `AnnotationStore` records.
    """
    folder = Path(folder_path)
    try:
        idx = int(frame_number)
    except Exception:
        return False

    primary = folder / f"{folder.name}_{idx:09d}.json"
    legacy = folder / f"{idx:09d}.json"
    for path in (primary, legacy):
        try:
            if path.exists() and path.stat().st_size > 0:
                return True
        except Exception:
            continue

    try:
        store = AnnotationStore.for_frame_path(primary)
        if store.store_path.exists() and store.has_frame_fast(idx):
            return True
    except Exception:
        return False
    return False


def should_start_predictions_from_frame0(results_folder) -> bool:
    """Return True when prediction should start at frame 0.

    This is intended for video inference/tracking entry points that normally
    start from the "next" frame after the user's current manual seed. If there
    is no manual seed at frame 0 and there is no existing output annotation for
    frame 0, starting from frame 0 ensures early frames are not skipped.
    """
    return (not has_manual_labeled_frame(results_folder, 0)) and (
        not has_frame_annotation(results_folder, 0)
    )


def get_frame_number_from_json(json_file):
    # Assume json file name pattern as
    # xxxx_000000000.json
    # Split the file name by '_' and '.'
    parts = json_file.split("_")
    # Extract the part between '_' and '.json'
    frame_number_str = parts[-1].split(".")[0]
    # Convert the frame number string to an integer
    frame_number = int(frame_number_str)
    return frame_number


def count_json_files(folder_path):
    """
    Count the number of unique annotation JSON files / AnnotationStore frames in a folder.

    Args:
    - folder_path (str): The path to the folder containing JSON files.

    Returns:
    - int: The number of JSON files and unique store-backed frames found in the folder.
    """
    directory = Path(folder_path)
    json_file_count = 0
    seen_frames: set[int] = set()

    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            json_file_count += 1
            frame_num = AnnotationStore.frame_number_from_path(directory / filename)
            if frame_num is not None:
                seen_frames.add(frame_num)

    store = AnnotationStore.for_frame_path(
        directory / f"{directory.name}_000000000.json"
    )
    if store.store_path.exists():
        for frame in store.iter_frame_numbers_fast():
            if frame not in seen_frames:
                seen_frames.add(frame)
                json_file_count += 1

    return json_file_count


def find_most_recent_file(folder_path, file_ext=".json"):
    # List all files in the folder
    if not os.path.exists(folder_path):
        return
    all_files = os.listdir(folder_path)

    # Filter out directories and get file paths
    file_paths = [
        os.path.join(folder_path, file)
        for file in all_files
        if os.path.isfile(os.path.join(folder_path, file)) and file.endswith(file_ext)
    ]

    if file_paths:
        # Get the most recent file based on modification time
        most_recent_file = max(file_paths, key=os.path.getmtime)
        return most_recent_file

    # Fallback to annotation store if no individual files exist.
    directory = Path(folder_path)
    store = AnnotationStore.for_frame_path(
        directory / f"{directory.name}_000000000{file_ext}"
    )
    if not store.store_path.exists():
        return None
    frames = list(store.iter_frame_numbers_fast())
    if not frames:
        return None
    latest_frame = max(frames)
    return str(directory / f"{directory.name}_{latest_frame:09d}{file_ext}")


def is_duplicate(row, ref_row, tol_coord=3, tol_motion=0.1):
    """
    Return True if `row` is considered a duplicate of `ref_row`
    based on the given tolerances for coordinates and motion_index.
    """
    close_cx = abs(row["cx"] - ref_row["cx"]) <= tol_coord
    close_cy = abs(row["cy"] - ref_row["cy"]) <= tol_coord
    close_motion = abs(row["motion_index"] - ref_row["motion_index"]) < tol_motion
    return close_cx and close_cy and close_motion


def remove_custom_duplicates(group, tol_coord=3, tol_motion=0.1):
    """
    For rows within the same group (i.e. same frame_number and instance_name),
    iterate through the rows and only keep one if they are too similar.
    """
    kept_indices = []
    for idx, row in group.iterrows():
        duplicate_found = False
        for kept_idx in kept_indices:
            ref_row = group.loc[kept_idx]
            if is_duplicate(row, ref_row, tol_coord, tol_motion):
                duplicate_found = True
                break
        if not duplicate_found:
            kept_indices.append(idx)
    return group.loc[kept_indices]
