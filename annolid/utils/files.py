"""File, tracking-CSV, dataset merge, and compatibility utility facade."""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import platform as platform
import shutil
import subprocess as subprocess
from pathlib import Path

from annolid.utils.atomic_io import atomic_write_dataframe_csv, atomic_write_json
from annolid.utils.file_downloads import (
    DEFAULT_DOWNLOAD_MAX_BYTES as DEFAULT_DOWNLOAD_MAX_BYTES,
    clone_git_repository as clone_git_repository,
    create_gif as create_gif,
    create_video_from_images as create_video_from_images,
    download_file as download_file,
    open_or_start_file as open_or_start_file,
)
from annolid.utils.frame_files import (
    construct_filename as construct_filename,
    count_json_files as count_json_files,
    count_recent_json_files as count_recent_json_files,
    find_manual_labeled_json_files as find_manual_labeled_json_files,
    find_manual_seed_json_files as find_manual_seed_json_files,
    find_most_recent_file as find_most_recent_file,
    get_frame_number_from_json as get_frame_number_from_json,
    get_future_frame_from_mask as get_future_frame_from_mask,
    has_frame_annotation as has_frame_annotation,
    has_manual_labeled_frame as has_manual_labeled_frame,
    is_duplicate as is_duplicate,
    remove_custom_duplicates as remove_custom_duplicates,
    should_start_predictions_from_frame0 as should_start_predictions_from_frame0,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_DOWNLOAD_MAX_BYTES",
    "clone_git_repository",
    "construct_filename",
    "count_json_files",
    "count_recent_json_files",
    "create_cluster_folders",
    "create_gif",
    "create_tracking_csv_file",
    "create_video_from_images",
    "download_file",
    "find_manual_labeled_json_files",
    "find_manual_seed_json_files",
    "find_most_recent_file",
    "get_frame_number_from_json",
    "get_freezing_results",
    "get_future_frame_from_mask",
    "has_frame_annotation",
    "has_manual_labeled_frame",
    "is_duplicate",
    "main",
    "merge_annotation_folders",
    "open_or_start_file",
    "remove_custom_duplicates",
    "should_start_predictions_from_frame0",
]


def create_tracking_csv_file(
    frame_numbers,
    instance_names,
    cx_values,
    cy_values,
    motion_indices,
    output_file,
    video_path,
    fps=30,
):
    """
    Create or update a tracking CSV file with fuzzy duplicate removal.

    This function reads an existing CSV file (if it exists), appends new data,
    and then removes duplicates. Two rows are considered duplicates if:
      - They have the same frame_number and instance_name.
      - Their cx and cy values differ by no more than 3 units.
      - Their motion_index values differ by less than 0.1.

    After duplicate removal, timestamps are generated based on the frame_number
    and the specified frames per second (fps).

    Args:
      frame_numbers (list): List of frame numbers.
      instance_names (list): List of instance names.
      cx_values (list): List of cx values.
      cy_values (list): List of cy values.
      motion_indices (list): List of motion indices.
      output_file (str): Output CSV file name.
      fps (int): Frames per second for generating timestamps.
    """
    import math
    import pandas as pd
    from annolid.postprocessing.video_timestamp_annotator import annotate_csv

    fps_val = float(fps)
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError(f"fps must be a positive finite number, got {fps}")

    # Try to load the existing CSV file; if it doesn't exist, start with an empty DataFrame.
    try:
        existing_data = pd.read_csv(output_file)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        existing_data = pd.DataFrame()

    # Create a DataFrame for the new data.
    new_data = {
        "frame_number": frame_numbers,
        "instance_name": instance_names,
        "cx": cx_values,
        "cy": cy_values,
        "motion_index": motion_indices,
    }
    new_df = pd.DataFrame(new_data)
    if not new_df.empty:
        new_df["frame_number"] = pd.to_numeric(new_df["frame_number"], errors="coerce")
        new_df = new_df.dropna(subset=["frame_number"]).copy()
        new_df["frame_number"] = new_df["frame_number"].astype("int64")
        new_df["instance_name"] = new_df["instance_name"].astype(str)

    # --- Core Logic for Keeping New Rows on Exact Match ---
    if existing_data.empty or not {"frame_number", "instance_name"}.issubset(
        existing_data.columns
    ):
        # If existing_data is empty or lacks key columns, use the new data directly.
        combined_df = new_df.copy()
    else:
        existing_data = existing_data.copy()
        existing_data["frame_number"] = pd.to_numeric(
            existing_data["frame_number"], errors="coerce"
        )
        existing_data = existing_data.dropna(subset=["frame_number"]).copy()
        existing_data["frame_number"] = existing_data["frame_number"].astype("int64")
        existing_data["instance_name"] = existing_data["instance_name"].astype(str)

        # Deduplicate keys before merging so duplicate (frame_number, instance_name)
        # rows never expand the boolean mask and crash indexing.
        common_keys = pd.merge(
            existing_data[["frame_number", "instance_name"]].drop_duplicates(),
            new_df[["frame_number", "instance_name"]].drop_duplicates(),
            on=["frame_number", "instance_name"],
            how="inner",
        ).drop_duplicates()

        # 2. Filter out the old rows that are superseded by new rows
        merged_keys = existing_data[["frame_number", "instance_name"]].merge(
            common_keys.assign(is_common=True),
            on=["frame_number", "instance_name"],
            how="left",
        )
        is_in_common = merged_keys["is_common"].notna().to_numpy(dtype=bool)

        existing_data_filtered = existing_data.loc[~is_in_common]

        # 3. Concatenate the filtered existing data with all new data
        combined_df = pd.concat([existing_data_filtered, new_df], ignore_index=True)
    # --- End of Core Logic for Keeping New Rows on Exact Match ---

    # Drop derived timestamp columns from previous runs before duplicate checks.
    for ts_col in ("timestamps", "real_timestamp_sec"):
        if ts_col in combined_df.columns:
            combined_df = combined_df.drop(columns=[ts_col])

    if combined_df.empty:
        cleaned_df = combined_df.copy()
        cleaned_df["timestamps"] = pd.Series(dtype="object")
    else:
        # Group the data by 'frame_number' and 'instance_name' as these must match exactly.
        cleaned_groups = [
            remove_custom_duplicates(group, tol_coord=3, tol_motion=0.1)
            for _, group in combined_df.groupby(
                ["frame_number", "instance_name"], sort=True
            )
        ]
        cleaned_df = (
            pd.concat(cleaned_groups, ignore_index=True)
            if cleaned_groups
            else combined_df.iloc[0:0].copy()
        )

        # Generate timestamps based on frame_number and fps.
        timestamps_seconds = pd.to_datetime(
            cleaned_df["frame_number"] / fps_val, unit="s"
        )
        cleaned_df["timestamps"] = timestamps_seconds.dt.time

    # Write the cleaned DataFrame atomically back to the CSV file without the index.
    atomic_write_dataframe_csv(output_file, cleaned_df, index=False)
    if video_path is not None and str(video_path).strip():
        annotate_csv(Path(output_file), Path(video_path))


def merge_annotation_folders(
    anno_dir="/data/project_folder/",
    img_pattern="*/*/*.png",
    dest_dir="/data/my_dataset",
):
    """
    merge labeled png and json files in different folders for videos

    """
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    imgs = glob.glob(os.path.join(str(anno_dir), img_pattern))

    for img in imgs:
        img_path = Path(img)
        label_json = img_path.with_suffix(".json")
        # skip json files predicted by models
        if not label_json.exists():
            continue
        dest_img = img_path.name.replace(" ", "_")
        dest_json = Path(dest_img).with_suffix(".json").name
        shutil.copy2(img_path, dest_path / dest_img)
        dest_json_path = dest_path / dest_json
        if dest_img != img_path.name:
            try:
                payload = json.loads(label_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                shutil.copy2(label_json, dest_json_path)
            else:
                if isinstance(payload, dict):
                    payload["imagePath"] = dest_img
                    atomic_write_json(dest_json_path, payload, indent=2)
                else:
                    shutil.copy2(label_json, dest_json_path)
        else:
            shutil.copy2(label_json, dest_json_path)


def get_freezing_results(results_dir, video_name):
    """Check and filter all output result files from freezing analyzer.

    Args:
        results_dir (str): path to the result folder
        video_name (str): video name without ext

    Returns:
        list: sorted list of matching results files
    """
    if not results_dir or not os.path.isdir(results_dir) or not video_name:
        return []
    stem = Path(str(video_name)).stem
    suffixes = ("_results.mp4", "_tracked.mp4", "_motion.csv", "_nix.csv")
    filtered_results = []
    for rf in sorted(os.listdir(results_dir)):
        if rf.startswith(f"{stem}_") and rf.endswith(suffixes):
            filtered_results.append(rf)
    return filtered_results


def create_cluster_folders(cluster_labels, dest_dir="/data/video_embeddings"):
    """Create a subfolder for each cluster.

    Args:
        cluster_labels (list): unique cluster labels
        dest_dir (str, optional): root dir for clusters. Defaults to '/data/video_embeddings'.
    """
    os.makedirs(dest_dir, exist_ok=True)
    for label in cluster_labels:
        label_folder = os.path.join(dest_dir, f"cluster_{label}")
        os.makedirs(label_folder, exist_ok=True)


def main():
    """Parse command-line arguments and call create_gifs or videos."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--img_folder",
        default=None,
        type=str,
        help="Path to folder containing the images.",
    )
    parser.add_argument(
        "--video_name", default=None, type=str, help="Name of the output video file."
    )
    parser.add_argument("--gif_name", default=None, type=str)
    parser.add_argument("--suffix", default="png", type=str)
    parser.add_argument("--show_height", default=270, type=int)
    parser.add_argument("--show_width", default=480, type=int)
    parser.add_argument("--show_fps", default=20, type=int)
    parser.add_argument("--start_frame", default=0, type=int)
    parser.add_argument("--end_frame", default=-1, type=int)

    args = parser.parse_args()

    if args.video_name:
        create_video_from_images(
            args.img_folder,
            args.video_name,
            args.suffix,
            args.show_height,
            args.show_width,
            args.show_fps,
        )

    if args.gif_name:
        create_gif(
            args.img_folder,
            args.gif_name,
            args.suffix,
            args.show_height,
            args.show_width,
            args.show_fps,
            args.start_frame,
            args.end_frame,
        )


if __name__ == "__main__":
    main()
