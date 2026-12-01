import argparse
import glob
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from annolid.utils.logger import logger


def get_videos(videos_dir="/data/videos/", video_file_pattern="*/*.mp4"):
    videos = sorted(glob.glob(os.path.join(videos_dir, video_file_pattern)))
    if not videos:
        raise FileNotFoundError(
            f"No videos matched pattern {video_file_pattern!r} under {videos_dir!r}"
        )
    return videos


def _infer_video_stem_from_csv(csv_path: str | Path) -> str:
    """Derive the matching source video stem from a tracking CSV filename."""
    filename = Path(csv_path).name
    stem = Path(csv_path).stem
    if "dataset_" in filename:
        after_dataset = filename.split("dataset_", 1)[1]
        if "_mask_r" in after_dataset:
            return after_dataset.split("_mask_r", 1)[0]
        stem = Path(after_dataset).stem

    for marker in (
        "_mask_rcnn",
        "_mask_r",
        "_tracking_results",
        "_tracking",
        "_tracked",
    ):
        if marker in stem:
            candidate = stem.split(marker, 1)[0]
            if candidate:
                return candidate
    return stem


def get_tracking_csvs(csv_dir="/data/csvs/", csv_file_pattern="*/*.csv"):
    tracking_res = {}
    csv_files = [
        cs
        for cs in glob.glob(os.path.join(csv_dir, csv_file_pattern))
        if not (
            Path(cs).name.lower().endswith("nix.csv")
            or Path(cs).name.lower().endswith("_motion.csv")
        )
    ]
    if not csv_files:
        raise FileNotFoundError(
            f"No tracking CSVs matched pattern {csv_file_pattern!r} under {csv_dir!r}"
        )
    for cs in sorted(csv_files):
        video_name_no_ext = _infer_video_stem_from_csv(cs)
        tracking_res[video_name_no_ext] = cs

    return tracking_res


def get_segmentor(
    model_path="model_final.path", dataset_dir="/data/coco/dataset", score_threshold=0.1
):
    """Create an instance segmentation model.

    Args:
        model_path (str, optional): file path to the trained model. Defaults to 'model_final.path'.
        dataset_dir (str, optional): folder contains the coco dataset. Defaults to '/data/coco/dataset'.
        score_threshold (float, optional): class threshold. Defaults to 0.1.

    Returns:
        model : Detectron2 model
    """
    from annolid.inference.predict import Segmentor

    segmentor = Segmentor(dataset_dir, model_path, score_threshold)

    return segmentor


def get_freezing_results(results_dir, video_name):
    filtered_results = []
    res_files = os.listdir(results_dir)
    for rf in res_files:
        if video_name in rf:
            if "_results.mp4" in rf:
                filtered_results.append(rf)
            if "_tracked.mp4" in rf:
                filtered_results.append(rf)
            if "_motion.csv" in rf:
                filtered_results.append(rf)
            if "nix.csv" in rf:
                filtered_results.append(rf)
    return filtered_results


def fill_missing_predictions(
    tracking_csv_file, excluded_instances=None, moving_window=5
):
    """Fill missing predictions using nearby observations within ``moving_window``.

    Args:
        tracking_csv_file (str | Path): Tracking result CSV file path.
        excluded_instances (Iterable[str], optional): Instance names to skip.
        moving_window (int): Forward frame window to search for fill rows.
    """
    df = pd.read_csv(tracking_csv_file)
    if (
        df.empty
        or "frame_number" not in df.columns
        or "instance_name" not in df.columns
    ):
        return df

    df = df.sort_values("frame_number").reset_index(drop=True)
    all_instance_names = set(df["instance_name"].dropna().unique())
    excluded = set(excluded_instances or ())
    all_instance_names -= excluded
    if not all_instance_names:
        return df

    logger.info("Fill instances with names in the list: %s", sorted(all_instance_names))
    window = max(0, int(moving_window))
    max_frame_number = df["frame_number"].max()

    # Pre-index per-frame presence and per-instance sorted frame positions
    # so lookup is O(log N) instead of scanning the full DataFrame per cell.
    present_by_frame = {
        frame_num: set(group["instance_name"].dropna().unique())
        for frame_num, group in df.groupby("frame_number", sort=True)
    }
    instance_frames: dict[object, tuple[np.ndarray, np.ndarray]] = {}
    for inst_name in sorted(all_instance_names, key=str):
        inst_slice = df[df["instance_name"] == inst_name]
        if inst_slice.empty:
            continue
        instance_frames[inst_name] = (
            inst_slice["frame_number"].to_numpy(),
            inst_slice.index.to_numpy(),
        )

    missing_predictions = []
    for frame_number, pred_instance in present_by_frame.items():
        missing_instance = all_instance_names - pred_instance
        if not missing_instance:
            continue
        frame_range_end = frame_number + window
        if frame_range_end > max_frame_number:
            win_lo = max_frame_number - window
            win_hi = max_frame_number
        else:
            win_lo = frame_number
            win_hi = frame_range_end

        for instance_name in missing_instance:
            indexed = instance_frames.get(instance_name)
            if indexed is None:
                continue
            frames_arr, row_indices = indexed
            pos = int(np.searchsorted(frames_arr, win_lo, side="left"))
            if pos < len(frames_arr) and frames_arr[pos] <= win_hi:
                fill_value = df.iloc[int(row_indices[pos])].copy()
                fill_value["frame_number"] = frame_number
                missing_predictions.append(fill_value)

    if missing_predictions:
        df = pd.concat([df, pd.DataFrame(missing_predictions)], ignore_index=True)
    return df


def parse_args(args=None):
    if args is None:
        args = sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_folder", help="folder contains all the video files", required=True
    )
    parser.add_argument(
        "--video_pattern",
        help="pattern for matching video files",
        default="*/*.mp4",
    )
    parser.add_argument(
        "--csv_folder", help="folder with tracking csv files", default="/data/"
    )
    parser.add_argument(
        "--csv_pattern", help="pattern for matching tracking csv files", default="*.csv"
    )
    parser.add_argument(
        "--model_path",
        help="file path to the trained Detectron2 model",
        default="/data/model_final.pth",
    )
    parser.add_argument(
        "--dataset_dir",
        help="folder path to COCO format dataset that were used to trained the model",
        default="/data/coco_dataset",
    )
    parser.add_argument(
        "--motion_threshold",
        type=float,
        help="motion threshold between 0 to 1",
        default=0.01,
    )
    parser.add_argument(
        "--score_threshold",
        type=float,
        help="class score threshold",
        default=0.1,
    )
    parser.add_argument(
        "--subject_names",
        type=str,
        default=None,
        help="optional comma-separated list of subject names",
    )
    parser.add_argument(
        "--behavior_names",
        type=str,
        default=None,
        help="optional comma-separated list of behavior names",
    )
    parser.add_argument(
        "--zone_info",
        type=str,
        default=None,
        help="optional LabelMe zone JSON file or background polygon coordinates",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="skip rendering annotated *_tracked.mp4 videos and export NIX CSVs only",
    )
    parser.add_argument(
        "--no_swap_left_right",
        action="store_true",
        help="disable automatic Left/Right label swapping across the horizontal midpoint",
    )
    return parser.parse_args(args)


# Backward-compatible alias for legacy callers.
parse_arges = parse_args


def main():
    from annolid.services.export import (
        default_glitter2_nix_csv_path,
        export_glitter2_nix,
    )

    args = parse_args()
    segmentor = None
    videos = get_videos(args.video_folder, args.video_pattern)
    csvs = get_tracking_csvs(args.csv_folder, args.csv_pattern)
    if os.path.exists(args.model_path) and os.path.exists(args.dataset_dir):
        segmentor = get_segmentor(
            args.model_path, args.dataset_dir, args.score_threshold
        )
    for v in videos:
        if segmentor:
            segmentor.on_video(v)
        video_name = Path(v).stem
        try:
            csv_file = csvs[video_name]
        except KeyError:
            print("No tracking csv for video: ", video_name)
            continue
        out_nix_csv = default_glitter2_nix_csv_path(csv_file)
        export_glitter2_nix(
            video_file=v,
            tracking_results=csv_file,
            out_nix_csv_file=out_nix_csv,
            zone_info=args.zone_info,
            score_threshold=args.score_threshold,
            motion_threshold=args.motion_threshold,
            subject_names=args.subject_names,
            behavior_names=args.behavior_names,
            write_video=not args.no_video,
            swap_left_right=not args.no_swap_left_right,
        )
        print("Finish tracking video: ", video_name)


if __name__ == "__main__":
    main()
