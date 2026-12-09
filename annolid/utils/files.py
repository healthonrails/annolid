import argparse
import json
import logging
import re
import cv2
import glob
import os
import os.path as osp
import subprocess
import platform
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.atomic_io import atomic_write_dataframe_csv, atomic_write_json

logger = logging.getLogger(__name__)

DEFAULT_DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024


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
    import pandas as pd
    from annolid.postprocessing.video_timestamp_annotator import annotate_csv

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

    # --- Core Logic for Keeping New Rows on Exact Match ---
    if existing_data.empty:
        # If existing_data is empty, just use the new data as the combined result
        combined_df = new_df.copy()
    else:
        # If existing_data is not empty, proceed with filtering and merging.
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

    # If a timestamps column exists (from a previous run), drop it so that only the core columns are used for duplicate checks.
    if "timestamps" in combined_df.columns:
        combined_df = combined_df.drop(columns=["timestamps"])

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
        timestamps_seconds = pd.to_datetime(cleaned_df["frame_number"] / fps, unit="s")
        cleaned_df["timestamps"] = timestamps_seconds.dt.time

    # Write the cleaned DataFrame atomically back to the CSV file without the index.
    atomic_write_dataframe_csv(output_file, cleaned_df, index=False)
    annotate_csv(Path(output_file), Path(video_path))


# Function to clone a Git repository


def clone_git_repository(repo_url, destination_path, *, timeout: float = 300.0):
    from urllib.parse import urlparse

    url_text = str(repo_url or "").strip()
    if not url_text or url_text.startswith("-"):
        raise ValueError(f"Invalid git repository URL: {repo_url!r}")
    parsed = urlparse(url_text)
    if parsed.scheme and parsed.scheme.lower() not in {"https", "http", "ssh", "git"}:
        raise ValueError(f"Unsupported git repository URL scheme: {parsed.scheme!r}")
    if url_text.lower().startswith("ext::"):
        raise ValueError("Unsupported git ext:: transport.")

    # Create the destination directory if it doesn't exist
    os.makedirs(destination_path, exist_ok=True)

    # Execute the Git clone command with `--` to prevent option injection.
    try:
        subprocess.run(
            ["git", "clone", "--", url_text, str(destination_path)],
            check=True,
            timeout=float(timeout),
        )
    except Exception as exc:
        logger.error("Failed to clone repository %s: %s", url_text, exc)
        raise
    logger.info("Repository cloned successfully to %s", destination_path)


# Function to download a file


def download_file(
    url,
    destination_path,
    *,
    timeout: float = 30.0,
    max_bytes: int | None = DEFAULT_DOWNLOAD_MAX_BYTES,
):
    from urllib.parse import urlparse
    import requests

    url_text = str(url or "").strip()
    parsed = urlparse(url_text)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported download URL scheme or host: {url!r}")
    if max_bytes is not None:
        max_bytes = int(max_bytes)
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    dest = Path(destination_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url_text, timeout=max(1.0, float(timeout)), stream=True)
    tmp_path: Path | None = None
    try:
        status_code = getattr(response, "status_code", None)
        if status_code != 200:
            logger.error("Failed to download %s (HTTP %s)", url_text, status_code)
            raise_for_status = getattr(response, "raise_for_status", None)
            if callable(raise_for_status):
                raise_for_status()
            raise RuntimeError(f"Failed to download {url_text}: HTTP {status_code}")

        headers = getattr(response, "headers", None) or {}
        raw_content_length = headers.get("Content-Length") or headers.get(
            "content-length"
        )
        if max_bytes is not None and raw_content_length is not None:
            try:
                declared_size = int(str(raw_content_length).strip())
            except ValueError:
                declared_size = None
            if declared_size is not None and declared_size > max_bytes:
                raise ValueError(
                    f"Download size ({declared_size} bytes) exceeds maximum allowed "
                    f"limit ({max_bytes} bytes)."
                )

        total_bytes = 0
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if max_bytes is not None and total_bytes > max_bytes:
                    raise ValueError(
                        f"Download exceeded maximum allowed limit ({max_bytes} bytes)."
                    )
                tmp_fh.write(chunk)
            tmp_fh.flush()
            try:
                os.fsync(tmp_fh.fileno())
            except OSError:
                pass

        os.replace(tmp_path, dest)
        tmp_path = None
        logger.info("Download complete: %s (%d bytes)", dest, total_bytes)
        return dest
    except Exception:
        logger.exception("Error downloading %s to %s", url_text, dest)
        raise
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except (OSError, RuntimeError, AttributeError, ValueError):
                logger.debug(
                    "Failed to close download HTTP response",
                    exc_info=True,
                )


def open_or_start_file(file_name, *, timeout: float = 15.0):
    resolved_target = str(Path(str(file_name)).expanduser().resolve())
    # macOS
    if platform.system() == "Darwin":
        subprocess.run(("open", resolved_target), check=False, timeout=timeout)
    # Windows
    elif platform.system() == "Windows":
        os.startfile(resolved_target)
    # linux
    else:
        subprocess.run(("xdg-open", resolved_target), check=False, timeout=timeout)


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
        list: list of results files
    """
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


def create_cluster_folders(cluster_labels, dest_dir="/data/video_embidings"):
    """create a subfolder for each cluster

    Args:
        cluster_labels (list): unique cluster labels
        dest_dir (str, optional): root dir for clusters. Defaults to '/data/video_embidings'.
    """
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
    for label in cluster_labels:
        label_folder = os.path.join(dest_dir, f"cluster_{label}")
        if not os.path.exists(label_folder):
            os.makedirs(label_folder)


def create_video_from_images(
    img_folder, video_name, suffix="png", show_height=540, show_width=960, show_fps=20
):
    """Create a video from a folder of images.

    Args:
        img_folder (str): Path to the folder containing the images.
        video_name (str): Name of the output video file.
        suffix (str): Suffix of the image files. Default is 'png'.
        show_height (int): Height of the video display window. Default is 540.
        show_width (int): Width of the video display window. Default is 960.
        show_fps (int): Frames per second of the output video. Default is 20.
    """
    saved_img_paths = glob.glob(os.path.join(str(img_folder), f"*.{suffix}"))

    fps = show_fps
    size = (show_width, show_height)

    videowriter = cv2.VideoWriter(
        video_name, cv2.VideoWriter_fourcc("M", "J", "P", "G"), fps, size
    )

    for saved_img_path in sorted(saved_img_paths):
        img = cv2.imread(saved_img_path)
        img = cv2.resize(img, size)
        videowriter.write(img)

    videowriter.release()
    print("Video is finished.")


def create_gif(
    img_folder: str,
    gif_name: str,
    suffix: str,
    show_height: int,
    show_width: int,
    show_fps: int,
    start_frame: int = 0,
    end_frame: int = -1,
) -> None:
    """
    Create a GIF from a sequence of images.

    Parameters:
    -----------
    img_folder : str
        The directory path of the images.
    gif_name : str
        The name of the GIF file to be created.
    suffix : str
        The file extension of the images.
    show_height : int
        The height of the images to be displayed.
    show_width : int
        The width of the images to be displayed.
    show_fps : int
        The frames per second of the GIF.
    start_frame : int, optional
        The starting index of the image sequence. Default is 0.
    end_frame : int, optional
        The ending index of the image sequence. Default is -1, which means to the end of the sequence.

    Returns:
    --------
    None
    """
    import imageio

    # Get the paths of the images
    saved_img_paths = glob.glob(os.path.join(str(img_folder), f"*.{suffix}"))

    # Set the frames per second and size of the images
    fps = show_fps
    size = (show_width, show_height)

    # Get the end frame index if it is not specified
    end_frame = end_frame if end_frame > start_frame else len(saved_img_paths)

    # Load the images and resize them to the specified size
    frames = []
    for img_path in sorted(saved_img_paths)[start_frame:end_frame]:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img)

    # Save the GIF with the specified parameters
    imageio.mimsave(gif_name, frames, "GIF", duration=1 / fps)
    print("GIF is finished.")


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
