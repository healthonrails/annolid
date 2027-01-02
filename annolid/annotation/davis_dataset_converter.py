from __future__ import annotations

import logging
from pathlib import Path
import random
from typing import Optional

from PIL import Image, ImageOps

from annolid.datasets._utils import (
    image_needs_exif_transpose,
    probe_image_size,
    sanitize_filename_component,
)
from annolid.utils.atomic_io import atomic_save_pil_image, install_file

logger = logging.getLogger(__name__)

_IMAGE_CANDIDATE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def detect_resolution(image_path):
    """
    Detects the resolution of the given image.

    Args:
        image_path (str | Path): Path to the image file.

    Returns:
        str: Resolution in the format '{height}p'.
    """
    probed = probe_image_size(Path(image_path))
    if probed is None:
        raise ValueError(f"Unable to read image dimensions: {image_path}")
    _width, height = probed
    return f"{height}p"


def create_davis_structure(output_folder, dataset_name, dataset_year):
    """
    Creates the folder structure for the DAVIS dataset.

    Args:
        output_folder (str | Path): Path to the output folder
            where the DAVIS structure will be created.
        dataset_name (str): Name of the dataset.
        dataset_year (str): Year of the dataset.
    """
    safe_name = sanitize_filename_component(str(dataset_name), fallback="DAVIS")
    safe_year = sanitize_filename_component(str(dataset_year), fallback="2017")
    dataset_folder = Path(output_folder) / safe_name / safe_year
    trainval_folder = dataset_folder / "trainval"
    test_dev_folder = dataset_folder / "test-dev"

    for subfolder in ["Annotations", "JPEGImages"]:
        for main_folder in [trainval_folder, test_dev_folder]:
            (main_folder / subfolder).mkdir(parents=True, exist_ok=True)

    return trainval_folder, test_dev_folder


def _find_matching_frame_image(video_dir: Path, mask_path: Path) -> Optional[Path]:
    stem = mask_path.stem.removesuffix("_mask")
    preferred = video_dir / f"{stem}{mask_path.suffix}"
    if preferred.is_file():
        return preferred
    for ext in _IMAGE_CANDIDATE_EXTS:
        cand = video_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
        cand_upper = video_dir / f"{stem}{ext.upper()}"
        if cand_upper.is_file():
            return cand_upper
    return None


def copy_files(mask_file, img_file_name, video_folder, resolution, output_subfolder):
    """
    Copies image and mask files to the appropriate location in the DAVIS structure.

    Args:
        mask_file (str | Path): Path to the mask file.
        img_file_name (str): Name of the corresponding image file.
        video_folder (str | Path): Path to the video folder containing the files.
        resolution (str | None): Resolution of the files (inferred from image if None).
        output_subfolder (Path): Path to the output subfolder (trainval or test-dev).
    """
    src_image_path = Path(video_folder) / img_file_name
    src_mask_path = Path(mask_file)

    needs_transpose = image_needs_exif_transpose(src_image_path)
    with Image.open(src_image_path) as img:
        if not needs_transpose and img.format == "JPEG" and img.mode == "RGB":
            _w, height = img.size
            copy_directly = True
            rgb_img = None
        else:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            _w, height = rgb_img.size
            copy_directly = False

    resolved_res = resolution or f"{height}p"
    jpeg_images_folder = Path(output_subfolder) / "JPEGImages" / resolved_res
    annotations_folder = Path(output_subfolder) / "Annotations" / resolved_res
    jpeg_images_folder.mkdir(parents=True, exist_ok=True)
    annotations_folder.mkdir(parents=True, exist_ok=True)

    base_name = Path(img_file_name).stem
    video_name = sanitize_filename_component(Path(video_folder).name, fallback="video")
    frame_number = sanitize_filename_component(
        base_name.rsplit("_", 1)[-1], fallback="0"
    )

    video_jpeg_folder = jpeg_images_folder / video_name
    video_annotation_folder = annotations_folder / video_name
    video_jpeg_folder.mkdir(exist_ok=True)
    video_annotation_folder.mkdir(exist_ok=True)

    dst_image_path = video_jpeg_folder / f"{frame_number}.jpg"
    dst_mask_path = video_annotation_folder / f"{frame_number}.png"

    try:
        if copy_directly:
            install_file(src_image_path, dst_image_path, mode="copy")
        else:
            assert rgb_img is not None
            atomic_save_pil_image(rgb_img, dst_image_path, format="JPEG", quality=95)
    finally:
        if rgb_img is not None:
            rgb_img.close()
    install_file(src_mask_path, dst_mask_path, mode="copy")


def process_video_folder(video_folder, output_subfolder):
    """
    Processes a single video folder, copying its files
    to the appropriate location in the DAVIS structure.

    Args:
        video_folder (str | Path): Path to the video folder to process.
        output_subfolder (Path): Path to the output subfolder (trainval or test-dev).
    """
    video_dir = Path(video_folder)
    mask_files = sorted(
        p
        for p in video_dir.iterdir()
        if p.is_file() and p.name.lower().endswith("_mask.png")
    )
    for mask_path in mask_files:
        img_path = _find_matching_frame_image(video_dir, mask_path)
        if img_path is None:
            logger.warning(
                "Skipping mask without matching image in %s: %s",
                video_dir,
                mask_path.name,
            )
            continue
        copy_files(mask_path, img_path.name, video_dir, None, output_subfolder)


def split_video_folders(video_folders, trainval_ratio=0.8, *, seed: int = 0):
    """
    Splits video folders into training/validation and testing sets deterministically.

    Args:
        video_folders (Sequence): Video folder paths.
        trainval_ratio (float): Ratio of the data to be used for training/validation.
        seed (int): Random seed for deterministic shuffling.

    Returns:
        tuple: Two lists of video folders, one for training/validation and one for testing.
    """
    items = list(video_folders)
    random.Random(int(seed)).shuffle(items)
    ratio = float(trainval_ratio)
    if ratio <= 0.0:
        split_index = 0
    elif ratio >= 1.0:
        split_index = len(items)
    elif len(items) == 1:
        split_index = 1
    else:
        split_index = max(1, min(len(items) - 1, int(round(len(items) * ratio))))
    trainval_folders = items[:split_index]
    test_dev_folders = items[split_index:]
    return trainval_folders, test_dev_folders


def convert_to_davis_format(
    input_folder,
    output_folder,
    dataset_name="DAVIS",
    dataset_year="2017",
    trainval_ratio=0.8,
    *,
    seed: int = 0,
):
    """
    Converts video frames and their corresponding masks from a custom format to the DAVIS format.

    Args:
        input_folder (str | Path): Path to the input folder containing video subfolders.
        output_folder (str | Path): Path to the output folder where the DAVIS formatted data will be saved.
        dataset_name (str): Name of the dataset (default is 'DAVIS').
        dataset_year (str): Year of the dataset (default is '2017').
        trainval_ratio (float): Ratio of the data to be used for training/validation.
        seed (int): Random seed for deterministic trainval/test-dev split.
    """
    in_root = Path(input_folder).expanduser().resolve()
    out_root = Path(output_folder).expanduser().resolve()
    if (
        out_root == in_root
        or in_root in out_root.parents
        or out_root in in_root.parents
    ):
        raise ValueError(
            f"Refusing overlapping DAVIS input/output folders: input={in_root}, output={out_root}"
        )

    video_folders = sorted(f for f in in_root.iterdir() if f.is_dir())
    trainval_folder, test_dev_folder = create_davis_structure(
        out_root, dataset_name, dataset_year
    )

    trainval_folders, test_dev_folders = split_video_folders(
        video_folders, trainval_ratio, seed=seed
    )

    for video_folder in trainval_folders:
        process_video_folder(video_folder, trainval_folder)

    for video_folder in test_dev_folders:
        process_video_folder(video_folder, test_dev_folder)

    logger.info("Conversion to %s format completed in %s", dataset_name, out_root)


if __name__ == "__main__":
    # Example usage
    input_folder = "."
    output_folder = "animals_dataset"

    convert_to_davis_format(input_folder, output_folder)
