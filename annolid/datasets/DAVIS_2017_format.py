from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

from annolid.datasets._utils import probe_image_size, sanitize_filename_component
from annolid.datasets.labelme_collection import IMAGE_EXTENSIONS
from annolid.utils.atomic_io import atomic_save_pil_image, install_file


def detect_resolution(image_path: str | Path) -> str:
    """Detect the EXIF-oriented resolution of *image_path* as ``'{height}p'``."""
    _width, height = probe_image_size(image_path)
    return f"{height}p"


def _find_source_image_for_mask(video_folder: Path, mask_path: Path) -> Optional[Path]:
    stem = mask_path.stem.removesuffix("_mask")
    for ext in (mask_path.suffix, *IMAGE_EXTENSIONS):
        candidate = video_folder / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
        upper_cand = video_folder / f"{stem}{ext.upper()}"
        if upper_cand != candidate and upper_cand.is_file():
            return upper_cand
    return None


def convert_to_davis_format(
    input_folder: str | Path, output_folder: str | Path
) -> None:
    """Convert video frames and ``*_mask.png`` masks to DAVIS format."""
    input_root = Path(input_folder).expanduser().resolve()
    output_root = Path(output_folder).expanduser().resolve()

    video_folders = sorted(
        (
            f
            for f in input_root.iterdir()
            if f.is_dir()
            and f.resolve() != output_root
            and output_root not in f.resolve().parents
        ),
        key=lambda p: p.name.lower(),
    )

    for video_folder in video_folders:
        mask_files = sorted(video_folder.glob("*_mask.png"))
        video_name = sanitize_filename_component(video_folder.name, fallback="video")
        used_frame_names: set[str] = set()

        for mask_path in mask_files:
            src_image_path = _find_source_image_for_mask(video_folder, mask_path)
            if src_image_path is None:
                continue

            with Image.open(src_image_path) as raw_img:
                img_format = raw_img.format
                img_t = ImageOps.exif_transpose(raw_img)
                resolution = f"{img_t.size[1]}p"
                jpeg_images_folder = output_root / "JPEGImages" / resolution
                annotations_folder = output_root / "Annotations" / resolution

                base_name = src_image_path.stem
                raw_frame = base_name.rsplit("_", 1)[-1]
                frame_number = sanitize_filename_component(
                    raw_frame if raw_frame.isdigit() else base_name,
                    fallback=base_name,
                )
                if frame_number in used_frame_names:
                    frame_number = sanitize_filename_component(
                        base_name, fallback=f"frame_{len(used_frame_names)}"
                    )
                used_frame_names.add(frame_number)

                video_jpeg_folder = jpeg_images_folder / video_name
                video_annotation_folder = annotations_folder / video_name
                video_jpeg_folder.mkdir(parents=True, exist_ok=True)
                video_annotation_folder.mkdir(parents=True, exist_ok=True)

                dst_image_path = video_jpeg_folder / f"{frame_number}.jpg"
                dst_mask_path = video_annotation_folder / f"{frame_number}.png"

                if img_format == "JPEG" and img_t is raw_img:
                    install_file(src_image_path, dst_image_path, mode="copy")
                else:
                    rgb_img = img_t.convert("RGB") if img_t.mode != "RGB" else img_t
                    atomic_save_pil_image(rgb_img, dst_image_path)
            install_file(mask_path, dst_mask_path, mode="copy")

    print(f"Conversion to DAVIS format completed in {output_folder}")


if __name__ == "__main__":
    # Example usage
    input_folder = "/path/to/Freezing"
    output_folder = "/path/to/Freezing/mouse_parts"

    convert_to_davis_format(input_folder, output_folder)
