import argparse
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np


def find_tiff_files(folder):
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"TIFF input folder not found: {folder}")
    tiff_files = [
        str(folder_path / filename)
        for filename in sorted(os.listdir(folder_path))
        if (filename.lower().endswith(".tif") or filename.lower().endswith(".tiff"))
        and (folder_path / filename).is_file()
    ]
    return tiff_files


def _to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    if gray.dtype == np.uint8:
        return gray

    arr = gray.astype(np.float64, copy=False)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(gray.shape, dtype=np.uint8)
    lo = float(np.min(arr[finite]))
    hi = float(np.max(arr[finite]))
    if hi <= lo:
        return np.zeros(gray.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)
    scaled = np.where(finite, scaled, 0.0)
    return scaled.astype(np.uint8)


def scale_with_contrast(image):
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Cannot apply contrast enhancement to an empty image.")

    gray_u8 = _to_uint8_grayscale(image)
    equ = cv2.equalizeHist(gray_u8)
    return cv2.cvtColor(equ, cv2.COLOR_GRAY2BGR)


def _open_video_writer(
    output_path: Path, fps: float, size: tuple[int, int]
) -> cv2.VideoWriter:
    for codec in ("mp4v", "avc1", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Unable to open VideoWriter for: {output_path}")


def main(input_folder, output_video, fps: float = 24.0):
    if float(fps) <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")

    tiff_files = find_tiff_files(input_folder)
    if not tiff_files:
        raise ValueError(f"No TIFF files found in: {input_folder}")

    first_image = cv2.imread(tiff_files[0], cv2.IMREAD_UNCHANGED)
    if first_image is None or first_image.size == 0:
        raise RuntimeError(f"Failed to read first TIFF image: {tiff_files[0]}")
    height, width = first_image.shape[:2]
    if width <= 0 or height <= 0:
        raise RuntimeError(
            f"Invalid image dimensions ({width}x{height}) in {tiff_files[0]}"
        )

    final_output = Path(output_video)
    final_output.parent.mkdir(parents=True, exist_ok=True)
    suffix = final_output.suffix or ".mp4"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{final_output.stem}.",
        suffix=f".tmp{suffix}",
        dir=str(final_output.parent),
    )
    os.close(fd)
    tmp_output = Path(tmp_name)
    tmp_output.unlink(missing_ok=True)

    out = _open_video_writer(tmp_output, float(fps), (width, height))
    try:
        for tiff_file in tiff_files:
            image = cv2.imread(tiff_file, cv2.IMREAD_UNCHANGED)
            if image is None or image.size == 0:
                raise RuntimeError(f"Failed to read TIFF image: {tiff_file}")
            image_scaled = scale_with_contrast(image)
            if image_scaled.shape[:2] != (height, width):
                image_scaled = cv2.resize(
                    image_scaled, (width, height), interpolation=cv2.INTER_AREA
                )
            out.write(image_scaled)
    except BaseException:
        out.release()
        tmp_output.unlink(missing_ok=True)
        raise
    else:
        out.release()
        os.replace(tmp_output, final_output)


if __name__ == "__main__":
    """ python tiff2video.py /Fluo-N2DL-HeLa/01 /Fluo-N2DL-HeLa/01.mp4
    """
    parser = argparse.ArgumentParser(
        description="Convert TIFF files to a video with contrast enhancement"
    )
    parser.add_argument(
        "input_folder", type=str, help="Path to the folder containing TIFF files"
    )
    parser.add_argument(
        "output_video", type=str, help="Path to the output video file (MP4)"
    )
    parser.add_argument(
        "--fps", type=float, default=24.0, help="Output frames per second"
    )
    args = parser.parse_args()

    main(args.input_folder, args.output_video, fps=args.fps)
