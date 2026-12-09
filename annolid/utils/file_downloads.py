"""Git repository cloning, HTTP downloads, OS file opening, and video/GIF export helpers."""

from __future__ import annotations

import glob
import logging
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)

DEFAULT_DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024

__all__ = [
    "DEFAULT_DOWNLOAD_MAX_BYTES",
    "clone_git_repository",
    "create_gif",
    "create_video_from_images",
    "download_file",
    "open_or_start_file",
]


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
