import argparse
import codecs
import csv
import io
import math
import os
import queue
import select
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2

from annolid.core.media.ffmpeg import (
    resolve_ffmpeg_binary,
    terminate_process_safely,
)
from annolid.core.media.video import get_video_fps
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.logger import logger

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".mpeg",
    ".mpg",
    ".m4v",
    ".mts",
)


@dataclass(frozen=True)
class _EncoderProfile:
    name: str
    args: list[str]


def _resolve_ffmpeg_binary() -> str:
    return resolve_ffmpeg_binary() or "ffmpeg"


def _resolve_encoder_gop_size(fps_value: float | None = None) -> int:
    """Choose a seek-friendly keyframe interval (~1 keyframe/sec, clamped 1..60)."""
    if fps_value is not None:
        try:
            fps = float(fps_value)
            if math.isfinite(fps) and fps > 0:
                return max(1, min(60, int(round(fps))))
        except (TypeError, ValueError):
            pass
    return 30


def _candidate_encoder_profiles(gop_size: int | None = None) -> list[_EncoderProfile]:
    """Return ordered FFmpeg encoder profiles with explicit seekable GOP intervals.

    Omitting ``-g`` lets encoders such as ``libopenh264`` (common on Linux when
    ``h264_videotoolbox`` is unavailable) emit a single keyframe at frame 0 for
    the entire recording, turning mid-video random seeks into multi-second linear
    decodes. Always specify ``-g`` and prefer ``libx264`` ahead of ``libopenh264``.
    """
    resolved_gop = (
        max(1, min(240, int(gop_size)))
        if gop_size is not None
        else _resolve_encoder_gop_size()
    )
    gop_args = ["-g", str(resolved_gop)]
    return [
        _EncoderProfile(
            name="h264_videotoolbox",
            args=[
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "4M",
                *gop_args,
                "-pix_fmt",
                "yuv420p",
            ],
        ),
        _EncoderProfile(
            name="libx264",
            args=[
                "-c:v",
                "libx264",
                "-crf",
                "23",
                *gop_args,
                "-pix_fmt",
                "yuv420p",
            ],
        ),
        _EncoderProfile(
            name="libopenh264",
            args=[
                "-c:v",
                "libopenh264",
                "-b:v",
                "2M",
                *gop_args,
                "-pix_fmt",
                "yuv420p",
            ],
        ),
        _EncoderProfile(
            name="mpeg4",
            args=[
                "-c:v",
                "mpeg4",
                "-q:v",
                "5",
                *gop_args,
                "-pix_fmt",
                "yuv420p",
            ],
        ),
    ]


def _parse_ffmpeg_time_to_ms(value: str) -> int | None:
    text = value.strip()
    if not text or text.upper() == "N/A":
        return None
    parts = text.split(":")
    if len(parts) != 3:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return None
    if hours < 0 or minutes < 0 or seconds < 0 or not math.isfinite(seconds):
        return None
    total_seconds = hours * 3600.0 + minutes * 60.0 + seconds
    return max(0, int(round(total_seconds * 1000.0)))


def _parse_ffmpeg_progress_line(line: str) -> tuple[str, int | str] | None:
    if "=" not in line:
        return None
    key, value = line.strip().split("=", 1)
    if key == "out_time":
        parsed_ms = _parse_ffmpeg_time_to_ms(value)
        if parsed_ms is None:
            return None
        return key, parsed_ms
    if key in {"out_time_ms", "out_time_us"}:
        try:
            numeric = int(value)
        except ValueError:
            return None
        if numeric < 0:
            return None
        if key == "out_time_us":
            numeric = numeric // 1000
        return key, max(0, numeric)
    if key == "progress":
        return key, value.strip()
    return None


class _FfmpegProgressTracker:
    """Resolve real FFmpeg progress blocks while preserving legacy ms-only mocks.

    Real FFmpeg ``-progress pipe:1`` emits ``out_time_us`` and ``out_time_ms``
    both in microseconds alongside ``out_time=HH:MM:SS.ffffff`` before each
    ``progress=continue|end`` line. Buffering each block lets us prefer
    ``out_time`` -> ``out_time_us`` -> ``out_time_ms`` without double-scaling
    or jumping prematurely to 100%.
    """

    def __init__(self) -> None:
        self._block_out_time: int | None = None
        self._block_out_time_us: int | None = None
        self._block_out_time_ms: int | None = None
        self._saw_canonical_time = False

    def feed_line(self, line: str) -> int | None:
        parsed = _parse_ffmpeg_progress_line(line)
        if parsed is None:
            return None
        key, value = parsed
        if key == "out_time":
            self._block_out_time = int(value)
            self._saw_canonical_time = True
            return None
        if key == "out_time_us":
            self._block_out_time_us = int(value)
            self._saw_canonical_time = True
            return None
        if key == "out_time_ms":
            self._block_out_time_ms = int(value)
            return None
        if key == "progress":
            return self.flush()
        return None

    def flush(self) -> int | None:
        resolved: int | None = None
        if self._block_out_time is not None:
            resolved = self._block_out_time
        elif self._block_out_time_us is not None:
            resolved = self._block_out_time_us
        elif self._block_out_time_ms is not None and not self._saw_canonical_time:
            resolved = self._block_out_time_ms
        self._block_out_time = None
        self._block_out_time_us = None
        self._block_out_time_ms = None
        return resolved


def _resolve_output_filename(
    video_path: Path,
    output_folder: Path,
    *,
    apply_denoise: bool,
    used_names: set[str],
    reserved_input_paths: set[Path] | None = None,
) -> tuple[str, Path]:
    root = video_path.stem
    base_suffix = "_fix" if apply_denoise else ""
    candidate = f"{root}{base_suffix}.mp4"
    output_path = output_folder / candidate

    def _conflicts_with_input(path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        if reserved_input_paths is not None and resolved in reserved_input_paths:
            return True
        try:
            return resolved == video_path.resolve()
        except OSError:
            return False

    if _conflicts_with_input(output_path):
        candidate = f"{root}{base_suffix}_downsampled.mp4"
        output_path = output_folder / candidate

    if candidate.lower() in used_names or _conflicts_with_input(output_path):
        ext_slug = video_path.suffix.lstrip(".").lower() or "video"
        candidate = f"{root}_{ext_slug}{base_suffix}.mp4"
        output_path = output_folder / candidate
        counter = 2
        while candidate.lower() in used_names or _conflicts_with_input(output_path):
            candidate = f"{root}_{ext_slug}{base_suffix}_{counter}.mp4"
            output_path = output_folder / candidate
            counter += 1

    used_names.add(candidate.lower())
    return candidate, output_path


def _is_audio_encoding_error(stderr: str) -> bool:
    """Return True when FFmpeg stderr indicates an audio encoder or audio muxing failure."""
    lowered = (stderr or "").lower()
    if not lowered:
        return False
    explicit_markers = (
        "unknown encoder 'aac'",
        'unknown encoder "aac"',
        "encoder 'aac' is experimental",
        "could not find tag for codec",
        "codec not currently supported in container",
        "unsupported audio",
        "audio encoder",
        "invalid audio",
    )
    if any(marker in lowered for marker in explicit_markers):
        return True
    if "audio" in lowered and (
        "error initializing output stream" in lowered
        or "error while opening encoder" in lowered
        or "could not open encoder" in lowered
    ):
        return True
    return False


def _audio_fallback_modes(copy_audio: bool) -> list[tuple[str, list[str]]]:
    """Ordered audio encoding modes: prefer AAC/copy, drop audio only with explicit warning."""
    if copy_audio:
        return [
            ("copy", ["-c:a", "copy"]),
            ("aac", ["-c:a", "aac", "-b:a", "128k"]),
            ("no_audio", ["-an"]),
        ]
    return [
        ("aac", ["-c:a", "aac", "-b:a", "128k"]),
        ("copy", ["-c:a", "copy"]),
        ("no_audio", ["-an"]),
    ]


def _make_temp_output_path(output_path: Path) -> Path:
    suffix = output_path.suffix or ".mp4"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=f".tmp{suffix}",
        dir=str(output_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.unlink(missing_ok=True)
    return tmp_path


def _ffmpeg_cancel_poll_interval() -> float:
    raw_value = os.environ.get("ANNOLID_FFMPEG_CANCEL_POLL_INTERVAL", "0.2")
    try:
        interval = float(raw_value)
    except (TypeError, ValueError):
        return 0.2
    if interval <= 0:
        return 0.2
    return max(0.05, min(interval, 2.0))


def _is_windows_platform() -> bool:
    return os.name == "nt"


def _probe_video_duration_ms(video_path: str) -> int | None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_count <= 0 or fps <= 0:
            return None
        return int((frame_count / fps) * 1000)
    finally:
        cap.release()


def extract_frames_with_opencv(video_path, output_dir=None, start_number=0, quality=95):
    """
    Extract frames from a video file and save them as high-quality JPEG images using OpenCV.
    The saved file names start with the video name followed by an underscore and a 9-digit number.

    If the output directory already contains the same or more frames than the video, extraction is skipped.

    Args:
        video_path (str): Path to the input video file.
        output_dir (str, optional): Directory where the extracted frames will be saved.
                                    Defaults to the video path without its file extension.
        start_number (int): Starting number for naming the output JPEG files.
        quality (int): JPEG quality factor (0 to 100, where 100 is the best quality).

    Returns:
        str: The output directory path where frames are saved.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If the video file cannot be opened.
    """
    # Check if the video file exists
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Set the default output directory to be the video path without the file extension
    if output_dir is None:
        output_dir = os.path.splitext(video_path)[0]

    # Create the output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    try:
        # Get the total number of frames in the video
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Count existing JPEG files in the output directory
        existing_frames = len(
            [f for f in os.listdir(output_dir) if f.lower().endswith(".jpg")]
        )

        # Check if the output directory already has the required number of frames
        if total_frames > 0 and existing_frames >= total_frames:
            logger.info(
                f"Output directory already contains {existing_frames} frames, skipping extraction."
            )
            return output_dir

        jpeg_quality = max(1, min(int(quality), 100))

        # Extract frames
        frame_number = start_number
        while True:
            ret, frame = cap.read()
            if not ret:
                break  # Exit loop if no frame is returned (end of video)

            # Construct the output file path with the video name and a 9-digit zero-padded numbering
            output_filename = os.path.join(output_dir, f"{frame_number:09d}.jpg")

            # Save the frame as a JPEG image with specified quality
            if not cv2.imwrite(
                output_filename, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            ):
                logger.warning("Failed to write extracted frame: %s", output_filename)

            frame_number += 1
    finally:
        # Release the video capture object
        cap.release()

    logger.info(f"Frames extracted and saved in: {output_dir}")
    return output_dir


def frame_to_timestamp(frames, fps):
    fps_value = float(fps)
    if not math.isfinite(fps_value) or fps_value <= 0:
        raise ValueError(f"FPS must be a positive finite number, got {fps!r}")
    return [frame / fps_value for frame in frames]


def collect_video_metadata(input_folder):
    """
    Collects metadata for each video file in the specified input folder.

    Args:
    - input_folder (str): Path to the folder containing video files.

    Returns:
    - metadata (list of dicts): List of dictionaries containing metadata for each video.
    """
    metadata = []

    if not os.path.isdir(input_folder):
        logger.info("Input folder does not exist.")
        return metadata

    folder_path = Path(input_folder)
    video_files = [
        f
        for f in sorted(os.listdir(input_folder))
        if f.lower().endswith(VIDEO_EXTENSIONS) and (folder_path / f).is_file()
    ]

    if not video_files:
        logger.info("No video files found in the input folder.")
        return metadata

    for input_path_obj in (folder_path / f for f in video_files):
        input_path = str(input_path_obj)
        video_file = input_path_obj.name

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            logger.info(f"Error opening video file: {video_file}")
            continue

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            codec = cap.get(cv2.CAP_PROP_FOURCC)
        finally:
            cap.release()

        metadata_entry = {
            "video_name": video_file,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "codec": codec,
        }

        metadata.append(metadata_entry)

        logger.info(f"Collected metadata for {video_file}")

    return metadata


def save_metadata_to_csv(metadata, output_csv):
    """
    Saves video metadata to a CSV file.

    Args:
    - metadata (list of dicts): List of dictionaries containing video metadata.
    - output_csv (str): Path to the output CSV file.
    """
    if not metadata:
        logger.info("No metadata to save.")
        return

    fieldnames = ["video_name", "width", "height", "fps", "frame_count", "codec"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(metadata)
    atomic_write_text(output_csv, buf.getvalue(), encoding="utf-8")


def compress_and_rescale_video(
    input_folder,
    output_folder,
    scale_factor,
    input_video_path=None,
    fps=None,
    apply_denoise=False,
    auto_contrast=False,
    auto_contrast_strength=1.0,
    crop_x=None,
    crop_y=None,
    crop_width=None,
    crop_height=None,
    per_video_overrides: Mapping[str, Mapping[str, object]] | None = None,
    progress_callback=None,
    cancel_callback=None,
):
    """
    Compresses and rescales video files in the input folder using ffmpeg.
    Optionally applies spacetempo smoothing (denoising), adjusts FPS, and
    crops to a specified region.

    Args:
        input_folder (str): Path to the folder containing video files.
        output_folder (str): Path to the folder for processed videos.
        scale_factor (float): Scale factor for resizing videos (e.g., 0.25 for 25%).
        input_video_path (str, optional): If provided, process only this video file.
        fps (int): Frames per second for the output video.
        apply_denoise (bool): If True, applies spacetempo smoothing using the hqdn3d filter.
        auto_contrast (bool): If True, apply light auto-contrast enhancement.
        auto_contrast_strength (float): Strength multiplier for auto-contrast.
        crop_x (int, optional): X coordinate of the top-left corner for cropping.
        crop_y (int, optional): Y coordinate of the top-left corner for cropping.
        crop_width (int, optional): Width of the crop area.
        crop_height (int, optional): Height of the crop area.
        per_video_overrides (dict, optional): Map of input video path or filename
            to per-video settings dict. Supported keys per video:
            scale_factor, fps, apply_denoise, auto_contrast,
            auto_contrast_strength, crop_params.

    Returns:
        dict: A mapping from each output video filename to the executed FFmpeg command.
    """
    scale_factor_default = float(scale_factor)
    if not math.isfinite(scale_factor_default) or scale_factor_default <= 0:
        raise ValueError(
            f"scale_factor must be a positive finite number, got {scale_factor!r}"
        )

    if input_video_path:
        if not os.path.isfile(input_video_path):
            logger.info("Input video does not exist: %s", input_video_path)
            return {}
    elif not os.path.isdir(input_folder):
        logger.info("Input folder does not exist.")
        return {}
    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    if input_video_path:
        video_paths = [Path(input_video_path)]
    else:
        input_dir = Path(input_folder)
        video_paths = [
            input_dir / f
            for f in sorted(os.listdir(input_folder))
            if f.lower().endswith(VIDEO_EXTENSIONS) and (input_dir / f).is_file()
        ]

    if not video_paths:
        logger.info("No video files found in the input folder.")
        return {}

    command_log = {}
    used_output_names: set[str] = set()
    reserved_input_paths: set[Path] = set()
    for p in video_paths:
        try:
            reserved_input_paths.add(p.resolve())
        except OSError:
            pass
    total_videos = len(video_paths)
    video_durations_ms = [_probe_video_duration_ms(str(path)) for path in video_paths]
    total_duration_ms = sum(
        duration for duration in video_durations_ms if duration is not None
    )
    use_duration_progress = total_duration_ms > 0 and all(
        duration is not None and duration > 0 for duration in video_durations_ms
    )

    normalized_overrides: dict[str, dict[str, object]] = {}
    for raw_key, raw_config in (per_video_overrides or {}).items():
        if not isinstance(raw_config, Mapping):
            continue
        key_path = str(Path(raw_key))
        config = dict(raw_config)
        normalized_overrides[key_path] = config
        normalized_overrides[str(Path(raw_key).resolve())] = config
        normalized_overrides[Path(raw_key).name.lower()] = config

    def _resolve_override(video_path_obj: Path) -> dict[str, object] | None:
        resolved = str(video_path_obj.resolve())
        return (
            normalized_overrides.get(resolved)
            or normalized_overrides.get(str(video_path_obj))
            or normalized_overrides.get(video_path_obj.name.lower())
        )

    def _emit_progress(current_index: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(
                max(0, min(int(current_index), total_videos)),
                total_videos,
                str(message),
            )

    def _emit_percent_progress(
        completed_ms: int, current_ms: int, message: str
    ) -> None:
        if progress_callback is None:
            return
        if use_duration_progress and total_duration_ms > 0:
            overall_ms = max(0, min(completed_ms + current_ms, total_duration_ms))
            percent = max(0, min(int((overall_ms / total_duration_ms) * 100), 100))
            progress_callback(percent, 100, str(message))
            return
        _emit_progress(current_ms, message)

    def _is_cancelled() -> bool:
        return bool(cancel_callback and cancel_callback())

    def _raise_if_cancelled() -> None:
        if _is_cancelled():
            raise RuntimeError("Processing cancelled by user.")

    def _compute_even_scaled_dimensions(
        video_path: str,
        scale: float,
        crop_w: int | None = None,
        crop_h: int | None = None,
    ) -> tuple[int, int] | None:
        if crop_w is not None and crop_h is not None and crop_w > 0 and crop_h > 0:
            width = int(crop_w)
            height = int(crop_h)
        else:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            try:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            finally:
                cap.release()
        if width <= 0 or height <= 0:
            return None
        out_w = max(2, int(round(width * float(scale))))
        out_h = max(2, int(round(height * float(scale))))
        if out_w % 2:
            out_w -= 1
        if out_h % 2:
            out_h -= 1
        out_w = max(out_w, 2)
        out_h = max(out_h, 2)
        return out_w, out_h

    def _candidate_filter_chains(
        *,
        base_filter: str,
        apply_denoise: bool,
        auto_contrast: bool,
        auto_contrast_strength: float,
    ) -> list[tuple[str, str]]:
        contrast_strength = max(0.0, float(auto_contrast_strength))
        contrast = 1.0 + min(contrast_strength, 3.0) * 0.25
        brightness = min(max((contrast_strength - 1.0) * 0.03, -0.1), 0.1)
        saturation = 1.0 + min(contrast_strength, 3.0) * 0.06
        contrast_filter = (
            f"eq=contrast={contrast:.3f}:brightness={brightness:.3f}:"
            f"saturation={saturation:.3f}"
        )
        enhanced_base = (
            f"{base_filter},{contrast_filter}" if auto_contrast else base_filter
        )

        if not apply_denoise:
            return [("base", enhanced_base)]
        # Prefer the compact positional hqdn3d args first, then named args for
        # ffmpeg builds that reject positional parsing. Final fallback disables
        # denoise so scaling/compression can still complete.
        return [
            ("denoise_positional", f"{enhanced_base},hqdn3d=4.0:3.0:6.0:4.5"),
            (
                "denoise_named",
                (
                    f"{enhanced_base},"
                    "hqdn3d=luma_spatial=4.0:chroma_spatial=3.0:"
                    "luma_tmp=6.0:chroma_tmp=4.5"
                ),
            ),
            ("no_denoise_fallback", enhanced_base),
        ]

    def _run_ffmpeg_with_fallback(
        *,
        ffmpeg_bin: str,
        input_path: str,
        output_path: str,
        filter_chains: list[tuple[str, str]],
        copy_audio: bool,
        fps_value: float,
        scale_factor_value: float,
        crop_x_value: int | None = None,
        crop_y_value: int | None = None,
        crop_width_value: int | None = None,
        crop_height_value: int | None = None,
        completed_ms: int = 0,
        total_ms: int = 0,
        progress_prefix: str = "",
        streaming_label: str | None = None,
    ) -> tuple[list[str] | None, str | None, str | None, str | None]:
        audio_modes = _audio_fallback_modes(copy_audio)
        stream_progress_args = (
            ["-progress", "pipe:1", "-nostats"] if cancel_callback is not None else []
        )
        final_output_path = Path(output_path)
        attempts: list[tuple[str, str, str]] = []
        saw_filtergraph_error = False

        def _report_streaming_ms(current_ms: int | None, last_reported_ms: int) -> int:
            if (
                current_ms is not None
                and progress_callback is not None
                and total_ms > 0
                and current_ms != last_reported_ms
            ):
                _emit_percent_progress(
                    completed_ms,
                    current_ms,
                    f"Encoding {streaming_label}"
                    if streaming_label
                    else progress_prefix,
                )
                return current_ms
            return last_reported_ms

        def _run_ffmpeg_command(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            if cancel_callback is None:
                return subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            try:
                stdout_stream = proc.stdout
                stderr_stream = proc.stderr
                stdout_lines: list[str] = []
                stderr_lines: list[str] = []
                tracker = _FfmpegProgressTracker()
                last_reported_ms = -1

                if _is_windows_platform():
                    event_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
                    finished_streams: set[str] = set()

                    def _reader(stream, stream_name: str) -> None:
                        try:
                            while True:
                                line = stream.readline()
                                if not line:
                                    break
                                event_queue.put((stream_name, line))
                        finally:
                            event_queue.put((stream_name, None))

                    threads: list[threading.Thread] = []
                    for stream_name, stream in (
                        ("stdout", stdout_stream),
                        ("stderr", stderr_stream),
                    ):
                        if stream is None:
                            continue
                        thread = threading.Thread(
                            target=_reader,
                            args=(stream, stream_name),
                            daemon=True,
                        )
                        thread.start()
                        threads.append(thread)

                    try:
                        while True:
                            if _is_cancelled():
                                terminate_process_safely(proc, timeout=2.0)
                                raise RuntimeError("Processing cancelled by user.")
                            try:
                                stream_name, line = event_queue.get(
                                    timeout=_ffmpeg_cancel_poll_interval()
                                )
                            except queue.Empty:
                                returncode = proc.poll()
                                if returncode is not None and len(
                                    finished_streams
                                ) >= len(threads):
                                    break
                                continue
                            if line is None:
                                finished_streams.add(stream_name)
                                returncode = proc.poll()
                                if returncode is not None and len(
                                    finished_streams
                                ) >= len(threads):
                                    break
                                continue
                            if stream_name == "stdout":
                                stdout_lines.append(line)
                                last_reported_ms = _report_streaming_ms(
                                    tracker.feed_line(line), last_reported_ms
                                )
                            else:
                                stderr_lines.append(line)
                            returncode = proc.poll()
                            if returncode is not None and len(finished_streams) >= len(
                                threads
                            ):
                                break
                    finally:
                        for thread in threads:
                            thread.join(timeout=2)
                    last_reported_ms = _report_streaming_ms(
                        tracker.flush(), last_reported_ms
                    )
                    returncode = proc.poll()
                    stdout = "".join(stdout_lines)
                    stderr = "".join(stderr_lines)
                    if returncode is None:
                        returncode = proc.wait()
                    if returncode != 0:
                        raise subprocess.CalledProcessError(
                            returncode=returncode,
                            cmd=cmd,
                            output=stdout,
                            stderr=stderr,
                        )
                    return subprocess.CompletedProcess(
                        cmd, returncode=returncode, stdout=stdout, stderr=stderr
                    )

                streams = [
                    stream for stream in (stdout_stream, stderr_stream) if stream
                ]
                nonblocking_fds: dict[int, int] = {}
                decoders: dict[int, codecs.IncrementalDecoder] = {}
                partial_lines: dict[int, str] = {}
                for stream in streams:
                    sid = id(stream)
                    if sid in nonblocking_fds:
                        continue
                    try:
                        fd = stream.fileno()
                        if (
                            isinstance(fd, int)
                            and fd >= 0
                            and hasattr(os, "set_blocking")
                        ):
                            os.set_blocking(fd, False)
                            nonblocking_fds[sid] = fd
                            decoders[sid] = codecs.getincrementaldecoder("utf-8")(
                                errors="replace"
                            )
                            partial_lines[sid] = ""
                    except (
                        AttributeError,
                        OSError,
                        TypeError,
                        ValueError,
                        io.UnsupportedOperation,
                    ):
                        pass

                def _emit_stream_line(stream, line: str) -> None:
                    nonlocal last_reported_ms
                    if stream is stdout_stream:
                        stdout_lines.append(line)
                        last_reported_ms = _report_streaming_ms(
                            tracker.feed_line(line), last_reported_ms
                        )
                    else:
                        stderr_lines.append(line)

                def _drain_nonblocking_stream(stream) -> bool:
                    """Drain available bytes without blocking; return True on EOF."""
                    sid = id(stream)
                    fd = nonblocking_fds[sid]
                    decoder = decoders[sid]
                    eof = False
                    while True:
                        try:
                            chunk = os.read(fd, 4096)
                        except BlockingIOError:
                            break
                        except OSError:
                            eof = True
                            break
                        if not chunk:
                            eof = True
                            break
                        text = decoder.decode(chunk, final=False).replace("\r\n", "\n")
                        buf = partial_lines[sid] + text
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            _emit_stream_line(stream, line + "\n")
                        partial_lines[sid] = buf
                    if eof:
                        tail = decoder.decode(b"", final=True).replace("\r\n", "\n")
                        rem = partial_lines[sid] + tail
                        partial_lines[sid] = ""
                        if rem:
                            for line in rem.splitlines(keepends=True):
                                _emit_stream_line(stream, line)
                    return eof

                while True:
                    if _is_cancelled():
                        terminate_process_safely(proc, timeout=2.0)
                        raise RuntimeError("Processing cancelled by user.")
                    if streams:
                        ready, _, _ = select.select(
                            streams, [], [], _ffmpeg_cancel_poll_interval()
                        )
                        for stream in ready:
                            sid = id(stream)
                            if sid in nonblocking_fds:
                                if _drain_nonblocking_stream(stream):
                                    streams = [s for s in streams if s is not stream]
                            else:
                                line = stream.readline()
                                if not line:
                                    streams = [s for s in streams if s is not stream]
                                    continue
                                _emit_stream_line(stream, line)
                    else:
                        try:
                            proc.wait(timeout=_ffmpeg_cancel_poll_interval())
                        except subprocess.TimeoutExpired:
                            pass
                    returncode = proc.poll()
                    if returncode is not None:
                        if nonblocking_fds:
                            for stream in list(streams):
                                if id(stream) in nonblocking_fds:
                                    _drain_nonblocking_stream(stream)
                            for stream in (stdout_stream, stderr_stream):
                                if stream is None:
                                    continue
                                sid = id(stream)
                                if sid in partial_lines:
                                    rem = partial_lines[sid] + decoders[sid].decode(
                                        b"", final=True
                                    ).replace("\r\n", "\n")
                                    partial_lines[sid] = ""
                                    if rem:
                                        for tail_line in rem.splitlines(keepends=True):
                                            _emit_stream_line(stream, tail_line)
                            _report_streaming_ms(tracker.flush(), last_reported_ms)
                            stdout = "".join(stdout_lines)
                            stderr = "".join(stderr_lines)
                        else:
                            stdout_rest, stderr_rest = proc.communicate()
                            for tail_line in (stdout_rest or "").splitlines(
                                keepends=True
                            ):
                                last_reported_ms = _report_streaming_ms(
                                    tracker.feed_line(tail_line), last_reported_ms
                                )
                            _report_streaming_ms(tracker.flush(), last_reported_ms)
                            stdout = "".join(stdout_lines) + (stdout_rest or "")
                            stderr = "".join(stderr_lines) + (stderr_rest or "")
                        if returncode != 0:
                            raise subprocess.CalledProcessError(
                                returncode=returncode,
                                cmd=cmd,
                                output=stdout,
                                stderr=stderr,
                            )
                        return subprocess.CompletedProcess(
                            cmd, returncode=returncode, stdout=stdout, stderr=stderr
                        )
            finally:
                if proc.poll() is None:
                    terminate_process_safely(proc, timeout=2.0)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None and hasattr(stream, "close"):
                        try:
                            stream.close()
                        except (OSError, ValueError):
                            logger.debug(
                                "Failed to close ffmpeg subprocess pipe during cleanup",
                                exc_info=True,
                            )

        def _execute_attempt(
            cmd_prefix: list[str],
            *,
            filter_label: str,
            profile_label: str,
        ) -> tuple[list[str] | None, str | None]:
            nonlocal saw_filtergraph_error
            for mode_idx, (audio_label, current_audio_args) in enumerate(audio_modes):
                tmp_output = _make_temp_output_path(final_output_path)
                cmd = [
                    *cmd_prefix,
                    *current_audio_args,
                    "-movflags",
                    "+faststart",
                    str(tmp_output),
                ]
                logged_cmd = [
                    *cmd_prefix,
                    *current_audio_args,
                    "-movflags",
                    "+faststart",
                    str(final_output_path),
                ]
                try:
                    _run_ffmpeg_command(cmd)
                    if tmp_output.exists():
                        os.replace(tmp_output, final_output_path)
                    if audio_label == "no_audio":
                        logger.warning(
                            "Encoded %s without audio (-an) after audio encoder/muxer fallback.",
                            final_output_path.name,
                        )
                    return logged_cmd, None
                except FileNotFoundError:
                    tmp_output.unlink(missing_ok=True)
                    return None, f"FFmpeg executable not found: {ffmpeg_bin}"
                except subprocess.CalledProcessError as exc:
                    tmp_output.unlink(missing_ok=True)
                    stderr = (exc.stderr or "").strip()
                    summary_line = (
                        stderr.splitlines()[-1] if stderr else "unknown error"
                    )
                    lowered = stderr.lower()
                    if (
                        "filter not found" in lowered
                        or "error parsing filterchain" in lowered
                        or "error initializing a simple filtergraph" in lowered
                    ):
                        saw_filtergraph_error = True
                    attempt_profile = (
                        profile_label
                        if mode_idx == 0
                        else f"{profile_label}[audio:{audio_label}]"
                    )
                    attempts.append((filter_label, attempt_profile, summary_line))
                    if mode_idx + 1 < len(audio_modes) and _is_audio_encoding_error(
                        stderr
                    ):
                        logger.warning(
                            "FFmpeg audio mode '%s' failed for %s (%s); retrying with '%s'.",
                            audio_label,
                            final_output_path.name,
                            summary_line,
                            audio_modes[mode_idx + 1][0],
                        )
                        continue
                    return None, None
                except BaseException:
                    tmp_output.unlink(missing_ok=True)
                    raise
            return None, None

        profiles = _candidate_encoder_profiles(
            gop_size=_resolve_encoder_gop_size(fps_value)
        )
        for filter_name, filter_chain in filter_chains:
            for profile in profiles:
                cmd_prefix = [
                    ffmpeg_bin,
                    "-y",
                    *stream_progress_args,
                    "-i",
                    input_path,
                    "-vf",
                    filter_chain,
                    *profile.args,
                ]
                succeeded_cmd, fatal_error = _execute_attempt(
                    cmd_prefix,
                    filter_label=filter_name,
                    profile_label=profile.name,
                )
                if fatal_error is not None:
                    return None, None, None, fatal_error
                if succeeded_cmd is not None:
                    return succeeded_cmd, profile.name, filter_name, None

        # Last-resort fallback: bypass filtergraph and use plain ffmpeg options.
        if saw_filtergraph_error:
            simple_filter_parts = []
            if (
                crop_x_value is not None
                and crop_y_value is not None
                and crop_width_value is not None
                and crop_height_value is not None
            ):
                simple_filter_parts.append(
                    f"crop={crop_width_value}:{crop_height_value}:{crop_x_value}:{crop_y_value}"
                )
            simple_filter_parts.append(f"fps={fps_value}")
            dims = _compute_even_scaled_dimensions(
                input_path,
                scale_factor_value,
                crop_w=crop_width_value,
                crop_h=crop_height_value,
            )
            if dims is not None:
                simple_filter_parts.append(f"scale={dims[0]}:{dims[1]}")
            for profile in profiles:
                cmd_prefix = [
                    ffmpeg_bin,
                    "-y",
                    *stream_progress_args,
                    "-i",
                    input_path,
                ]
                if simple_filter_parts:
                    cmd_prefix.extend(["-vf", ",".join(simple_filter_parts)])
                cmd_prefix.extend([*profile.args])
                succeeded_cmd, fatal_error = _execute_attempt(
                    cmd_prefix,
                    filter_label="simple_filter_fallback",
                    profile_label=profile.name,
                )
                if fatal_error is not None:
                    return None, None, None, fatal_error
                if succeeded_cmd is not None:
                    return (
                        succeeded_cmd,
                        profile.name,
                        "simple_filter_fallback",
                        None,
                    )

        if not attempts:
            return None, None, None, "No ffmpeg profiles were attempted."

        last_filter, last_profile, last_error = attempts[-1]
        summary = "; ".join(f"{flt}/{name}: {err}" for flt, name, err in attempts)
        return (
            None,
            last_profile,
            last_filter,
            f"All ffmpeg profiles failed ({summary}). Last error: {last_error}",
        )

    _emit_progress(0, "Starting")

    completed_duration_ms = 0
    for index, input_path_obj in enumerate(video_paths, start=1):
        _raise_if_cancelled()
        input_path = str(input_path_obj)
        video_file = input_path_obj.name
        override = _resolve_override(input_path_obj)
        effective_scale_factor = (
            float(override.get("scale_factor", scale_factor_default))
            if override is not None
            else scale_factor_default
        )
        effective_fps_setting = (
            override.get("fps", fps) if override is not None else fps
        )
        effective_apply_denoise = (
            bool(override.get("apply_denoise", apply_denoise))
            if override is not None
            else bool(apply_denoise)
        )
        effective_auto_contrast = (
            bool(override.get("auto_contrast", auto_contrast))
            if override is not None
            else bool(auto_contrast)
        )
        effective_auto_contrast_strength = (
            float(override.get("auto_contrast_strength", auto_contrast_strength))
            if override is not None
            else float(auto_contrast_strength)
        )
        if override is not None and "crop_params" in override:
            raw_crop = override["crop_params"]
            if isinstance(raw_crop, (tuple, list)) and len(raw_crop) == 4:
                effective_crop_params = tuple(raw_crop)
            else:
                effective_crop_params = (None, None, None, None)
        else:
            effective_crop_params = (crop_x, crop_y, crop_width, crop_height)
        crop_x_value = effective_crop_params[0]
        crop_y_value = effective_crop_params[1]
        crop_width_value = effective_crop_params[2]
        crop_height_value = effective_crop_params[3]

        _emit_progress(
            index - 1,
            f"Processing {index}/{total_videos} - {video_file}",
        )

        if not math.isfinite(effective_scale_factor) or effective_scale_factor <= 0:
            logger.warning(
                "Invalid scale_factor=%r for %s. Skipping.",
                effective_scale_factor,
                video_file,
            )
            _emit_progress(index, f"Skipped {index}/{total_videos} - {video_file}")
            continue

        video_fps = (
            float(effective_fps_setting)
            if effective_fps_setting is not None
            else get_video_fps(input_path)
        )
        if (
            video_fps is None
            or not math.isfinite(float(video_fps))
            or float(video_fps) <= 0
        ):
            logger.info(f"Warning: Failed to detect FPS for {video_file}. Skipping.")
            _emit_progress(index, f"Skipped {index}/{total_videos} - {video_file}")
            continue

        output_filename, output_path_obj = _resolve_output_filename(
            input_path_obj,
            output_dir,
            apply_denoise=effective_apply_denoise,
            used_names=used_output_names,
            reserved_input_paths=reserved_input_paths,
        )
        output_path = str(output_path_obj)

        # Build filter chain.
        filter_parts = []
        # Optionally add crop filter if all crop parameters are provided.
        if (
            crop_x_value is not None
            and crop_y_value is not None
            and crop_width_value is not None
            and crop_height_value is not None
        ):
            filter_parts.append(
                f"crop={crop_width_value}:{crop_height_value}:{crop_x_value}:{crop_y_value}"
            )
        # Append the FPS and scaling filters.
        filter_parts.append(f"fps={video_fps}")
        # Force even dimensions for broader encoder compatibility.
        dims = _compute_even_scaled_dimensions(
            input_path,
            effective_scale_factor,
            crop_w=crop_width_value,
            crop_h=crop_height_value,
        )
        if dims is not None:
            filter_parts.append(f"scale={dims[0]}:{dims[1]}")
        else:
            filter_parts.append(
                "scale="
                f"trunc(iw*{effective_scale_factor}/2)*2:"
                f"trunc(ih*{effective_scale_factor}/2)*2"
            )
        filter_chain = ",".join(filter_parts)
        filter_chains = _candidate_filter_chains(
            base_filter=filter_chain,
            apply_denoise=bool(effective_apply_denoise),
            auto_contrast=bool(effective_auto_contrast),
            auto_contrast_strength=float(effective_auto_contrast_strength),
        )

        ffmpeg_bin = _resolve_ffmpeg_binary()
        current_video_duration_ms = video_durations_ms[index - 1] or 0
        cmd, profile_name, filter_name, error_text = _run_ffmpeg_with_fallback(
            ffmpeg_bin=ffmpeg_bin,
            input_path=input_path,
            output_path=output_path,
            filter_chains=filter_chains,
            copy_audio=False,
            fps_value=float(video_fps),
            scale_factor_value=float(effective_scale_factor),
            crop_width_value=crop_width_value,
            crop_height_value=crop_height_value,
            crop_x_value=crop_x_value,
            crop_y_value=crop_y_value,
            completed_ms=completed_duration_ms,
            total_ms=total_duration_ms if use_duration_progress else 0,
            progress_prefix=f"Processing {index}/{total_videos} - {video_file}",
            streaming_label=video_file,
        )
        if cmd is not None:
            command_str = " ".join(cmd)
            logger.info(
                (
                    "Compressed and rescaled %s to %s using '%s' with filter mode "
                    "'%s' (denoise=%s, auto_contrast=%s, contrast_strength=%.2f)."
                ),
                video_file,
                output_path,
                profile_name,
                filter_name,
                bool(effective_apply_denoise),
                bool(effective_auto_contrast),
                float(effective_auto_contrast_strength),
            )
            command_log[output_filename] = command_str
        else:
            logger.warning(
                "Failed to compress and rescale %s. %s",
                video_file,
                error_text,
            )
        if use_duration_progress:
            completed_duration_ms += current_video_duration_ms
            _emit_percent_progress(
                completed_duration_ms,
                0,
                f"Processed {index}/{total_videos} - {video_file}",
            )
        _emit_progress(index, f"Processed {index}/{total_videos} - {video_file}")

    if total_videos > 0:
        _raise_if_cancelled()
        _emit_progress(total_videos, "Complete")
    return command_log


def main(args):
    """
    Examples
    Suppose you have some .mkv files in a folder named input_videos,
    and you want to convert them to .mp4 format with a scale factor of 0.5 for resizing.
      Additionally, you want to save the metadata to a CSV file named video_metadata.csv.
      Here's how you would run the script:
    ```python script.py input_videos --output_folder output_videos -
        -output_csv video_metadata.csv --scale_factor 0.5```
    In this command:
    input_videos is the input folder containing the .mkv files.
    --output_folder output_videos specifies the output folder
    where the converted .mp4 files will be saved.
    --output_csv video_metadata.csv specifies the output CSV file path for storing the metadata.
    --scale_factor 0.5 specifies the scale factor for resizing the videos during conversion.

    If you only want to collect metadata without performing the conversion,
    you can add the --collect_only flag:
    ```python script.py input_videos --output_csv video_metadata.csv --collect_only```
    This command will collect metadata for the .mkv files in the input_videos folder and
    save it to video_metadata.csv. No conversion will be performed in this case.

    """
    if args.collect_only:
        metadata = collect_video_metadata(args.input_folder)
        if args.output_csv:
            save_metadata_to_csv(metadata, args.output_csv)
    else:
        compress_and_rescale_video(
            args.input_folder, args.output_folder, args.scale_factor
        )
        if args.output_csv:
            metadata = collect_video_metadata(args.output_folder)
            if not metadata:
                logger.info(
                    "No processed videos were generated in %s; saving input metadata instead.",
                    args.output_folder,
                )
                metadata = collect_video_metadata(args.input_folder)
            save_metadata_to_csv(metadata, args.output_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compress and rescale video files and collect metadata."
    )
    parser.add_argument(
        "input_folder", type=str, help="Input folder path containing video files."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        help="Output folder path for compressed and rescaled video files.",
    )
    parser.add_argument(
        "--output_csv", type=str, help="Output CSV file path for metadata."
    )
    parser.add_argument(
        "--scale_factor",
        type=float,
        default=0.5,
        help="Scale factor for resizing videos.",
    )
    parser.add_argument(
        "--collect_only",
        action="store_true",
        help="Collect metadata only, do not compress and rescale.",
    )

    args = parser.parse_args()
    main(args)
