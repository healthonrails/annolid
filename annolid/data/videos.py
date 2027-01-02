from collections import OrderedDict
import heapq
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
import threading
from typing import Any, Generator, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from annolid.core.media.video import (
    CV2Video,
    get_keyframe_timestamps as _get_keyframe_timestamps,
    get_video_fps as _get_video_fps,
    read_capture_frame_bgr,
)
from annolid.utils.logger import logger
from annolid.utils.video_probe import probe_capture_metadata

_ALLOWED_EXTRACT_IMAGE_FORMATS = frozenset(
    {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}
)
_SUPPORTED_VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".flv",
        ".wmv",
        ".mpg",
        ".mpeg",
        ".m4v",
        ".webm",
    }
)
_LEGACY_EXTRACT_ALGOS = frozenset(
    {"flow", "random", "keyframes", "uniform", "kmeans", "hybrid", "farthest"}
)


def _atomic_imwrite_bgr(out_path: Path, frame: np.ndarray) -> bool:
    """Atomically write an OpenCV BGR image via a sibling temp file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix or ".png"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=f".tmp{suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        ok = bool(cv2.imwrite(str(tmp_path), frame))
        if not ok:
            return False
        os.replace(tmp_path, out_path)
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


def _normalize_image_format(image_format: str) -> str:
    ext = str(image_format or "png").strip().lstrip(".").lower()
    if ext not in _ALLOWED_EXTRACT_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image_format {image_format!r}. "
            f"Expected one of: {', '.join(sorted(_ALLOWED_EXTRACT_IMAGE_FORMATS))}."
        )
    return ext


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise ValueError(f"Unsafe output filename: {filename!r}")
    root = base_dir.expanduser().resolve()
    candidate = (root / filename).resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError(f"Output path escapes target directory: {filename!r}")
    return candidate


get_keyframe_timestamps = _get_keyframe_timestamps
get_video_fps = _get_video_fps


def get_video_files(video_folder):
    """
    Retrieves a deterministically sorted list of video files from the specified folder.

    Parameters:
    video_folder (str or Path): Path to the folder containing video files.

    Returns:
    list: Sorted paths to video files found in the specified folder.

    Supported video formats: .mp4, .avi, .mov, .mkv, .flv, .wmv, .mpg, .mpeg, .m4v, .webm
    """
    folder = Path(video_folder)
    if not folder.is_dir():
        return []
    with os.scandir(folder) as entries:
        video_files = [
            str(entry.path)
            for entry in entries
            if entry.is_file()
            and Path(entry.name).suffix.lower() in _SUPPORTED_VIDEO_EXTENSIONS
        ]
    return sorted(video_files)


def frame_from_video(video, num_frames, *, max_consecutive_failures: int = 32):
    total_failures = 0
    consecutive_failures = 0
    max_consec = max(1, int(max_consecutive_failures))
    for i in range(max(0, int(num_frames))):
        success, frame = video.read()
        if success and frame is not None:
            consecutive_failures = 0
            yield frame
        else:
            total_failures += 1
            consecutive_failures += 1
            if consecutive_failures >= max_consec or total_failures >= 2000:
                break
            video.set(cv2.CAP_PROP_POS_FRAMES, i + 1)
            logger.warning("Cannot read frame %s; skipping.", i)


def test_cmd(cmd, *, timeout: float = 15.0):
    """Test whether an external command can be executed within ``timeout`` seconds."""
    try:
        extra_kwargs: dict[str, object] = {}
        # Suppress console windows on Windows child processes.
        if os.name == "nt":
            extra_kwargs["creationflags"] = 0x08000000

        proc = subprocess.run(
            cmd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            **extra_kwargs,
        )
        if proc.returncode != 0:
            return False, OSError(
                f"Command exited with status {proc.returncode}: {cmd}"
            )
    except Exception as err:
        return False, err
    return True, None


def get_ffmpeg_path():
    """Test and find the correct ffmpeg binary file."""
    ffmpeg_binary = os.getenv("FFMPEG_BINARY", "auto-detect").strip()
    if not ffmpeg_binary or ffmpeg_binary in {"ffmpeg-imageio", "auto-detect", "unset"}:
        try:
            from annolid.core.media.audio import _resolve_ffmpeg_binary

            resolved = _resolve_ffmpeg_binary()
            if resolved:
                return resolved
        except Exception as exc:
            logger.debug("Falling back from _resolve_ffmpeg_binary: %s", exc)
        if test_cmd(["ffmpeg", "-version"])[0]:
            return "ffmpeg"
        if test_cmd(["ffmpeg.exe", "-version"])[0]:
            return "ffmpeg.exe"
        return "unset"
    success, err = test_cmd([ffmpeg_binary, "-version"])
    if not success:
        raise OSError(
            f"{err} - The path specified for the ffmpeg binary might be wrong"
        )
    return ffmpeg_binary


def ffmpeg_extract_subclip(
    filename,
    t1,
    t2,
    targetname=None,
    *,
    timeout: Optional[float] = 600.0,
):
    """
     Makes a new video file playing video file ``filename`` between
        the times ``t1`` and ``t2``.
    Modified from moviepy ffmpeg_tools

    Args:
        filename: Source video file.
        t1: Start time (seconds).
        t2: End time (seconds).
        targetname: Optional output path.
        timeout: Optional timeout (seconds) passed to ffmpeg (default: 600s).
    """
    t1_val = float(t1)
    t2_val = float(t2)
    if not (math.isfinite(t1_val) and math.isfinite(t2_val)):
        raise ValueError(f"t1 ({t1}) and t2 ({t2}) must be finite numbers.")
    if t1_val < 0.0:
        raise ValueError(f"t1 ({t1_val}) must be non-negative.")
    if t2_val <= t1_val:
        raise ValueError(f"t2 ({t2_val}) must be greater than t1 ({t1_val}).")

    src_str = str(filename)
    if src_str.startswith("-"):
        src_str = str(Path(src_str).resolve())

    name, ext = os.path.splitext(src_str)
    if not targetname:
        T1, T2 = (int(1000 * t) for t in (t1_val, t2_val))
        ext_norm = ext if ext.startswith(".") else (f".{ext}" if ext else "")
        targetname = f"{name}SUB{T1}_{T2}{ext_norm}"
    dst_str = str(targetname)
    if dst_str.startswith("-"):
        dst_str = str(Path(dst_str).resolve())

    try:
        src_resolved = Path(src_str).expanduser().resolve()
        dst_resolved = Path(dst_str).expanduser().resolve()
        if src_resolved == dst_resolved:
            raise ValueError("Output subclip path must differ from source video path.")
    except OSError:
        pass

    ffmpeg_binary = get_ffmpeg_path()
    if not ffmpeg_binary or ffmpeg_binary == "unset":
        raise FileNotFoundError(
            "ffmpeg executable was not found. Install ffmpeg or set FFMPEG_BINARY."
        )

    cmd = [
        ffmpeg_binary,
        "-y",
        "-ss",
        f"{t1_val:0.6f}",
        "-i",
        src_str,
        "-t",
        f"{(t2_val - t1_val):0.6f}",
        "-vcodec",
        "copy",
        "-acodec",
        "copy",
        "-strict",
        "-2",
        dst_str,
    ]

    popen_params: dict[str, object] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
    }

    if os.name == "nt":
        popen_params["creationflags"] = 0x08000000

    proc = subprocess.Popen(cmd, **popen_params)
    try:
        try:
            _out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.communicate()
            logger.error(
                "ffmpeg timed out after %s seconds while extracting subclip from %s",
                timeout,
                filename,
            )
            raise TimeoutError(
                f"ffmpeg timed out after {timeout} seconds while processing {filename}"
            ) from exc
        except BaseException:
            proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                pass
            raise

        if proc.returncode:
            raise OSError(err.decode("utf-8", errors="replace"))
    finally:
        if getattr(proc, "stderr", None) is not None:
            proc.stderr.close()


def extract_subclip(video_file, start_time, end_time):
    video_dir = Path(video_file).parent
    out_video_name = Path(video_file).stem + f"_{str(start_time)}_{str(end_time)}.mp4"
    out_video_path = video_dir / out_video_name

    ffmpeg_extract_subclip(
        video_file, start_time, end_time, targetname=str(out_video_path)
    )

    return str(out_video_path)


def key_frames(
    video_file=None,
    out_dir=None,
    ctx=None,
    sub_clip=False,
    start_seconds=None,
    end_seconds=None,
):
    if not video_file:
        raise ValueError("video_file must be provided.")
    if sub_clip and start_seconds is not None and end_seconds is not None:
        video_file = extract_subclip(video_file, start_seconds, end_seconds)

    video_path = Path(video_file).expanduser()
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {video_file}")
        meta = probe_capture_metadata(cap, video_path, cv2_module=cv2)
        fps = float(meta.fps)
        total_frames = int(meta.frame_count)
        keyframe_times = get_keyframe_timestamps(str(video_path))

        extraction_points: List[tuple[str, float]] = []
        if keyframe_times:
            # Use timestamps directly to minimize rounding errors.
            seen_times = set()
            for ts in keyframe_times:
                if not math.isfinite(float(ts)) or float(ts) < 0.0:
                    continue
                rounded = round(float(ts), 6)
                if rounded in seen_times:
                    continue
                seen_times.add(rounded)
                extraction_points.append(("time", float(ts)))
        else:
            # Fallback: sample frames roughly every second based on FPS.
            if total_frames <= 0:
                extraction_points = [("index", 0)]
            else:
                step = max(int(round(fps)) if fps > 0.0 else 1, 1)
                indices = list(range(0, total_frames, step))
                if indices[-1] != total_frames - 1:
                    indices.append(total_frames - 1)
                extraction_points = [("index", idx) for idx in indices]

        video_name = video_path.stem.replace(" ", "_")
        if out_dir is None:
            out_dir = video_path.parent / video_name
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_indices = set()

        for seq_idx, (mode, value) in enumerate(extraction_points):
            if mode == "time":
                cap.set(cv2.CAP_PROP_POS_MSEC, value * 1000.0)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(value))

            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            raw_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            try:
                pos_f = float(raw_pos)
                frame_idx = int(pos_f) - 1 if math.isfinite(pos_f) else -1
            except (TypeError, ValueError, OverflowError):
                frame_idx = -1
            if frame_idx < 0:
                if mode == "index":
                    frame_idx = int(value)
                elif fps > 0.0:
                    frame_idx = int(round(value * fps))
                else:
                    frame_idx = seq_idx

            if frame_idx in saved_indices:
                continue
            saved_indices.add(frame_idx)

            out_frame_file = out_dir / f"{video_name}_{frame_idx:08}.png"
            if not _atomic_imwrite_bgr(out_frame_file, frame):
                logger.warning("Failed to save keyframe preview to %s", out_frame_file)
                continue
            logger.info("Saved keyframe preview to %s", out_frame_file)
    finally:
        cap.release()

    logger.info("Keyframe extraction complete. Frames located at %s", out_dir)
    return out_dir


def download_youtube_video(
    url: str,
    output_dir: str | Path | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Download a YouTube video and return the local file path.

    The download relies on `yt-dlp` and saves the media as an MP4 file.

    Args:
        url: Public YouTube URL.
        output_dir: Optional directory to store the downloaded file. Defaults to
            ``~/annolid_youtube``.
        overwrite: When False, a previously downloaded copy is reused if present.

    Returns:
        Path: The path to the downloaded (or cached) video file.

    Raises:
        ValueError: If the URL is empty.
        RuntimeError: If `yt-dlp` is missing or the download fails.
    """
    clean_url = str(url or "").strip()
    if not clean_url or any(ch in clean_url for ch in ("\r", "\n", "\x00")):
        raise ValueError("YouTube URL must be a valid non-empty single-line URL.")
    from urllib.parse import urlparse

    parsed_url = urlparse(clean_url)
    if parsed_url.scheme.lower() not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"YouTube URL must use http or https scheme: {url!r}")

    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:  # pragma: no cover - defensive path
        raise RuntimeError(
            "The 'yt-dlp' package is required to download YouTube videos."
        ) from exc

    destination_root = (
        (Path(output_dir) if output_dir else Path.home() / "annolid_youtube")
        .expanduser()
        .resolve()
    )
    destination_root.mkdir(parents=True, exist_ok=True)

    def _within_dest(candidate: Path) -> Optional[Path]:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            return None
        if resolved == destination_root or destination_root not in resolved.parents:
            return None
        return resolved

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(destination_root / "%(title)s-%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": overwrite,
        "socket_timeout": 30,
    }

    with YoutubeDL(ydl_opts) as ydl:
        # Extract metadata first to allow cache reuse without re-downloading.
        info = ydl.extract_info(clean_url, download=False)
        if not isinstance(info, dict):
            raise RuntimeError("Failed to fetch YouTube video metadata.")
        expected_output = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
        resolved_expected = _within_dest(expected_output)
        if (
            resolved_expected is not None
            and resolved_expected.is_file()
            and not overwrite
        ):
            return resolved_expected

        process_fn = getattr(ydl, "process_ie_result", None)
        if callable(process_fn):
            download_info = process_fn(info, download=True)
        else:
            download_info = ydl.extract_info(clean_url, download=True)
        if not isinstance(download_info, dict):
            download_info = info

    candidate_paths: List[Path] = []

    requested_downloads = download_info.get("requested_downloads")
    if requested_downloads:
        candidate_paths.extend(
            Path(item["filepath"])
            for item in requested_downloads
            if isinstance(item, dict) and item.get("filepath")
        )

    primary_filepath = download_info.get("filepath")
    if primary_filepath:
        candidate_paths.append(Path(primary_filepath))

    legacy_filename = download_info.get("_filename")
    if legacy_filename:
        candidate_paths.append(Path(legacy_filename))

    candidate_paths.append(expected_output)

    valid_suffixes = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
    for candidate in candidate_paths:
        if not candidate:
            continue
        resolved_cand = _within_dest(candidate)
        if resolved_cand is None:
            continue
        if resolved_cand.is_file():
            if resolved_cand.suffix.lower() in valid_suffixes:
                return resolved_cand
            mp4_candidate = _within_dest(resolved_cand.with_suffix(".mp4"))
            if mp4_candidate is not None and mp4_candidate.is_file():
                return mp4_candidate

    raise RuntimeError("Failed to download YouTube video.")


def video_loader(video_file=None):
    """
    Backward-compatible helper that returns a CV2Video instance.
    """
    if video_file is None:
        return None
    resolved = Path(video_file).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")
    return CV2Video(resolved)


class TiffStackVideo:
    """
    Treat a multi-page TIFF (including 3D microscopy stacks) as a read-only video.

    This loader provides the same interface used by the GUI (`CV2Video`) so
    3D TIFF stacks can be navigated frame-by-frame like a video. It favors
    on-demand reading via PIL and falls back lazily to ``tifffile`` when Pillow
    cannot decode high-bit-depth or multi-page float32/ImageJ stacks.

    Notes:
    - Frames are returned as RGB uint8 arrays for consistent display.
    - If the source is grayscale or higher bit-depth (e.g., uint16, float32),
      it is contrast-normalized to 8-bit using finite pixel values only.
    - FPS is set to 1.0 by default.
    """

    def __init__(self, tiff_path: str | Path, *, fps: float = 1.0):
        self.tiff_path = Path(tiff_path).expanduser().resolve()
        if not self.tiff_path.exists():
            raise FileNotFoundError(f"TIFF file not found: {self.tiff_path}")

        self._lock = threading.RLock()
        self._released = False
        self._pil: Any = None
        self._tiff_file: Any = None
        self._tiff_series_array: Optional[np.ndarray] = None

        # Prefer PIL on-demand paging; fall back lazily to tifffile for
        # float32 / ImageJ / high-bit-depth stacks Pillow cannot identify.
        try:
            self._pil = Image.open(str(self.tiff_path))
        except (OSError, ValueError) as pil_exc:
            self._pil = None
            try:
                import tifffile
            except ImportError:
                raise pil_exc from None
            self._tiff_file = tifffile.TiffFile(str(self.tiff_path))

        try:
            if self._pil is not None:
                try:
                    self.frame_count = max(1, int(getattr(self._pil, "n_frames", 1)))
                except Exception:
                    # Some images do not expose n_frames; treat as single-frame
                    self.frame_count = 1
            else:
                pages = self._tiff_file.pages
                if len(pages) > 1:
                    self.frame_count = len(pages)
                elif len(pages) == 1:
                    p_shape = tuple(getattr(pages[0], "shape", ()) or ())
                    is_single_image_rgb = len(p_shape) == 3 and p_shape[2] in (1, 3, 4)
                    if len(p_shape) >= 3 and not is_single_image_rgb:
                        arr = np.asarray(pages[0].asarray())
                        if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
                            self._tiff_series_array = arr
                        elif arr.ndim > 3:
                            self._tiff_series_array = arr.reshape(
                                (-1, arr.shape[-2], arr.shape[-1])
                            )
                        else:
                            self._tiff_series_array = arr
                        self.frame_count = max(1, int(self._tiff_series_array.shape[0]))
                    else:
                        self.frame_count = 1
                else:
                    raise RuntimeError(f"TIFF file contains no pages: {self.tiff_path}")

            # Cache first frame to establish dimensions
            self.first_frame = self._load_frame_rgb(0)
            self.height, self.width = self.first_frame.shape[:2]
        except Exception:
            self.release()
            raise

        self._last_frame_index: Optional[int] = None
        self.current_frame_timestamp: Optional[float] = None  # milliseconds
        raw_fps = float(fps) if fps is not None else 1.0
        self._fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 1.0

    def __enter__(self) -> "TiffStackVideo":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()

    @staticmethod
    def _normalize_array_to_rgb_u8(raw_arr: np.ndarray) -> np.ndarray:
        """Convert a 2D/3D uint8, uint16, int, or float TIFF page to RGB uint8."""
        arr = np.asarray(raw_arr)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] > 4:
            arr = np.moveaxis(arr, 0, -1)
        if arr.dtype == np.uint8:
            if arr.ndim == 2:
                return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB))
            if arr.ndim == 3:
                if arr.shape[2] == 1:
                    return np.ascontiguousarray(
                        cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
                    )
                if arr.shape[2] >= 3:
                    return np.ascontiguousarray(arr[:, :, :3])
            raise ValueError(f"Unsupported uint8 TIFF frame shape: {arr.shape}")

        if arr.ndim not in (2, 3):
            raise ValueError(f"Unsupported TIFF frame shape: {arr.shape}")
        raw_f32 = arr.astype(np.float32, copy=False)
        if raw_f32.ndim == 3 and raw_f32.shape[2] == 1:
            raw_f32 = raw_f32[:, :, 0]
        elif raw_f32.ndim == 3 and raw_f32.shape[2] > 3:
            raw_f32 = raw_f32[:, :, :3]
        finite_mask = np.isfinite(raw_f32)
        if np.any(finite_mask):
            finite_vals = raw_f32[finite_mask]
            lo = float(finite_vals.min())
            hi = float(finite_vals.max())
        else:
            lo, hi = 0.0, 0.0
        if not finite_mask.all():
            raw_f32 = np.where(finite_mask, raw_f32, lo)
        if hi > lo:
            scaled = np.clip((raw_f32 - lo) / (hi - lo) * 255.0, 0.0, 255.0)
            norm_u8 = np.rint(scaled).astype(np.uint8)
        else:
            fill_val = 255 if hi > 0 else 0
            norm_u8 = np.full(raw_f32.shape, fill_val, dtype=np.uint8)
        if norm_u8.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(norm_u8, cv2.COLOR_GRAY2RGB))
        return np.ascontiguousarray(norm_u8)

    def _load_frame_rgb(self, index: int) -> np.ndarray:
        frame_index = int(index)
        with self._lock:
            if self._released or (
                self._pil is None
                and self._tiff_file is None
                and self._tiff_series_array is None
            ):
                raise RuntimeError(f"TIFF reader has been released: {self.tiff_path}")
            if frame_index < 0 or frame_index >= self.total_frames():
                raise KeyError(f"Frame index out of bounds: {frame_index}")

            if frame_index == 0 and getattr(self, "first_frame", None) is not None:
                return self.first_frame.copy()

            if self._pil is None:
                try:
                    if self._tiff_series_array is not None:
                        raw_arr = self._tiff_series_array[frame_index]
                    else:
                        raw_arr = self._tiff_file.pages[frame_index].asarray()
                    return self._normalize_array_to_rgb_u8(raw_arr)
                except Exception as e:
                    raise KeyError(
                        f"Failed to read TIFF frame {frame_index} via tifffile: {e}"
                    ) from e

            # Seeking is cheap for TIFFs; PIL handles page offsets internally.
            try:
                self._pil.seek(frame_index)
                img = self._pil
            except Exception as e:
                raise KeyError(f"Cannot seek to frame {frame_index}: {e}") from e

            # Convert to display-friendly RGB uint8.
            # Normalize high-bit-depth grayscale/float pages (e.g. 16-bit microscopy
            # TIFFs) instead of letting Pillow clip values > 255 to solid white.
            try:
                raw_arr = np.asarray(img)
                if raw_arr.dtype != np.uint8 and raw_arr.ndim in (2, 3):
                    return self._normalize_array_to_rgb_u8(raw_arr)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                arr = np.array(img, copy=True)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                return np.ascontiguousarray(arr)
            except Exception as e:
                raise KeyError(
                    f"Failed to convert frame {frame_index} to RGB array: {e}"
                ) from e

    def get_first_frame(self) -> np.ndarray:
        with self._lock:
            if self.first_frame is not None:
                return self.first_frame.copy()
            return self.load_frame(0)

    def get_width(self) -> int:
        return self.width

    def get_height(self) -> int:
        return self.height

    def get_fps(self) -> float:
        return self._fps

    def load_frame(self, frame_number: int) -> np.ndarray:
        frame_index = int(frame_number)
        with self._lock:
            frame = self._load_frame_rgb(frame_index)
            self._last_frame_index = frame_index
            # Synthesize timestamp in milliseconds from frame index and fps
            self.current_frame_timestamp = (frame_index / self._fps) * 1000.0
            return frame

    def get_time_stamp(self) -> Optional[float]:
        with self._lock:
            return self.current_frame_timestamp

    def total_frames(self) -> int:
        return int(self.frame_count)

    def get_frames_in_batches(
        self, start_frame: int, end_frame: int, batch_size: int
    ) -> Generator[np.ndarray, None, None]:
        start_idx = int(start_frame)
        end_idx = int(end_frame)
        if start_idx < 0:
            raise ValueError("Start frame must be non-negative.")
        if start_idx >= end_idx:
            raise ValueError("Start frame must be less than end frame.")

        end_idx = min(end_idx, self.total_frames())
        batch_size = max(1, int(batch_size))
        for batch_start in range(start_idx, end_idx, batch_size):
            batch_end = min(batch_start + batch_size, end_idx)
            for frame_number in range(batch_start, batch_end):
                yield self.load_frame(frame_number)

    def get_frames_between(self, start_frame: int, end_frame: int) -> np.ndarray:
        start_idx = int(start_frame)
        end_idx = int(end_frame)
        if start_idx < 0:
            raise ValueError("Start frame must be non-negative.")
        if start_idx >= end_idx:
            raise ValueError("Start frame must be less than end frame.")
        end_idx = min(end_idx, self.total_frames())
        frames: List[np.ndarray] = []
        for frame_number in range(start_idx, end_idx):
            frames.append(self.load_frame(frame_number))
        return np.stack(frames) if frames else np.zeros((0, 0, 0, 0), dtype=np.uint8)

    def release(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._release_locked()
        else:
            self._release_locked()

    def _release_locked(self):
        self._released = True
        self.first_frame = None
        self._last_frame_index = None
        self._tiff_series_array = None
        pil = getattr(self, "_pil", None)
        self._pil = None
        if pil is not None:
            try:
                pil.close()
            except (OSError, RuntimeError, AttributeError, ValueError):
                logger.debug(
                    "Failed to close PIL TIFF handle during release",
                    exc_info=True,
                )
        tf = getattr(self, "_tiff_file", None)
        self._tiff_file = None
        if tf is not None:
            try:
                tf.close()
            except (OSError, RuntimeError, AttributeError, ValueError):
                logger.debug(
                    "Failed to close tifffile handle during release",
                    exc_info=True,
                )

    def __del__(self):
        self.release()


DEFAULT_PDF_PAGE_DPI = 200


class PdfPageStackVideo:
    """Treat a multi-page PDF document as a navigable frame stack for the canvas.

    Provides the same loader interface as ``CV2Video`` and ``TiffStackVideo`` so
    PDF pages can be scrubbed, annotated, and processed with AI models (such as
    ``OCRia-nano-1``) using Annolid's standard canvas, seekbar, and
    ``AnnotationStore`` pipeline.

    PyMuPDF (``pymupdf``) is imported lazily on instantiation so lean GUI installs
    without ``annolid[pdf]`` remain unaffected.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = DEFAULT_PDF_PAGE_DPI,
        fps: float = 1.0,
        max_cached_pages: int = 8,
    ) -> None:
        self.pdf_path = Path(pdf_path).expanduser().resolve()
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        from annolid.core.media.pdf_render import import_pymupdf

        try:
            pymupdf = import_pymupdf(
                required=True,
                error_message=(
                    "PyMuPDF (pymupdf) is required to open PDF documents on the canvas. "
                    'Install it with `pip install "annolid[pdf]"`.'
                ),
            )
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF (pymupdf) is required to open PDF documents on the canvas. "
                'Install it with `pip install "annolid[pdf]"`.'
            ) from exc

        self._lock = threading.RLock()
        self._released = False
        self.dpi = max(72, min(600, int(dpi or DEFAULT_PDF_PAGE_DPI)))
        raw_fps = float(fps) if fps is not None else 1.0
        self._fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 1.0
        self._max_cached_pages = max(1, int(max_cached_pages or 8))
        self._page_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

        doc = pymupdf.open(str(self.pdf_path))
        self._doc = doc
        try:
            if bool(getattr(doc, "needs_pass", False)):
                auth = getattr(doc, "authenticate", None)
                if callable(auth):
                    auth("")
                if bool(getattr(doc, "needs_pass", False)):
                    raise ValueError(
                        f"PDF document is password-protected: {self.pdf_path}"
                    )
            page_count = int(getattr(doc, "page_count", len(doc)))
            if page_count <= 0:
                raise ValueError(f"PDF document contains no pages: {self.pdf_path}")
            self.frame_count = page_count
            self.first_frame = self._render_page_rgb(0)
            self.height, self.width = self.first_frame.shape[:2]
        except Exception:
            self.release()
            raise

        self._last_frame_index: Optional[int] = None
        self.current_frame_timestamp: Optional[float] = None

    def __enter__(self) -> "PdfPageStackVideo":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()

    def _render_page_rgb(self, page_index: int) -> np.ndarray:
        idx = int(page_index)
        with self._lock:
            if self._released or self._doc is None:
                raise RuntimeError(f"PDF reader has been released: {self.pdf_path}")
            if idx < 0 or idx >= self.frame_count:
                raise KeyError(f"PDF page index out of bounds: {idx}")

            cached = self._page_cache.get(idx)
            if cached is not None:
                self._page_cache.move_to_end(idx)
                return cached.copy()

            from annolid.core.media.pdf_render import render_pdf_page_rgb

            page = self._doc.load_page(idx)
            rgb = render_pdf_page_rgb(page, dpi=self.dpi)

            self._page_cache[idx] = rgb
            self._page_cache.move_to_end(idx)
            while len(self._page_cache) > self._max_cached_pages:
                self._page_cache.popitem(last=False)
            return rgb.copy()

    def get_first_frame(self) -> np.ndarray:
        with self._lock:
            if self.first_frame is not None:
                return self.first_frame.copy()
            return self.load_frame(0)

    def get_width(self) -> int:
        return self.width

    def get_height(self) -> int:
        return self.height

    def get_fps(self) -> float:
        return self._fps

    def load_frame(self, frame_number: int) -> np.ndarray:
        idx = int(frame_number)
        with self._lock:
            frame = self._render_page_rgb(idx)
            self._last_frame_index = idx
            self.current_frame_timestamp = (idx / self._fps) * 1000.0
            return frame

    def get_time_stamp(self) -> Optional[float]:
        with self._lock:
            return self.current_frame_timestamp

    def total_frames(self) -> int:
        return int(self.frame_count)

    def get_frames_in_batches(
        self, start_frame: int, end_frame: int, batch_size: int
    ) -> Generator[np.ndarray, None, None]:
        start_idx = int(start_frame)
        end_idx = int(end_frame)
        if start_idx < 0:
            raise ValueError("Start frame must be non-negative.")
        if start_idx >= end_idx:
            raise ValueError("Start frame must be less than end frame.")
        end_idx = min(end_idx, self.total_frames())
        batch_size = max(1, int(batch_size))
        for batch_start in range(start_idx, end_idx, batch_size):
            batch_end = min(batch_start + batch_size, end_idx)
            for idx in range(batch_start, batch_end):
                yield self.load_frame(idx)

    def get_frames_between(self, start_frame: int, end_frame: int) -> np.ndarray:
        start_idx = int(start_frame)
        end_idx = int(end_frame)
        if start_idx < 0:
            raise ValueError("Start frame must be non-negative.")
        if start_idx >= end_idx:
            raise ValueError("Start frame must be less than end frame.")
        end_idx = min(end_idx, self.total_frames())
        frames = [self.load_frame(idx) for idx in range(start_idx, end_idx)]
        if not frames:
            return np.zeros((0, 0, 0, 0), dtype=np.uint8)
        return np.stack(frames)

    def release(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._release_locked()
        else:
            self._release_locked()

    def _release_locked(self) -> None:
        self._released = True
        self.first_frame = None
        self._last_frame_index = None
        if hasattr(self, "_page_cache"):
            self._page_cache.clear()
        doc = getattr(self, "_doc", None)
        self._doc = None
        if doc is not None:
            try:
                doc.close()
            except (OSError, RuntimeError, AttributeError, ValueError):
                logger.debug(
                    "Failed to close PDF document during release",
                    exc_info=True,
                )

    def __del__(self):
        self.release()


def extract_frames(
    video_file: Optional[str] = None,
    num_frames: int = 100,
    out_dir=None,
    show_flow: bool = False,
    algo: str = "flow",
    keep_first_frame: bool = False,
    sub_clip: bool = False,
    start_seconds=None,
    end_seconds=None,
    prediction: bool = True,
    *,
    seed: Optional[int] = None,
):
    """
    Extract frames from the given video file.
    This function saves the wanted number of frames based on
    optical flow by default.
    Or you can save all the frames by providing `num_frames` = -1.

    """
    if not video_file or str(video_file) == "None":
        logger.error("No video_file provided to extract_frames.")
        return
    if algo not in _LEGACY_EXTRACT_ALGOS:
        raise ValueError(
            f"Unsupported frame extraction algo {algo!r}. "
            f"Expected one of: {', '.join(sorted(_LEGACY_EXTRACT_ALGOS))}."
        )

    uses_direct_smart = algo in ("uniform", "kmeans", "hybrid", "farthest") or (
        algo == "flow" and not show_flow and not prediction
    )
    if (
        not uses_direct_smart
        and sub_clip
        and start_seconds is not None
        and end_seconds is not None
    ):
        video_file = extract_subclip(video_file, start_seconds, end_seconds)

    video_name = os.path.splitext(os.path.basename(video_file))[0]
    video_name = video_name.replace(" ", "_")
    if out_dir is None:
        out_dir = os.path.splitext(video_file)[0]
    else:
        out_dir = os.path.join(out_dir, video_name)

    if (
        uses_direct_smart
        and sub_clip
        and start_seconds is not None
        and end_seconds is not None
    ):
        out_dir = f"{out_dir}_{start_seconds}_{end_seconds}"

    # add extracting methods to folder name
    out_dir = f"{out_dir}_{algo}"

    if algo == "keyframes":
        os.makedirs(out_dir, exist_ok=True)
        out_dir = key_frames(
            video_file,
            out_dir,
            sub_clip=False,
        )
        yield 100, f"Done. Frames located at {out_dir}."
        return

    if algo in ("uniform", "kmeans", "hybrid", "farthest"):
        from annolid.data.frame_sampling import extract_frames_smart

        progress_events: List[tuple[float, str]] = []
        yield (
            10,
            f"Selecting {num_frames} frames with {algo}...",
        )
        res = extract_frames_smart(
            video_file,
            output_dir=out_dir,
            algo=algo,
            num_frames=num_frames,
            start_seconds=start_seconds if sub_clip else None,
            end_seconds=end_seconds if sub_clip else None,
            progress_callback=lambda pct, msg: progress_events.append((pct, msg)),
        )
        for pct, msg in progress_events:
            yield pct, msg
        yield 100, f"Done. Extracted {len(res.saved_paths)} frames to {res.output_dir}"
        return

    if algo == "flow" and not show_flow and not prediction:
        from annolid.data.frame_sampling import extract_frames_smart

        progress_events = []
        yield 10, f"Selecting {num_frames} motion-peak frames (optical flow)..."
        res = extract_frames_smart(
            video_file,
            output_dir=out_dir,
            algo="flow",
            num_frames=num_frames,
            start_seconds=start_seconds if sub_clip else None,
            end_seconds=end_seconds if sub_clip else None,
            progress_callback=lambda pct, msg: progress_events.append((pct, msg)),
        )
        for pct, msg in progress_events:
            yield pct, msg
        yield 100, f"Done. Extracted {len(res.saved_paths)} frames to {res.output_dir}"
        return

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        cap.release()
        logger.error("Unable to open video file %s.", video_file)
        return
    flow_window_opened = False
    try:
        meta = probe_capture_metadata(cap, video_file, cv2_module=cv2)
        n_frames = int(meta.frame_count)
        if num_frames < -1:
            logger.error("Invalid num_frames=%s for %s.", num_frames, video_file)
            return
        if num_frames == 0:
            yield 100, f"Done. Frames located at {out_dir}"
            return
        if n_frames > 0 and num_frames > n_frames:
            logger.warning(
                "Requested num_frames=%s exceeds video frame count (%s); clamping.",
                num_frames,
                n_frames,
            )
            num_frames = n_frames

        os.makedirs(out_dir, exist_ok=True)
        current_frame_number = 0
        subtractor = cv2.createBackgroundSubtractorMOG2()
        keeped_frames = []
        heap_seq = 0
        rng = random.Random(seed) if seed is not None else random

        ret, old_frame = cap.read()
        if not ret or old_frame is None:
            logger.error("Unable to read initial frame from %s.", video_file)
            return

        if keep_first_frame or num_frames == -1:
            # save the first frame
            out_frame_file = (
                f"{out_dir}{os.sep}{video_name}_{current_frame_number:08}.png"
            )
            cv2.imwrite(out_frame_file, old_frame)

        if num_frames == 1 and keep_first_frame:
            logger.info("Please check your first frame here %s", out_dir)
            yield 100, f"Done. Frames located at {out_dir}"
            return
        if num_frames >= 2 and keep_first_frame:
            # Reserve 1 slot for the already-saved first frame.
            num_frames -= 1

        old_mask = (
            (subtractor.apply(old_frame) > 127).astype(np.uint8) * 255
            if (algo == "flow" and num_frames != -1)
            else None
        )

        flow_fn = None
        hsv_fn = None
        if algo == "flow" and num_frames != -1:
            from annolid.motion.optical_flow import (
                compute_optical_flow_field as flow_fn,
                flow_polar_to_hsv_bgr as hsv_fn,
            )

        # keeped frame index
        ki = 0
        if algo == "random" and num_frames > 0 and not keep_first_frame:
            keeped_frames.append((ki, heap_seq, current_frame_number, old_frame))
            heap_seq += 1
            ki = 1

        frame_seq = 1
        while ret:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_number = frame_seq
            frame_seq += 1

            progress_percent = ((frame_number + 1) / max(n_frames, 1)) * 100

            if num_frames == -1:
                out_frame_file = f"{out_dir}{os.sep}{video_name}_{frame_number:08}.png"
                cv2.imwrite(out_frame_file, frame)
                logger.info("Saved frame %s to %s", frame_number, out_frame_file)
                continue
            if algo == "random" and num_frames != -1:
                if len(keeped_frames) < num_frames:
                    keeped_frames.append((ki, heap_seq, frame_number, frame))
                else:
                    j = rng.randrange(ki + 1)
                    if j < num_frames:
                        keeped_frames[j] = (j, heap_seq, frame_number, frame)
                heap_seq += 1
                ki += 1
                yield progress_percent, f"Processed {ki} frames."
                continue
            if algo == "flow" and num_frames != -1 and flow_fn is not None:
                raw_mask = subtractor.apply(frame)
                # Exclude MOG2 shadow pixels (value 127) so shadows don't inject spurious edges.
                mask = (raw_mask > 127).astype(np.uint8) * 255
                if old_mask is None:
                    old_mask = mask

                out_frame = cv2.bitwise_and(frame, frame, mask=mask)
                old_out_frame = cv2.bitwise_and(old_frame, old_frame, mask=old_mask)
                try:
                    flow = flow_fn(
                        old_out_frame,
                        out_frame,
                        prefer_cuda=False,
                        use_umat=False,
                        farneback_pyr_scale=0.5,
                        farneback_levels=3,
                        farneback_winsize=15,
                        farneback_iterations=3,
                        farneback_poly_n=5,
                        farneback_poly_sigma=1.2,
                    )

                    if show_flow and hsv_fn is not None:
                        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        rgb = hsv_fn(mag, ang, angle_in_degrees=False)
                    else:
                        mag = np.hypot(flow[..., 0], flow[..., 1])

                    finite_mag = mag[np.isfinite(mag)]
                    q_score = (
                        int(round(float(np.sum(finite_mag, dtype=np.float64))))
                        if finite_mag.size > 0
                        else 0
                    )
                    progress_msg = f"processing frame {frame_number}, the diff to prev frame is {q_score}."

                    heap_entry = (q_score, heap_seq, frame_number, frame)
                    heap_seq += 1
                    if num_frames > 0:
                        if len(keeped_frames) < num_frames:
                            heapq.heappush(keeped_frames, heap_entry)
                        else:
                            heapq.heappushpop(keeped_frames, heap_entry)

                    if show_flow:
                        cv2.imshow("Frame", rgb)
                        flow_window_opened = True
                    yield progress_percent, progress_msg
                except Exception as exc:
                    logger.warning(
                        "Skipping current frame during optical flow computation: %s",
                        exc,
                    )

                old_frame = frame
                old_mask = mask
            if show_flow:
                key = cv2.waitKey(1)
                if key == 27:
                    break

        if not keeped_frames and num_frames > 0 and not keep_first_frame:
            keeped_frames.append((0, heap_seq, current_frame_number, old_frame))

        for kf in keeped_frames:
            s, _seq, f, p = kf
            out_img = f"{out_dir}{os.sep}{video_name}_{f:08}_{s}.png"
            cv2.imwrite(out_img, p)
            # default mask rcnn prediction if select less than 5 frames
            if prediction and num_frames <= 5:
                try:
                    from annolid.segmentation.maskrcnn import (
                        inference as _maskrcnn_inference,
                    )

                    _maskrcnn_inference.predict_mask_to_labelme(out_img, 0.7)
                except Exception as exc:
                    logger.error(
                        "Auto mask prediction requires PyTorch + torchvision "
                        "(install with `pip install 'annolid[ml]'`; error: %s)",
                        exc,
                    )
    finally:
        cap.release()
        if flow_window_opened:
            try:
                cv2.destroyWindow("Frame")
            except cv2.error:
                pass
    yield 100, f"Done. Frames located at {out_dir}"


def track(video_file=None, name=None, weights=None):
    raise NotImplementedError("Tracking via built-in YOLO models has been removed.")


def extract_video_metadata(cap):
    """Extract sanitized video metadata from an open OpenCV VideoCapture."""
    meta = probe_capture_metadata(cap, "", cv2_module=cv2)
    meta_data = {
        "frame_width": float(meta.width),
        "frame_height": float(meta.height),
        "fps": float(meta.fps),
        "format": cap.get(cv2.CAP_PROP_FORMAT),
        "frame_count": float(meta.frame_count),
        "fourcc": cap.get(cv2.CAP_PROP_FOURCC),
        "mode": cap.get(cv2.CAP_PROP_MODE),
    }
    return meta_data


def extract_frames_from_video(
    video_path: str,
    output_folder: Optional[str] = None,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    num_frames: int = 5,
    image_format: str = "png",
    name_pattern: Optional[str] = None,
) -> List[str]:
    """Extract specific frames (or evenly sampled ones) from a single video.

    Args:
        video_path: Path to the video file.
        output_folder: Directory to store the extracted frames. If omitted, a
            folder named after the video will be created beside the source file.
        frame_indices: Explicit frame indices to extract. If provided, they take
            precedence over the ``num_frames`` sampling logic.
        num_frames: Number of evenly sampled frames when ``frame_indices`` is
            not supplied. Defaults to 5.
        image_format: Image format/extension (e.g., ``"png"``).

    Returns:
        List[str]: Paths to the extracted frame images (may be empty).
    """

    video_path_obj = Path(video_path).expanduser()
    if not video_path_obj.exists():
        raise FileNotFoundError(f"Video file not found: {video_path_obj}")
    ext = _normalize_image_format(image_format)

    out_dir = (
        Path(output_folder).expanduser()
        if output_folder is not None
        else video_path_obj.with_suffix("")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path_obj))
    saved_paths: List[str] = []
    try:
        if not cap or not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path_obj}")
        meta = probe_capture_metadata(cap, video_path_obj, cv2_module=cv2)
        frame_count = int(meta.frame_count)
        if frame_count <= 0:
            return []

        if frame_indices is not None:
            indices = sorted(
                {int(idx) for idx in frame_indices if 0 <= int(idx) < frame_count}
            )
        else:
            n_req = int(num_frames)
            if n_req == 0:
                return []
            if n_req < -1:
                raise ValueError(f"num_frames must be >= -1, got {num_frames}.")
            if n_req == -1:
                indices = list(range(frame_count))
            elif n_req == 1:
                indices = [frame_count // 2]
            else:
                n_take = min(n_req, frame_count)
                indices = (
                    [
                        int(round(i * (frame_count - 1) / (n_take - 1)))
                        for i in range(n_take)
                    ]
                    if frame_count > 1
                    else [0]
                )

        next_expected: Optional[int] = 0
        grab_skip_disabled = False
        max_grab_skip = CV2Video._MAX_FORWARD_GRAB_SKIP
        for idx in indices:
            ret, frame, next_expected, grab_skip_disabled = read_capture_frame_bgr(
                cap,
                idx,
                expected_next=next_expected,
                max_forward_grab_skip=max_grab_skip,
                grab_skip_disabled=grab_skip_disabled,
            )
            if not ret or frame is None:
                continue
            if name_pattern:
                try:
                    filename = name_pattern.format(
                        video_stem=video_path_obj.stem, frame=idx
                    )
                except Exception:
                    filename = f"{video_path_obj.stem}_{idx:09d}.{ext}"
            else:
                filename = f"{video_path_obj.stem}_frame{idx:09d}.{ext}"
            out_path = _safe_child_path(out_dir, filename)
            if _atomic_imwrite_bgr(out_path, frame):
                saved_paths.append(str(out_path))
    finally:
        cap.release()
    return saved_paths


def extract_frames_from_videos(input_folder, output_folder=None, num_frames=5):
    """
    Extract specified number of frames from each video in the folder and save as PNG files.

    Args:
        input_folder (str): Path to the folder containing video files.
        output_folder (str): Path to the folder to save extracted frames. Defaults to './extracted_frames'.
        num_frames (int): Number of frames to extract. Defaults to 5.
    """
    in_dir = Path(input_folder).expanduser()
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input video folder not found: {in_dir}")

    out_dir = (
        Path(output_folder).expanduser()
        if output_folder is not None
        else Path.cwd() / "extracted_frames"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    video_files = get_video_files(in_dir)
    stem_counts: dict[str, int] = {}
    for vp in video_files:
        stem = Path(vp).stem
        stem_counts[stem] = stem_counts.get(stem, 0) + 1

    for video_path in video_files:
        vp = Path(video_path)
        name_pattern = None
        if stem_counts.get(vp.stem, 0) > 1:
            ext_tag = vp.suffix.lstrip(".").lower() or "vid"
            name_pattern = f"{{video_stem}}_{ext_tag}_frame{{frame:09d}}.png"
        try:
            extract_frames_from_video(
                str(vp),
                str(out_dir),
                num_frames=num_frames,
                name_pattern=name_pattern,
            )
        except Exception as exc:
            logger.warning("Skipping %s: %s", vp.name, exc)
