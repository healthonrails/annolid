from __future__ import annotations

import base64
import bisect
import math
import os
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generator, List, Optional, Sequence

import cv2
import numpy as np

from annolid.utils.logger import logger

DEFAULT_SUBPROCESS_TIMEOUT = 10.0


@dataclass(frozen=True)
class SegmentFrameGridResult:
    """Model-ready frame grid plus source-frame metadata."""

    image: np.ndarray
    frame_indices: list[int]
    timestamps_sec: list[float | None]
    start_frame: int
    end_frame: int
    fps: float
    total_frames: int
    rows: int
    columns: int
    tile_width: int
    tile_height: int

    def metadata(self) -> dict[str, object]:
        return {
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "fps": float(self.fps),
            "total_frames": int(self.total_frames),
            "rows": int(self.rows),
            "columns": int(self.columns),
            "tile_width": int(self.tile_width),
            "tile_height": int(self.tile_height),
            "frames": [
                {
                    "tile_index": int(idx),
                    "frame_index": int(frame_index),
                    "timestamp_sec": timestamp,
                }
                for idx, (frame_index, timestamp) in enumerate(
                    zip(self.frame_indices, self.timestamps_sec)
                )
            ],
        }


def get_video_fps(
    video_path: str, *, timeout: float = DEFAULT_SUBPROCESS_TIMEOUT
) -> float | None:
    """Return FPS using ffprobe when available, falling back to OpenCV."""
    try:
        from annolid.core.media.audio import _resolve_ffprobe_binary

        ffprobe_bin = _resolve_ffprobe_binary() or "ffprobe"
    except Exception:
        ffprobe_bin = "ffprobe"
    safe_video_path = str(Path(video_path).expanduser().resolve())
    try:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            safe_video_path,
        ]
        run_kwargs: dict[str, object] = {
            "capture_output": True,
            "text": True,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = 0x08000000
        result = subprocess.run(cmd, timeout=timeout, check=False, **run_kwargs)
        if result.returncode == 0:
            rate_str = result.stdout.strip()
            parsed_fps: float | None = None
            if "/" in rate_str:
                num, denom = map(int, rate_str.split("/", 1))
                if denom != 0:
                    parsed_fps = num / denom
            else:
                try:
                    parsed_fps = float(rate_str)
                except ValueError:
                    parsed_fps = None
            if (
                parsed_fps is not None
                and math.isfinite(parsed_fps)
                and parsed_fps > 0.0
            ):
                return round(parsed_fps, 2)
        else:
            logger.warning(
                "ffprobe returned a non-zero exit code while reading FPS for %s: %s",
                video_path,
                result.stderr.strip(),
            )
    except subprocess.TimeoutExpired:
        logger.warning(
            "ffprobe timed out after %.1fs while reading FPS for %s; falling back to OpenCV.",
            timeout,
            video_path,
        )
    except FileNotFoundError:
        # ffprobe is optional
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("[get_video_fps] ffprobe failed for %s: %s", video_path, exc)

    from annolid.utils.video_probe import open_video_capture, probe_capture_metadata

    try:
        with open_video_capture(
            video_path, raise_on_error=False, cv2_module=cv2
        ) as cap:
            if cap is not None:
                meta = probe_capture_metadata(cap, video_path, cv2_module=cv2)
                if meta.fps > 0.0:
                    return round(float(meta.fps), 2)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[get_video_fps] OpenCV fallback failed for %s: %s", video_path, exc
        )

    return None


def get_keyframe_timestamps(
    video_path: str,
    *,
    timeout: float = DEFAULT_SUBPROCESS_TIMEOUT,
) -> List[float]:
    """Return keyframe timestamps (seconds) via ffprobe; empty list when unavailable."""
    try:
        from annolid.core.media.audio import _resolve_ffprobe_binary

        ffprobe_bin = _resolve_ffprobe_binary() or "ffprobe"
    except Exception:
        ffprobe_bin = "ffprobe"
    safe_video_path = str(Path(video_path).expanduser().resolve())
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time,pts_time,pkt_pts_time",
        "-of",
        "csv=p=0",
        safe_video_path,
    ]
    run_kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = 0x08000000

    try:
        result = subprocess.run(cmd, timeout=timeout, check=False, **run_kwargs)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

    if result.returncode != 0:
        logger.warning(
            "ffprobe returned a non-zero exit code while reading keyframes for %s: %s",
            video_path,
            result.stderr.strip(),
        )
        return []

    timestamps: List[float] = []
    for line in result.stdout.splitlines():
        value = line.strip()
        if not value:
            continue
        ts: float | None = None
        for token in value.split(","):
            tok = token.strip()
            if not tok or tok.upper() == "N/A":
                continue
            try:
                cand = float(tok)
            except ValueError:
                continue
            if math.isfinite(cand) and cand >= 0.0:
                ts = cand
                break
        if ts is not None:
            timestamps.append(ts)
    return timestamps


def clamp_frame_index(index: int, total_frames: int) -> int:
    """Clamp a frame index to the valid inclusive frame range."""
    if total_frames <= 0:
        return 0
    return max(0, min(int(index), int(total_frames) - 1))


def compute_playback_interval_ms(
    fps: float | None,
    speed: float = 1.0,
    *,
    min_ms: int = 5,
    default_ms: int = 20,
) -> int:
    """Compute a bounded QTimer interval (ms) for playback at `fps * speed`."""
    try:
        speed_val = float(speed)
    except (TypeError, ValueError):
        speed_val = 1.0
    if not math.isfinite(speed_val) or speed_val <= 0.0:
        speed_val = 1.0
    speed_val = max(0.05, min(16.0, speed_val))

    try:
        fps_val = float(fps) if fps is not None else 0.0
    except (TypeError, ValueError):
        fps_val = 0.0
    if math.isfinite(fps_val) and fps_val > 0.0:
        return max(int(min_ms), int(round(1000.0 / (fps_val * speed_val))))
    return max(int(min_ms), int(round(float(default_ms) / speed_val)))


class PlaybackClock:
    """Monotonic wall-clock and optional container-PTS pacer for GUI playback.

    Eliminates cumulative A/V drift caused by integer-millisecond QTimer
    rounding (e.g., 29.97 fps -> 33 ms, 60 fps -> 17 ms), brief decode/UI
    stalls, and variable-frame-rate (VFR) container timestamps.
    """

    def __init__(
        self,
        *,
        time_fn: Callable[[], float] = time.perf_counter,
        audio_elapsed_fn: Optional[Callable[[Optional[int]], Optional[float]]] = None,
    ) -> None:
        self._time_fn = time_fn
        self._audio_elapsed_fn = audio_elapsed_fn
        self._active: bool = False
        self._anchor_frame: int = 0
        self._anchor_wall_s: float = 0.0
        self._fps: float = 0.0
        self._speed: float = 1.0
        self._audio_generation: Optional[int] = None
        self._anchor_pts_ms: Optional[float] = None
        self._last_pts_ms: Optional[float] = None
        self._last_pts_frame: int = 0
        self._pts_frozen_count: int = 0
        self._pts_disabled: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def anchor(
        self,
        frame_index: int,
        *,
        fps: float | None,
        speed: float = 1.0,
        pts_ms: float | None = None,
        now_s: float | None = None,
        audio_generation: Optional[int] = None,
    ) -> None:
        """Anchor the playback clock to `frame_index` at the current wall time."""
        try:
            fps_val = float(fps) if fps is not None else 0.0
        except (TypeError, ValueError):
            fps_val = 0.0
        try:
            speed_val = float(speed)
        except (TypeError, ValueError):
            speed_val = 1.0
        if not math.isfinite(speed_val) or speed_val <= 0.0:
            speed_val = 1.0
        speed_val = max(0.05, min(16.0, speed_val))

        if not math.isfinite(fps_val) or fps_val <= 0.0:
            self.reset()
            return

        valid_pts: Optional[float] = None
        if pts_ms is not None:
            try:
                pts_val = float(pts_ms)
                if math.isfinite(pts_val) and pts_val >= 0.0:
                    valid_pts = pts_val
            except (TypeError, ValueError):
                valid_pts = None

        anchored_frame = max(0, int(frame_index))
        self._active = True
        self._anchor_frame = anchored_frame
        self._anchor_wall_s = float(self._time_fn() if now_s is None else now_s)
        self._fps = fps_val
        self._speed = speed_val
        self._audio_generation = (
            int(audio_generation) if audio_generation is not None else None
        )
        self._anchor_pts_ms = valid_pts
        self._last_pts_ms = valid_pts
        self._last_pts_frame = anchored_frame
        self._pts_frozen_count = 0
        self._pts_disabled = False

    def reset(self) -> None:
        """Disarm the playback clock."""
        self._active = False
        self._audio_generation = None
        self._anchor_pts_ms = None
        self._last_pts_ms = None
        self._pts_frozen_count = 0
        self._pts_disabled = False

    def next_frame(
        self,
        current_frame: int,
        *,
        last_frame: int,
        current_pts_ms: float | None = None,
        now_s: float | None = None,
        audio_elapsed_wall_s: float | None = None,
        max_catchup_frames: Optional[int] = None,
    ) -> Optional[int]:
        """Return the next target frame index, or None if playback is still ahead."""
        cur = max(0, int(current_frame))
        end = max(0, int(last_frame))
        if not self._active or self._fps <= 0.0:
            return min(end, cur + 1)
        if cur >= end:
            return end

        resolved_audio_elapsed: Optional[float] = None
        if audio_elapsed_wall_s is not None:
            try:
                val = float(audio_elapsed_wall_s)
                if math.isfinite(val) and val >= 0.0:
                    resolved_audio_elapsed = val
            except (TypeError, ValueError):
                resolved_audio_elapsed = None
        elif (
            self._audio_elapsed_fn is not None
            and self._audio_generation is not None
            and now_s is None
        ):
            try:
                val = self._audio_elapsed_fn(self._audio_generation)
                if val is not None and math.isfinite(float(val)) and float(val) >= 0.0:
                    resolved_audio_elapsed = float(val)
            except Exception:
                resolved_audio_elapsed = None

        if resolved_audio_elapsed is not None:
            elapsed_wall_s = resolved_audio_elapsed
        else:
            now = float(self._time_fn() if now_s is None else now_s)
            elapsed_wall_s = max(0.0, now - self._anchor_wall_s)
        elapsed_media_s = elapsed_wall_s * self._speed
        frame_dur_s = 1.0 / self._fps

        wall_target = self._anchor_frame + int(
            math.floor(elapsed_media_s * self._fps + 0.5 + 1e-9)
        )
        target = wall_target

        if (
            not self._pts_disabled
            and self._anchor_pts_ms is not None
            and current_pts_ms is not None
        ):
            try:
                pts_val = float(current_pts_ms)
            except (TypeError, ValueError):
                pts_val = float("nan")

            if math.isfinite(pts_val) and pts_val >= self._anchor_pts_ms:
                if self._last_pts_ms is not None and pts_val < self._last_pts_ms - 1.0:
                    self._pts_disabled = True
                else:
                    if cur != self._last_pts_frame:
                        if (
                            self._last_pts_ms is not None
                            and abs(pts_val - self._last_pts_ms) < 1e-6
                        ):
                            self._pts_frozen_count += 1
                            if self._pts_frozen_count >= 3:
                                self._pts_disabled = True
                        else:
                            self._pts_frozen_count = 0
                        self._last_pts_frame = cur
                    self._last_pts_ms = pts_val

                    if not self._pts_disabled:
                        pts_elapsed_s = (pts_val - self._anchor_pts_ms) / 1000.0
                        drift_s = elapsed_media_s - pts_elapsed_s
                        if drift_s < 0.5 * frame_dur_s:
                            return None
                        pts_step = max(
                            1, int(math.floor(drift_s * self._fps + 0.5 + 1e-9))
                        )
                        target = cur + pts_step

        if target <= cur:
            return None

        if max_catchup_frames is not None:
            cap = max(1, int(max_catchup_frames))
            target = min(target, cur + cap)

        return min(end, target)


def resolve_segment_frame_bounds(
    *,
    total_frames: int,
    fps: float,
    start_frame: int | None = None,
    end_frame: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[int, int]:
    """Resolve an inclusive segment frame range from frame or time inputs."""
    max_index = max(0, int(total_frames) - 1)
    if start_frame is not None or end_frame is not None:
        start_idx = int(start_frame or 0)
        if end_frame is None or int(end_frame) < 0:
            end_idx = max_index
        else:
            end_idx = int(end_frame)
    elif start_sec is not None or end_sec is not None:
        raw_fps = float(fps or 0.0)
        effective_fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        s_val = float(start_sec) if start_sec is not None else 0.0
        if not math.isfinite(s_val):
            raise ValueError(f"start_sec must be finite, got {start_sec!r}.")
        e_val = float(end_sec) if end_sec is not None else (max_index / effective_fps)
        if not math.isfinite(e_val):
            raise ValueError(f"end_sec must be finite, got {end_sec!r}.")
        start_idx = int(round(s_val * effective_fps))
        end_idx = int(round(e_val * effective_fps))
    else:
        start_idx, end_idx = 0, max_index

    start_idx = clamp_frame_index(start_idx, max(total_frames, 1))
    end_idx = clamp_frame_index(end_idx, max(total_frames, 1))
    return start_idx, end_idx


def sample_segment_frame_indices(
    *,
    start_frame: int,
    end_frame: int,
    sample_count: int,
) -> list[int]:
    """Return deterministic, unique frame indices across an inclusive segment."""
    start = int(start_frame)
    end = int(end_frame)
    if end < start:
        raise ValueError(
            "Segment end_frame must be greater than or equal to start_frame."
        )
    count = max(1, int(sample_count))
    available = (end - start) + 1
    if count >= available:
        return list(range(start, end + 1))
    if count == 1:
        return [start]

    raw = np.linspace(start, end, num=count)
    selected: list[int] = []
    seen: set[int] = set()
    for value in raw:
        index = int(round(float(value)))
        index = max(start, min(index, end))
        if index in seen:
            continue
        seen.add(index)
        selected.append(index)

    candidate = start
    while len(selected) < count and candidate <= end:
        if candidate not in seen:
            selected.append(candidate)
            seen.add(candidate)
        candidate += 1
    return sorted(selected)


def _resize_frame_to_tile(
    frame_rgb: np.ndarray,
    *,
    tile_width: int,
    tile_height: int,
) -> np.ndarray:
    height, width = frame_rgb.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError("Frame has invalid dimensions.")
    scale = min(float(tile_width) / float(width), float(tile_height) / float(height))
    resized_width = max(1, int(round(float(width) * scale)))
    resized_height = max(1, int(round(float(height) * scale)))
    resized = cv2.resize(
        frame_rgb,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    tile = np.zeros((int(tile_height), int(tile_width), 3), dtype=np.uint8)
    y_offset = (int(tile_height) - resized_height) // 2
    x_offset = (int(tile_width) - resized_width) // 2
    tile[
        y_offset : y_offset + resized_height,
        x_offset : x_offset + resized_width,
    ] = resized
    return tile


def build_frame_grid_image(
    frames_rgb: Sequence[np.ndarray],
    *,
    frame_indices: Sequence[int],
    timestamps_sec: Sequence[float | None] | None = None,
    columns: int | None = None,
    tile_width: int = 224,
    tile_height: int | None = None,
    annotate: bool = True,
    annotation_position: str = "overlay",
) -> tuple[np.ndarray, int, int]:
    """Stack RGB frames into a deterministic tiled RGB grid."""
    if not frames_rgb:
        raise ValueError("At least one frame is required to build a frame grid.")
    tile_w = max(16, int(tile_width))
    annotation_mode = str(annotation_position or "overlay").strip().lower()
    if annotation_mode not in {"overlay", "header"}:
        annotation_mode = "overlay"
    annotation_h = 22 if annotate and annotation_mode == "header" else 0
    if tile_height is None:
        first = frames_rgb[0]
        height, width = first.shape[:2]
        content_h = max(16, int(round(tile_w * (float(height) / float(width)))))
    else:
        content_h = max(16, int(tile_height))
    tile_h = content_h + annotation_h

    tile_count = len(frames_rgb)
    cols = int(columns or math.ceil(math.sqrt(tile_count)))
    cols = max(1, min(cols, tile_count))
    rows = int(math.ceil(float(tile_count) / float(cols)))
    grid = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    timestamps = list(timestamps_sec or [None] * tile_count)

    for idx, frame in enumerate(frames_rgb):
        row = idx // cols
        col = idx % cols
        tile = _resize_frame_to_tile(
            frame,
            tile_width=tile_w,
            tile_height=content_h,
        )
        if annotate:
            if annotation_mode == "header":
                annotated_tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                annotated_tile[annotation_h : annotation_h + content_h, 0:tile_w] = tile
                tile = annotated_tile
            frame_index = int(frame_indices[idx]) if idx < len(frame_indices) else idx
            timestamp = timestamps[idx] if idx < len(timestamps) else None
            label = f"f{frame_index}"
            if timestamp is not None:
                label = f"{label} {float(timestamp):.2f}s"
            if annotation_mode == "overlay":
                cv2.rectangle(
                    tile,
                    (0, 0),
                    (min(tile_w - 1, 150), min(tile_h - 1, 22)),
                    (0, 0, 0),
                    -1,
                )
            cv2.putText(
                tile,
                label,
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        y0 = row * tile_h
        x0 = col * tile_w
        grid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    return grid, rows, cols


def build_segment_frame_grid(
    video_file: str | Path,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    sample_count: int = 8,
    columns: int | None = None,
    tile_width: int = 224,
    tile_height: int | None = None,
    annotate: bool = True,
    annotation_position: str = "overlay",
    video: "CV2Video | None" = None,
) -> SegmentFrameGridResult:
    """Sample a video segment and stack frames into one RGB image grid."""
    owns_video = video is None
    reader = CV2Video(video_file) if owns_video else video
    try:
        total_frames = int(reader.total_frames())
        fps = float(reader.get_fps() or 0.0)
        resolved_start, resolved_end = resolve_segment_frame_bounds(
            total_frames=total_frames,
            fps=fps,
            start_frame=start_frame,
            end_frame=end_frame,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        if resolved_end < resolved_start:
            raise ValueError(
                "Segment end_frame must be greater than or equal to start_frame."
            )
        frame_indices = sample_segment_frame_indices(
            start_frame=resolved_start,
            end_frame=resolved_end,
            sample_count=sample_count,
        )
        frames: list[np.ndarray] = []
        timestamps: list[float | None] = []
        for index in frame_indices:
            frames.append(reader.load_frame(index))
            timestamp = reader.last_timestamp_sec()
            if timestamp is None and fps > 0:
                timestamp = float(index) / float(fps)
            timestamps.append(timestamp)
    finally:
        if owns_video:
            reader.release()

    image, rows, cols = build_frame_grid_image(
        frames,
        frame_indices=frame_indices,
        timestamps_sec=timestamps,
        columns=columns,
        tile_width=tile_width,
        tile_height=tile_height,
        annotate=annotate,
        annotation_position=annotation_position,
    )
    tile_h = int(image.shape[0] // rows)
    tile_w = int(image.shape[1] // cols)
    return SegmentFrameGridResult(
        image=image,
        frame_indices=frame_indices,
        timestamps_sec=timestamps,
        start_frame=resolved_start,
        end_frame=resolved_end,
        fps=fps,
        total_frames=total_frames,
        rows=rows,
        columns=cols,
        tile_width=tile_w,
        tile_height=tile_h,
    )


def save_rgb_image(image: np.ndarray, output_path: str | Path) -> Path:
    """Atomically save an RGB image using OpenCV while preserving caller-visible paths."""
    import tempfile

    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    suffix = out_path.suffix or ".png"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=f".tmp{suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if not cv2.imwrite(str(tmp_path), image_bgr):
            raise RuntimeError(f"Failed to save image: {out_path}")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


def encode_rgb_image_data_uri(
    image: np.ndarray,
    *,
    image_format: str = "png",
) -> str:
    """Encode an RGB image as a data URI for multimodal model requests."""
    ext = "." + str(image_format or "png").strip().lower().lstrip(".")
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("image_format must be one of: png, jpg, jpeg, webp.")
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(ext, image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode frame grid image.")
    mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext.lstrip('.')}"
    data = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


DEFAULT_MAX_FORWARD_GRAB_SKIP = 16
_CANCEL_CHECK_GRAB_STRIDE = 16
_KEYFRAME_STEP_MIN_DELTA = 64
_GRAB_PROGRESS_INTERVAL_SEC = 0.15
_SLOW_SEEK_LOG_THRESHOLD_MS = 500.0
_SPARSE_KEYFRAME_GOP_THRESHOLD = 300
_MP4_CONTAINER_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".3gp"})
_MP4_CONTAINER_BOXES = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"})
_MAX_MP4_BOXES = 4096
_MAX_MP4_STSS_ENTRIES = 2_000_000
_MAX_MP4_STTS_ENTRIES = 1_000_000


class FrameLoadCancelled(Exception):
    """Raised when a long preemptible video frame seek is cancelled cooperatively."""

    def __init__(self, current_frame: Optional[int] = None) -> None:
        super().__init__("Frame load cancelled")
        self.current_frame = current_frame


@dataclass(frozen=True)
class Mp4KeyframeInfo:
    """Lightweight sync-sample (keyframe) metadata parsed from an MP4/MOV header."""

    is_cfr: bool
    sample_count: Optional[int]
    keyframes: Optional[tuple[int, ...]]
    all_keyframes: bool
    max_gop: Optional[int]

    @property
    def keyframe_count(self) -> Optional[int]:
        if self.all_keyframes:
            return self.sample_count
        if self.keyframes is None:
            return None
        return len(self.keyframes)


def inspect_mp4_keyframe_index(video_path: str | Path) -> Optional[Mp4KeyframeInfo]:
    """Parse MP4/MOV ``stss``/``stts``/``stsz`` atoms for keyframe spacing in <1ms.

    Returns ``None`` for non-MP4 containers or malformed/unreadable headers.
    """
    path = Path(video_path)
    if path.suffix.lower() not in _MP4_CONTAINER_SUFFIXES:
        return None
    try:
        with path.open("rb") as fh:
            file_size = int(os.fstat(fh.fileno()).st_size)
            if file_size < 16:
                return None

            boxes_visited = 0

            def _iter_boxes(start: int, end: int):
                nonlocal boxes_visited
                pos = start
                while pos + 8 <= end and boxes_visited < _MAX_MP4_BOXES:
                    fh.seek(pos)
                    hdr = fh.read(8)
                    if len(hdr) < 8:
                        break
                    size, box_type = struct.unpack(">I4s", hdr)
                    hdr_len = 8
                    if size == 1:
                        ext = fh.read(8)
                        if len(ext) < 8:
                            break
                        size = struct.unpack(">Q", ext)[0]
                        hdr_len = 16
                    elif size == 0:
                        size = end - pos
                    if size < hdr_len or pos + size > end:
                        break
                    boxes_visited += 1
                    yield box_type, pos + hdr_len, pos + size
                    pos += size

            def _parse_trak(start: int, end: int) -> Optional[Mp4KeyframeInfo]:
                is_video = False
                sample_count: Optional[int] = None
                stss_span: Optional[tuple[int, int]] = None
                stts_span: Optional[tuple[int, int]] = None
                elst_span: Optional[tuple[int, int]] = None
                stack = [(start, end)]
                while stack and boxes_visited < _MAX_MP4_BOXES:
                    s, e = stack.pop()
                    for btype, bstart, bend in _iter_boxes(s, e):
                        if btype in _MP4_CONTAINER_BOXES:
                            stack.append((bstart, bend))
                        elif btype == b"hdlr":
                            if bend - bstart >= 12:
                                fh.seek(bstart + 8)
                                if fh.read(4) == b"vide":
                                    is_video = True
                        elif btype == b"stsz":
                            if bend - bstart >= 12:
                                fh.seek(bstart + 8)
                                sample_count = int(struct.unpack(">I", fh.read(4))[0])
                        elif btype == b"stss":
                            stss_span = (bstart, bend)
                        elif btype == b"stts":
                            stts_span = (bstart, bend)
                        elif btype == b"elst":
                            elst_span = (bstart, bend)

                if not is_video:
                    return None

                is_cfr = False
                cfr_delta: Optional[int] = None
                if stts_span is not None:
                    ts_start, ts_end = stts_span
                    if ts_end - ts_start >= 8:
                        fh.seek(ts_start + 4)
                        entry_count = int(struct.unpack(">I", fh.read(4))[0])
                        max_entries = min(
                            entry_count,
                            (ts_end - (ts_start + 8)) // 8,
                            _MAX_MP4_STTS_ENTRIES,
                        )
                        if max_entries > 0 and max_entries == entry_count:
                            unique_deltas: set[int] = set()
                            total_stts_samples = 0
                            raw_stts = fh.read(max_entries * 8)
                            for count_i, delta_i in struct.iter_unpack(">II", raw_stts):
                                if count_i <= 0:
                                    continue
                                total_stts_samples += int(count_i)
                                unique_deltas.add(int(delta_i))
                                if len(unique_deltas) > 1:
                                    break
                            if len(unique_deltas) == 1 and total_stts_samples > 0:
                                only_delta = next(iter(unique_deltas))
                                if only_delta > 0:
                                    is_cfr = True
                                    cfr_delta = only_delta
                                    if sample_count is None:
                                        sample_count = total_stts_samples

                # Guard against multi-segment or heavily time-shifted edit lists
                # that offset OpenCV's presentation-time seeks from sample index 0.
                if is_cfr and elst_span is not None and cfr_delta is not None:
                    el_start, el_end = elst_span
                    if el_end - el_start >= 8:
                        fh.seek(el_start)
                        version = fh.read(1)[0]
                        fh.read(3)
                        el_count = int(struct.unpack(">I", fh.read(4))[0])
                        if el_count > 1:
                            is_cfr = False
                        elif el_count == 1:
                            if version == 1 and el_end - el_start >= 28:
                                _seg_dur, media_time = struct.unpack(">Qq", fh.read(16))
                            elif version == 0 and el_end - el_start >= 20:
                                _seg_dur, media_time = struct.unpack(">Ii", fh.read(8))
                            else:
                                media_time = 0
                            if media_time < 0 or media_time > int(cfr_delta) * 10:
                                is_cfr = False

                if stss_span is None:
                    # Per ISO/IEC 14496-12: absent stss means every sample is a keyframe.
                    return Mp4KeyframeInfo(
                        is_cfr=is_cfr,
                        sample_count=sample_count,
                        keyframes=None,
                        all_keyframes=True,
                        max_gop=1,
                    )

                ss_start, ss_end = stss_span
                if ss_end - ss_start < 8:
                    return None
                fh.seek(ss_start + 4)
                entry_count = int(struct.unpack(">I", fh.read(4))[0])
                max_entries = min(
                    entry_count,
                    (ss_end - (ss_start + 8)) // 4,
                    _MAX_MP4_STSS_ENTRIES,
                )
                if entry_count <= 0 or max_entries != entry_count:
                    return None
                raw_stss = fh.read(entry_count * 4)
                keyframes_list: list[int] = []
                prev_val = -1
                for (sample_num,) in struct.iter_unpack(">I", raw_stss):
                    if sample_num < 1:
                        continue
                    idx0 = int(sample_num) - 1
                    if idx0 > prev_val:
                        keyframes_list.append(idx0)
                        prev_val = idx0
                    elif idx0 < prev_val:
                        keyframes_list.append(idx0)
                if len(keyframes_list) > 1 and any(
                    keyframes_list[i] > keyframes_list[i + 1]
                    for i in range(len(keyframes_list) - 1)
                ):
                    keyframes_list = sorted(set(keyframes_list))
                keyframes = tuple(keyframes_list)
                if not keyframes:
                    return None

                max_gop = keyframes[0]
                for i in range(len(keyframes) - 1):
                    gap = keyframes[i + 1] - keyframes[i]
                    if gap > max_gop:
                        max_gop = gap
                if sample_count is not None and sample_count > keyframes[-1]:
                    tail_gap = sample_count - keyframes[-1]
                    if tail_gap > max_gop:
                        max_gop = tail_gap

                return Mp4KeyframeInfo(
                    is_cfr=is_cfr,
                    sample_count=sample_count,
                    keyframes=keyframes,
                    all_keyframes=False,
                    max_gop=int(max_gop),
                )

            for btype, bstart, bend in _iter_boxes(0, file_size):
                if btype == b"moov":
                    for ttype, tstart, tend in _iter_boxes(bstart, bend):
                        if ttype == b"trak":
                            parsed = _parse_trak(tstart, tend)
                            if parsed is not None:
                                return parsed
    except OSError:
        return None
    except Exception:
        logger.debug(
            "Unable to inspect MP4 keyframe metadata for %s.",
            video_path,
            exc_info=True,
        )
        return None
    return None


def _preceding_keyframe(
    keyframe_indices: Sequence[int], target_frame: int
) -> Optional[int]:
    if not keyframe_indices:
        return None
    pos = bisect.bisect_right(keyframe_indices, int(target_frame)) - 1
    if pos < 0:
        return None
    return int(keyframe_indices[pos])


def _default_max_forward_grab_skip() -> int:
    raw = os.environ.get("ANNOLID_MAX_FORWARD_GRAB_SKIP", "").strip()
    if not raw:
        return DEFAULT_MAX_FORWARD_GRAB_SKIP
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_MAX_FORWARD_GRAB_SKIP
    return max(0, min(parsed, 64))


def _read_cap_pos_frames(cap) -> Optional[int]:
    try:
        raw = cap.get(cv2.CAP_PROP_POS_FRAMES)
    except Exception:
        return None
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return int(round(val))


def read_capture_frame_bgr(
    cap,
    frame_index: int,
    *,
    expected_next: Optional[int],
    max_forward_grab_skip: int = DEFAULT_MAX_FORWARD_GRAB_SKIP,
    grab_skip_disabled: bool = False,
    cfr_keyframe_indices: Optional[Sequence[int]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[bool, Optional[np.ndarray], Optional[int], bool]:
    """Read BGR frame at ``frame_index`` with drift-verified forward grab-skip.

    Returns ``(ok, frame_bgr, next_expected_index, grab_skip_disabled)``.
    When ``cap.grab()`` or sequential ``cap.read()`` drifts from OpenCV's
    reported ``CAP_PROP_POS_FRAMES`` (for example on VFR or drop-frame
    containers), automatically falls back to an explicit ``CAP_PROP_POS_FRAMES``
    seek and disables grab-skip for subsequent reads on the same capture.

    When ``cfr_keyframe_indices`` is provided for a strictly constant-frame-rate
    MP4/MOV stream:
    - Forward jumps within the same GOP (``prev_kf <= expected_next <= target``)
      advance with ``cap.grab()`` instead of seeking back to ``prev_kf`` and
      re-decoding from scratch.
    - Long-GOP seeks (>64 frames past ``prev_kf``) jump to ``prev_kf`` and grab
      forward cooperatively so newer slider clicks or shutdown cancel within
      milliseconds instead of blocking inside OpenCV's C++ seek loop.
    """
    target = int(frame_index)
    used_fast_path = False
    cursor_mutated = False
    ok = False
    frame_bgr = None

    def _grab_forward_to(start_pos: int, dest: int) -> tuple[bool, bool]:
        """Advance ``cap`` from ``start_pos`` to ``dest`` via ``cap.grab()``.

        Returns ``(reached_dest, drifted)``. Raises ``FrameLoadCancelled`` if
        ``should_cancel()`` becomes True mid-loop, carrying the current stream
        frame index so the caller preserves decode progress.
        """
        nonlocal cursor_mutated
        delta = dest - start_pos
        if delta <= 0:
            return True, False
        report_progress = (
            progress_callback is not None and delta > _KEYFRAME_STEP_MIN_DELTA
        )
        last_report_ts = time.perf_counter()
        mid_check_done = False
        grabbed = 0
        while grabbed < delta:
            if (
                should_cancel is not None
                and (grabbed % _CANCEL_CHECK_GRAB_STRIDE) == 0
                and should_cancel()
            ):
                raise FrameLoadCancelled(current_frame=start_pos + grabbed)
            cursor_mutated = True
            if not cap.grab():
                return False, False
            grabbed += 1
            if (
                not mid_check_done
                and delta > _KEYFRAME_STEP_MIN_DELTA
                and grabbed == _CANCEL_CHECK_GRAB_STRIDE
            ):
                mid_check_done = True
                pos_mid = _read_cap_pos_frames(cap)
                if pos_mid is not None and pos_mid != start_pos + grabbed:
                    logger.debug(
                        "Detected early frame-index drift during forward grab "
                        "(expected=%d, reported=%d); falling back to explicit seek.",
                        start_pos + grabbed,
                        pos_mid,
                    )
                    return False, True
            if report_progress and (grabbed % _CANCEL_CHECK_GRAB_STRIDE) == 0:
                now = time.perf_counter()
                if (now - last_report_ts) >= _GRAB_PROGRESS_INTERVAL_SEC:
                    last_report_ts = now
                    try:
                        progress_callback(start_pos + grabbed, dest)
                    except (
                        RuntimeError,
                        TypeError,
                        AttributeError,
                        ValueError,
                        OSError,
                    ):
                        logger.debug(
                            "Video grab-skip progress callback failed",
                            exc_info=True,
                        )

        pos_before_read = _read_cap_pos_frames(cap)
        if pos_before_read is not None and pos_before_read != dest:
            logger.debug(
                "Detected frame-index drift after grab-skip (expected=%d, reported=%d); "
                "falling back to explicit seek and disabling grab-skip.",
                dest,
                pos_before_read,
            )
            return False, True
        return True, False

    prev_kf = (
        _preceding_keyframe(cfr_keyframe_indices, target)
        if cfr_keyframe_indices
        else None
    )

    if expected_next is not None:
        cur_next = int(expected_next)
        delta = target - cur_next
        if delta == 0:
            cursor_mutated = True
            ok, frame_bgr = cap.read()
            used_fast_path = True
        elif not grab_skip_disabled and delta >= 1:
            within_small_skip = max_forward_grab_skip > 0 and delta <= int(
                max_forward_grab_skip
            )
            same_gop_forward = prev_kf is not None and prev_kf <= cur_next
            if within_small_skip or same_gop_forward:
                reached, drifted = _grab_forward_to(cur_next, target)
                if drifted:
                    grab_skip_disabled = True
                elif reached:
                    cursor_mutated = True
                    ok, frame_bgr = cap.read()
                    used_fast_path = True

    if used_fast_path and ok and frame_bgr is not None:
        pos_after_read = _read_cap_pos_frames(cap)
        if pos_after_read is not None and pos_after_read != target + 1:
            logger.debug(
                "Detected post-read frame-index drift (expected_next=%d, reported=%d); "
                "re-reading via explicit seek and disabling grab-skip.",
                target + 1,
                pos_after_read,
            )
            grab_skip_disabled = True
            ok = False
            frame_bgr = None

    if (
        (not ok or frame_bgr is None)
        and not grab_skip_disabled
        and prev_kf is not None
        and (target - prev_kf) > _KEYFRAME_STEP_MIN_DELTA
        and (should_cancel is not None or progress_callback is not None)
    ):
        if should_cancel is not None and should_cancel():
            raise FrameLoadCancelled(
                current_frame=None if cursor_mutated else expected_next
            )
        cursor_mutated = True
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_kf)
        pos_at_kf = _read_cap_pos_frames(cap)
        if pos_at_kf is None or pos_at_kf == prev_kf:
            reached, drifted = _grab_forward_to(prev_kf, target)
            if drifted:
                grab_skip_disabled = True
            elif reached:
                cursor_mutated = True
                ok, frame_bgr = cap.read()
                if ok and frame_bgr is not None:
                    pos_after_kf_read = _read_cap_pos_frames(cap)
                    if (
                        pos_after_kf_read is not None
                        and pos_after_kf_read != target + 1
                    ):
                        logger.debug(
                            "Detected post-keyframe-step drift (expected_next=%d, reported=%d); "
                            "falling back to direct seek.",
                            target + 1,
                            pos_after_kf_read,
                        )
                        grab_skip_disabled = True
                        ok = False
                        frame_bgr = None
        else:
            grab_skip_disabled = True

    if not ok or frame_bgr is None:
        if should_cancel is not None and should_cancel():
            raise FrameLoadCancelled(
                current_frame=None if cursor_mutated else expected_next
            )
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return False, None, None, grab_skip_disabled
        pos_after_seek = _read_cap_pos_frames(cap)
        if pos_after_seek is not None and pos_after_seek != target + 1:
            # Backend/container does not advance POS_FRAMES monotonically; force
            # explicit seeks on subsequent calls rather than trusting stream pos.
            return True, frame_bgr, None, True

    return True, frame_bgr, target + 1, grab_skip_disabled


class CV2Video:
    """Thread-safe OpenCV video reader that returns RGB frames."""

    _MAX_FORWARD_GRAB_SKIP = DEFAULT_MAX_FORWARD_GRAB_SKIP

    def __init__(
        self,
        video_file: str | Path,
        use_decord: bool = False,
        *,
        cache_first_frame: bool = False,
        max_forward_grab_skip: Optional[int] = None,
    ):
        _ = use_decord  # kept for backward compatibility with older signature
        self.video_file = Path(video_file).expanduser().resolve()
        if not self.video_file.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_file}")
        self.cap = cv2.VideoCapture(str(self.video_file))
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Unable to open video: {self.video_file}")

        self._lock = threading.RLock()
        self._released = False
        try:
            raw_frame_count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            try:
                fc_f = float(raw_frame_count) if raw_frame_count is not None else 0.0
                parsed_count = int(fc_f) if math.isfinite(fc_f) else 0
            except (TypeError, ValueError, OverflowError):
                parsed_count = 0
            self._frame_count = max(0, parsed_count)
            self.frame_count = int(self._frame_count)
            self._fps: Optional[float] = None
            self.current_frame_timestamp_msec: Optional[float] = None
            self.current_frame_timestamp: Optional[float] = None
            self._last_frame_index: Optional[int] = None
            self._next_frame_index: Optional[int] = 0
            resolved_grab_skip = (
                _default_max_forward_grab_skip()
                if max_forward_grab_skip is None
                else max(0, int(max_forward_grab_skip))
            )
            self._max_forward_grab_skip = resolved_grab_skip
            self._grab_skip_disabled = resolved_grab_skip <= 0
            self._cache_first_frame = bool(cache_first_frame)
            self._first_frame = None
            self._first_frame_timestamp_msec: Optional[float] = None
            raw_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            raw_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            try:
                wf = float(raw_w) if raw_w is not None else 0.0
                width = int(wf) if math.isfinite(wf) else 0
            except (TypeError, ValueError, OverflowError):
                width = 0
            try:
                hf = float(raw_h) if raw_h is not None else 0.0
                height = int(hf) if math.isfinite(hf) else 0
            except (TypeError, ValueError, OverflowError):
                height = 0
            self._width: Optional[int] = width if width > 0 else None
            self._height: Optional[int] = height if height > 0 else None
        except Exception:
            self.cap.release()
            raise
        self._mp4_keyframe_info = inspect_mp4_keyframe_index(self.video_file)
        self._cfr_keyframe_indices: Optional[tuple[int, ...]] = None
        if (
            self._mp4_keyframe_info is not None
            and self._mp4_keyframe_info.is_cfr
            and not self._mp4_keyframe_info.all_keyframes
            and self._mp4_keyframe_info.keyframes
            and (
                self._mp4_keyframe_info.sample_count is None
                or self._frame_count <= 0
                or abs(int(self._mp4_keyframe_info.sample_count) - self._frame_count)
                <= 2
            )
        ):
            self._cfr_keyframe_indices = self._mp4_keyframe_info.keyframes
        self._last_slow_seek_log_ts: float = 0.0
        if (
            self._mp4_keyframe_info is not None
            and self._mp4_keyframe_info.max_gop is not None
            and self._mp4_keyframe_info.max_gop >= _SPARSE_KEYFRAME_GOP_THRESHOLD
        ):
            logger.warning(
                "Video '%s' has sparse keyframes (%s keyframe(s) across %d frames, max GOP=%d); "
                "random seeking requires linear decoding between keyframes. Re-encoding with "
                "regular keyframes (e.g. -g 30) makes slider seeking instant.",
                self.video_file.name,
                self._mp4_keyframe_info.keyframe_count,
                self._frame_count,
                self._mp4_keyframe_info.max_gop,
            )

    def keyframe_seek_stats(self) -> dict[str, object]:
        """Return lightweight container keyframe diagnostics for UI feedback."""
        info = getattr(self, "_mp4_keyframe_info", None)
        if info is None:
            return {
                "keyframe_count": None,
                "max_gop": None,
                "is_cfr": None,
                "is_sparse": False,
            }
        max_gop = info.max_gop
        return {
            "keyframe_count": info.keyframe_count,
            "max_gop": max_gop,
            "is_cfr": bool(info.is_cfr),
            "is_sparse": bool(
                max_gop is not None and int(max_gop) >= _SPARSE_KEYFRAME_GOP_THRESHOLD
            ),
        }

    def __enter__(self) -> "CV2Video":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()

    def total_frames(self) -> int:
        return int(self._frame_count)

    def fps(self) -> float:
        """Backwards-compatible alias for `get_fps()`."""
        return self.get_fps()

    def get_fps(self) -> float:
        with self._lock:
            if self._fps is None:
                if self._released or self.cap is None:
                    self._fps = 0.0
                else:
                    fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    self._fps = fps if (math.isfinite(fps) and fps > 0) else 0.0
            return float(self._fps)

    def _read_bgr_at_index_locked(
        self,
        frame_index: int,
        *,
        max_forward_grab_skip: Optional[int] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        """Position capture to `frame_index` and read BGR frame while holding `_lock`."""
        effective_grab_skip = (
            self._max_forward_grab_skip
            if max_forward_grab_skip is None
            else (
                0
                if self._max_forward_grab_skip <= 0
                else max(0, int(max_forward_grab_skip))
            )
        )
        per_call_grab_disabled = bool(
            self._grab_skip_disabled or effective_grab_skip <= 0
        )
        try:
            ok, frame_bgr, next_expected, grab_disabled = read_capture_frame_bgr(
                self.cap,
                frame_index,
                expected_next=self._next_frame_index,
                max_forward_grab_skip=effective_grab_skip,
                grab_skip_disabled=per_call_grab_disabled,
                cfr_keyframe_indices=getattr(self, "_cfr_keyframe_indices", None),
                should_cancel=should_cancel,
                progress_callback=progress_callback,
            )
        except FrameLoadCancelled as cancelled:
            self._next_frame_index = cancelled.current_frame
            raise
        self._next_frame_index = next_expected
        if not per_call_grab_disabled:
            self._grab_skip_disabled = grab_disabled
        return ok, frame_bgr

    def _resolve_timestamp_msec_locked(self, frame_index: int) -> Optional[float]:
        raw_ts = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        ts_val: Optional[float] = None
        if raw_ts is not None:
            try:
                parsed = float(raw_ts)
                if math.isfinite(parsed) and parsed >= 0.0:
                    ts_val = parsed
            except (TypeError, ValueError):
                ts_val = None
        if frame_index > 0 and (ts_val is None or ts_val <= 0.0):
            fps = self.get_fps()
            if fps > 0.0:
                ts_val = (float(frame_index) / fps) * 1000.0
        return ts_val

    def load_frame(
        self,
        frame_number: int,
        *,
        max_forward_grab_skip: Optional[int] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        frame_index = int(frame_number)
        with self._lock:
            if self._released or self.cap is None:
                raise RuntimeError(f"Video reader has been released: {self.video_file}")
            if frame_index < 0 or frame_index >= self._frame_count:
                raise KeyError(f"Frame index out of bounds: {frame_index}")

            if (
                frame_index == 0
                and self._cache_first_frame
                and self._first_frame is not None
            ):
                self.current_frame_timestamp_msec = self._first_frame_timestamp_msec
                self.current_frame_timestamp = self._first_frame_timestamp_msec
                return self._first_frame.copy()

            decode_started_ts = time.perf_counter()
            ok, frame_bgr = self._read_bgr_at_index_locked(
                frame_index,
                max_forward_grab_skip=max_forward_grab_skip,
                should_cancel=should_cancel,
                progress_callback=progress_callback,
            )
            if not ok or frame_bgr is None:
                self._last_frame_index = None
                self._next_frame_index = None
                raise KeyError(f"Cannot load frame number: {frame_index}")

            self._last_frame_index = frame_index
            ts_val = self._resolve_timestamp_msec_locked(frame_index)
            self.current_frame_timestamp_msec = ts_val
            self.current_frame_timestamp = ts_val

            if frame_bgr.ndim == 2:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
            elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2RGB)
            elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
                frame_rgb = cv2.cvtColor(frame_bgr[:, :, 0], cv2.COLOR_GRAY2RGB)
            else:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            decode_elapsed_ms = (time.perf_counter() - decode_started_ts) * 1000.0
            if decode_elapsed_ms >= _SLOW_SEEK_LOG_THRESHOLD_MS:
                now_ts = time.perf_counter()
                last_log_ts = float(getattr(self, "_last_slow_seek_log_ts", 0.0))
                if (now_ts - last_log_ts) >= 2.0:
                    self._last_slow_seek_log_ts = now_ts
                    video_name = (
                        self.video_file.name
                        if getattr(self, "video_file", None) is not None
                        else "<unknown>"
                    )
                    stats = self.keyframe_seek_stats()
                    if stats.get("is_sparse"):
                        logger.warning(
                            "Slow seek to frame %d took %.1fms for '%s' "
                            "(keyframes=%s, max_gop=%s; re-encode with -g 30 for fast seeking).",
                            frame_index,
                            decode_elapsed_ms,
                            video_name,
                            stats.get("keyframe_count"),
                            stats.get("max_gop"),
                        )
                    else:
                        logger.info(
                            "Slow frame decode for frame %d took %.1fms for '%s'.",
                            frame_index,
                            decode_elapsed_ms,
                            video_name,
                        )
            if self._width is None or self._height is None:
                self._height, self._width = (
                    int(frame_rgb.shape[0]),
                    int(frame_rgb.shape[1]),
                )
            if frame_index == 0 and self._cache_first_frame:
                self._first_frame = frame_rgb.copy()
                self._first_frame_timestamp_msec = ts_val
            return frame_rgb

    def last_timestamp_sec(self) -> Optional[float]:
        with self._lock:
            if self.current_frame_timestamp_msec is None:
                return None
            ts = float(self.current_frame_timestamp_msec) / 1000.0
            return ts if ts >= 0 else None

    def release(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._release_locked()
        else:
            self._release_locked()

    def _release_locked(self) -> None:
        self._released = True
        self._first_frame = None
        self._first_frame_timestamp_msec = None
        self._last_frame_index = None
        self._next_frame_index = None
        try:
            cap = getattr(self, "cap", None)
            if cap is not None and cap.isOpened():
                cap.release()
        except (cv2.error, OSError, RuntimeError, AttributeError):
            logger.debug(
                "Failed to release OpenCV capture during CV2Video teardown",
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Backwards-compatible helpers
    # ------------------------------------------------------------------

    def get_first_frame(self):
        with self._lock:
            if self._cache_first_frame:
                if self._first_frame is None:
                    self._first_frame = self.load_frame(0)
                return self._first_frame.copy()
            return self.load_frame(0)

    def get_width(self) -> int:
        with self._lock:
            if self._width is None:
                frame = self.get_first_frame()
                self._width = int(frame.shape[1])
            return int(self._width)

    def get_height(self) -> int:
        with self._lock:
            if self._height is None:
                frame = self.get_first_frame()
                self._height = int(frame.shape[0])
            return int(self._height)

    def get_time_stamp(self) -> Optional[float]:
        with self._lock:
            return self.current_frame_timestamp_msec

    def get_frames_in_batches(
        self, start_frame: int, end_frame: int, batch_size: int
    ) -> Generator[np.ndarray, None, None]:
        start_idx = int(start_frame)
        end_idx = int(end_frame)
        if start_idx < 0:
            raise ValueError("Start frame must be non-negative.")
        if start_idx >= end_idx:
            raise ValueError("Start frame must be less than end frame.")
        total_frames = self.total_frames()
        end_idx = min(end_idx, int(total_frames))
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
        total_frames = self.total_frames()
        end_idx = min(end_idx, int(total_frames))
        frames: List[np.ndarray] = []
        for frame_number in range(start_idx, end_idx):
            frame = self.load_frame(frame_number)
            if frame is not None:
                frames.append(frame)
        return np.stack(frames) if frames else np.zeros((0, 0, 0, 0), dtype=np.uint8)

    def __del__(self) -> None:
        self.release()
