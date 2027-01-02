"""Video I/O helpers for Annolid depth estimation pipelines.

Uses OpenCV's built-in Inferno colormap for depth visualization so depth
utilities work cleanly in lean and frozen desktop bundles.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
import imageio
import numpy as np

from annolid.utils.depth_io import (
    colorize_depth_inferno_rgb as _colorize_depth_inferno_rgb,
    pad_frame_to_even,
)

__all__ = ["DECORD_AVAILABLE", "ensure_even", "read_video_frames", "save_video"]

try:
    from decord import VideoReader, cpu

    DECORD_AVAILABLE = True
except Exception:
    DECORD_AVAILABLE = False


def ensure_even(value: int) -> int:
    """Round an integer dimension up to the nearest even number."""
    ival = int(value)
    return ival if ival % 2 == 0 else ival + 1


def _safe_fps_value(raw_fps: Any, fallback: float = 30.0) -> float:
    try:
        val = float(raw_fps)
    except (TypeError, ValueError):
        return float(fallback)
    if not np.isfinite(val) or val <= 0.0:
        return float(fallback)
    return val


def _target_dimensions(
    original_height: int,
    original_width: int,
    max_res: int,
) -> tuple[int, int, bool]:
    if (
        max_res > 0
        and original_height > 0
        and original_width > 0
        and max(original_height, original_width) > max_res
    ):
        scale = float(max_res) / float(max(original_height, original_width))
        return (
            ensure_even(max(round(original_height * scale), 1)),
            ensure_even(max(round(original_width * scale), 1)),
            True,
        )
    return original_height, original_width, False


def read_video_frames(
    video_path: str | Path,
    process_length: int,
    target_fps: float = -1,
    max_res: int = -1,
) -> tuple[np.ndarray, float]:
    """Read sampled RGB video frames and return ``(frames_uint8, effective_fps)``."""
    path_str = str(video_path)
    fallback_fps = float(target_fps) if target_fps > 0 else 30.0

    if DECORD_AVAILABLE:
        vid = VideoReader(path_str, ctx=cpu(0))
        total = len(vid)
        avg_fps = _safe_fps_value(vid.get_avg_fps(), fallback=fallback_fps)
        fps = avg_fps if target_fps <= 0 else float(target_fps)
        if total == 0:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8), fps

        original_height, original_width = vid.get_batch([0]).shape[1:3]
        height, width, needs_resize = _target_dimensions(
            original_height, original_width, max_res
        )
        if needs_resize:
            vid = VideoReader(path_str, ctx=cpu(0), width=width, height=height)

        stride = max(round(avg_fps / fps) if fps > 0.0 else 1, 1)
        frames_idx = list(range(0, total, stride))
        if process_length >= 0 and process_length < len(frames_idx):
            frames_idx = frames_idx[:process_length]
        if not frames_idx:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8), fps
        frames = vid.get_batch(frames_idx).asnumpy()
        return frames, fps

    cap = cv2.VideoCapture(path_str)
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {path_str}")
        original_fps = _safe_fps_value(cap.get(cv2.CAP_PROP_FPS), fallback=fallback_fps)
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height, width, needs_resize = _target_dimensions(
            original_height, original_width, max_res
        )

        fps = original_fps if target_fps <= 0 else float(target_fps)
        stride = max(round(original_fps / fps) if fps > 0.0 else 1, 1)

        collected: list[np.ndarray] = []
        frame_count = 0
        while cap.isOpened():
            if process_length >= 0 and len(collected) >= process_length:
                break
            if frame_count % stride != 0:
                if not cap.grab():
                    break
                frame_count += 1
                continue
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if needs_resize:
                frame_rgb = cv2.resize(
                    frame_rgb,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
            elif max_res > 0 and max(frame_rgb.shape[:2]) > max_res:
                fh, fw, do_resize = _target_dimensions(
                    frame_rgb.shape[0], frame_rgb.shape[1], max_res
                )
                if do_resize:
                    frame_rgb = cv2.resize(
                        frame_rgb,
                        (fw, fh),
                        interpolation=cv2.INTER_AREA,
                    )
            collected.append(frame_rgb)
            frame_count += 1
    finally:
        cap.release()

    frames = (
        np.stack(collected, axis=0)
        if collected
        else np.zeros((0, 0, 0, 3), dtype=np.uint8)
    )
    return frames, fps


def save_video(
    frames: np.ndarray,
    output_video_path: str | Path,
    fps: float = 10,
    is_depths: bool = False,
    grayscale: bool = False,
) -> None:
    """Atomically encode RGB or depth frames to an MP4 video with finite-value guards."""
    frames_in = np.asarray(frames)
    if frames_in.ndim < 3 or frames_in.shape[0] == 0:
        raise ValueError("Cannot save video from an empty frame sequence.")

    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = _safe_fps_value(fps, fallback=30.0)

    suffix = out_path.suffix or ".mp4"
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=f".tmp{suffix}",
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    tmp_path.unlink(missing_ok=True)

    writer = None
    succeeded = False
    try:
        writer = imageio.get_writer(
            str(tmp_path),
            fps=safe_fps,
            macro_block_size=1,
            codec="libx264",
            ffmpeg_params=["-crf", "18"],
        )
        if is_depths:
            frames_arr = np.asarray(frames_in, dtype=np.float32)
            finite_mask = np.isfinite(frames_arr)
            if np.any(finite_mask):
                finite_vals = frames_arr[finite_mask]
                d_min = float(finite_vals.min())
                d_max = float(finite_vals.max())
            else:
                d_min, d_max = 0.0, 0.0
            denom = d_max - d_min
            for i in range(frames_arr.shape[0]):
                depth = np.nan_to_num(
                    frames_arr[i], nan=d_min, posinf=d_max, neginf=d_min
                )
                if not np.isfinite(denom) or denom <= 1e-12:
                    depth_norm = np.zeros(depth.shape, dtype=np.uint8)
                else:
                    scaled = np.clip((depth - d_min) / denom * 255.0, 0.0, 255.0)
                    depth_norm = scaled.astype(np.uint8)
                depth_vis = (
                    depth_norm if grayscale else _colorize_depth_inferno_rgb(depth_norm)
                )
                writer.append_data(pad_frame_to_even(depth_vis))
        else:
            for i in range(frames_in.shape[0]):
                writer.append_data(pad_frame_to_even(frames_in[i]))
        succeeded = True
    finally:
        if writer is not None:
            writer.close()
        if succeeded and tmp_path.exists():
            if tmp_path.stat().st_size == 0:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to encode video to '{out_path}': encoder wrote 0 bytes."
                )
            os.replace(tmp_path, out_path)
        elif tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
