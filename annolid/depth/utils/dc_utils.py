"""Video I/O helpers for Annolid depth estimation pipelines.

Avoids eager Matplotlib imports so depth utilities work cleanly in lean and
frozen desktop bundles, using OpenCV's built-in Inferno colormap for depth
visualization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np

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
    if max_res > 0 and max(original_height, original_width) > max_res:
        scale = float(max_res) / float(max(original_height, original_width))
        return (
            ensure_even(round(original_height * scale)),
            ensure_even(round(original_width * scale)),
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
    if DECORD_AVAILABLE:
        vid = VideoReader(path_str, ctx=cpu(0))
        original_height, original_width = vid.get_batch([0]).shape[1:3]
        height, width, needs_resize = _target_dimensions(
            original_height, original_width, max_res
        )
        if needs_resize:
            vid = VideoReader(path_str, ctx=cpu(0), width=width, height=height)

        avg_fps = _safe_fps_value(vid.get_avg_fps(), fallback=30.0)
        fps = avg_fps if target_fps <= 0 else float(target_fps)
        stride = max(round(avg_fps / fps) if fps > 0.0 else 1, 1)
        frames_idx = list(range(0, len(vid), stride))
        if process_length >= 0 and process_length < len(frames_idx):
            frames_idx = frames_idx[:process_length]
        if not frames_idx:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8), fps
        frames = vid.get_batch(frames_idx).asnumpy()
        return frames, fps

    cap = cv2.VideoCapture(path_str)
    try:
        fallback_fps = float(target_fps) if target_fps > 0 else 30.0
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
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % stride == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if needs_resize:
                    frame_rgb = cv2.resize(frame_rgb, (width, height))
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


def _colorize_depth_inferno_rgb(depth_u8: np.ndarray) -> np.ndarray:
    """Apply Inferno colormap to a 2D uint8 depth slice and return RGB uint8."""
    colored_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def save_video(
    frames: np.ndarray,
    output_video_path: str | Path,
    fps: float = 10,
    is_depths: bool = False,
    grayscale: bool = False,
) -> None:
    """Encode RGB or depth frames to an MP4 video with finite-value guards."""
    safe_fps = _safe_fps_value(fps, fallback=30.0)
    writer = imageio.get_writer(
        str(output_video_path),
        fps=safe_fps,
        macro_block_size=1,
        codec="libx264",
        ffmpeg_params=["-crf", "18"],
    )
    try:
        if is_depths:
            frames_arr = np.asarray(frames, dtype=np.float32)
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
                writer.append_data(depth_vis)
        else:
            for i in range(frames.shape[0]):
                writer.append_data(frames[i])
    finally:
        writer.close()
