"""Annolid-native point-track video visualizer.

Replaces the copied CoTracker visualization helper with a fast, lean
OpenCV/NumPy implementation shared across all point-tracking backends
(CoTracker, CoWTracker, and TAPNext ONNX).

Dependency invariant:
    Uses only the Python standard library, NumPy, and OpenCV at import time.
    PyTorch tensors are supported transparently when present, and optical-flow
    coloring reuses :mod:`annolid.motion.flow_viz`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from annolid.tracker.base import _as_numpy

__all__ = [
    "PointTrackVisualizer",
    "Visualizer",
    "add_weighted",
    "draw_circle",
    "draw_line",
    "read_video_from_path",
]

logger = logging.getLogger(__name__)


def _is_torch_tensor(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(value, "permute")


def _sample_colormap_rgb(values: np.ndarray, mode: str) -> np.ndarray:
    """Map normalized ``[0, 1]`` values to ``(..., 3)`` RGB colors in ``[0, 255]``."""
    v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    if mode == "cool":
        # Matplotlib "cool" palette: cyan (0, 255, 255) -> magenta (255, 0, 255).
        r = v * 255.0
        g = (1.0 - v) * 255.0
        b = np.full_like(v, 255.0)
        return np.stack((r, g, b), axis=-1)

    # Smooth HSV rainbow ramp matching OpenCV's HSV hue circle.
    hsv = np.empty((*v.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.clip(np.rint(v * 179.0), 0.0, 179.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = 255
    flat_rgb = cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(
        *v.shape, 3
    )
    return flat_rgb.astype(np.float32)


def read_video_from_path(path: str | Path) -> np.ndarray | None:
    """Read an RGB video file into an ``(T, H, W, 3)`` uint8 NumPy array."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.warning("Failed to open video file: %s", path)
        cap.release()
        return None
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        return None
    return np.stack(frames, axis=0)


def draw_circle(
    rgb: Any,
    coord: tuple[float, float],
    radius: int,
    color: tuple[int, int, int] = (255, 0, 0),
    visible: bool = True,
) -> Any:
    """Draw a filled (visible) or outlined (occluded) circle on a PIL or NumPy RGB image."""
    cx, cy = int(round(coord[0])), int(round(coord[1]))
    rad = max(1, int(radius))
    col = tuple(int(c) for c in color[:3])
    if isinstance(rgb, np.ndarray):
        thickness = -1 if visible else max(1, rad // 3)
        cv2.circle(rgb, (cx, cy), rad, col, thickness, lineType=cv2.LINE_AA)
        return rgb

    from PIL import ImageDraw

    draw = ImageDraw.Draw(rgb)
    draw.ellipse(
        [(cx - rad, cy - rad), (cx + rad, cy + rad)],
        fill=col if visible else None,
        outline=col,
    )
    return rgb


def draw_line(
    rgb: Any,
    coord_y: tuple[float, float],
    coord_x: tuple[float, float],
    color: tuple[int, int, int],
    linewidth: int,
) -> Any:
    """Draw a line segment between two coordinates on a PIL or NumPy RGB image."""
    p0 = (int(round(coord_y[0])), int(round(coord_y[1])))
    p1 = (int(round(coord_x[0])), int(round(coord_x[1])))
    col = tuple(int(c) for c in color[:3])
    width = max(1, int(linewidth))
    if isinstance(rgb, np.ndarray):
        cv2.line(rgb, p0, p1, col, width, lineType=cv2.LINE_AA)
        return rgb

    from PIL import ImageDraw

    draw = ImageDraw.Draw(rgb)
    draw.line((p0, p1), fill=col, width=width)
    return rgb


def add_weighted(
    rgb: np.ndarray,
    alpha: float,
    original: np.ndarray,
    beta: float,
    gamma: float,
) -> np.ndarray:
    """Blend two uint8 RGB images with clamping."""
    return cv2.addWeighted(
        np.asarray(rgb, dtype=np.uint8),
        float(alpha),
        np.asarray(original, dtype=np.uint8),
        float(beta),
        float(gamma),
    )


def _normalize_video_frames(video: Any) -> np.ndarray:
    """Normalize ``(B, T, C, H, W)``, ``(T, C, H, W)``, or ``(T, H, W, C)`` to ``(T, H, W, 3)`` uint8."""
    arr = _as_numpy(video)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D or 5D video tensor/array, got shape {arr.shape}")
    if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating) and arr.size > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if float(np.max(arr)) <= 1.0:
            arr = arr * 255.0
    return np.ascontiguousarray(np.clip(arr, 0, 255), dtype=np.uint8)


def _normalize_tracks(tracks: Any) -> np.ndarray:
    """Normalize ``(B, T, N, 2)`` or ``(T, N, 2)`` tracks to ``(T, N, 2)`` float32."""
    arr = _as_numpy(tracks, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(
            f"Expected tracks shape (T, N, 2) or (B, T, N, 2), got {arr.shape}"
        )
    return arr


def _normalize_visibility(
    visibility: Any, num_frames: int, num_points: int
) -> np.ndarray | None:
    if visibility is None:
        return None
    arr = _as_numpy(visibility)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        # Handle batched (B, T, N) cleanly before squeezing trailing singleton channel (T, N, 1).
        if arr.shape[1] == num_frames and arr.shape[2] == num_points:
            arr = arr[0]
        elif (
            arr.shape[-1] == 1
            and arr.shape[0] == num_frames
            and arr.shape[1] == num_points
        ):
            arr = arr[..., 0]
        else:
            arr = arr[0]
    return np.asarray(arr, dtype=bool).reshape(num_frames, num_points)


class PointTrackVisualizer:
    """Render tracked 2D point trajectories and visibility overlays onto video frames."""

    def __init__(
        self,
        save_dir: str | Path = "./results",
        grayscale: bool = False,
        pad_value: int = 0,
        fps: int = 10,
        mode: str = "rainbow",
        linewidth: int = 2,
        show_first_frame: int = 10,
        tracks_leave_trace: int = 0,
    ) -> None:
        self.mode = str(mode)
        self.save_dir = str(save_dir)
        self.grayscale = bool(grayscale)
        self.pad_value = max(0, int(pad_value))
        self.fps = max(1, int(fps))
        self.linewidth = max(1, int(linewidth))
        self.show_first_frame = max(0, int(show_first_frame))
        self.tracks_leave_trace = int(tracks_leave_trace)

    def visualize(
        self,
        video: Any,
        tracks: Any,
        visibility: Any = None,
        gt_tracks: Any = None,
        segm_mask: Any = None,
        filename: str = "video",
        writer: Any = None,
        step: int = 0,
        query_frame: int = 0,
        save_video: bool = True,
        compensate_for_camera_motion: bool = False,
    ) -> Any:
        """Render point tracks onto ``video`` and optionally write an MP4 output."""
        if compensate_for_camera_motion and segm_mask is None:
            raise ValueError(
                "compensate_for_camera_motion=True requires segm_mask to be provided."
            )

        was_torch = _is_torch_tensor(video)
        frames_rgb = _normalize_video_frames(video)
        tracks_arr = _normalize_tracks(tracks)
        num_frames, _height, _width, _ = frames_rgb.shape
        if num_frames == 0:
            if was_torch:
                import torch

                return torch.empty((1, 0, 3, _height, _width), dtype=torch.uint8)
            return frames_rgb
        q_frame = int(np.clip(query_frame, 0, max(0, num_frames - 1)))

        point_mask: np.ndarray | None = None
        if segm_mask is not None:
            mask_arr = _as_numpy(segm_mask)
            if mask_arr.size > 0:
                if mask_arr.ndim == 4:
                    mask_2d = mask_arr[0, min(q_frame, mask_arr.shape[1] - 1)]
                elif mask_arr.ndim == 3:
                    mask_2d = mask_arr[min(q_frame, mask_arr.shape[0] - 1)]
                else:
                    mask_2d = mask_arr
                mh, mw = mask_2d.shape[:2]
                if mh > 0 and mw > 0:
                    q_pts = tracks_arr[q_frame]
                    finite_q = np.isfinite(q_pts[:, 0]) & np.isfinite(q_pts[:, 1])
                    safe_q = np.where(finite_q[:, None], q_pts, 0.0)
                    coords = np.rint(safe_q).astype(np.int64)
                    ys = np.clip(coords[:, 1], 0, mh - 1)
                    xs = np.clip(coords[:, 0], 0, mw - 1)
                    sampled = mask_2d[ys, xs].astype(np.int64)
                    point_mask = np.where(finite_q, sampled, 0)

        if self.pad_value > 0:
            p = self.pad_value
            frames_rgb = np.pad(
                frames_rgb,
                ((0, 0), (p, p), (p, p), (0, 0)),
                mode="constant",
                constant_values=255,
            )
            # Preserve unpadded (0, 0) dropout sentinels as NaN before shifting by +pad_value
            # so padded videos never render phantom tracks in the top-left padding corner.
            invalid_pred = (tracks_arr[..., 0] == 0.0) & (tracks_arr[..., 1] == 0.0)
            tracks_arr = tracks_arr + float(p)
            if np.any(invalid_pred):
                tracks_arr = tracks_arr.copy()
                tracks_arr[invalid_pred] = np.nan
            if gt_tracks is not None:
                gt_norm = _normalize_tracks(gt_tracks)
                invalid_gt = (gt_norm[..., 0] <= 0.0) | (gt_norm[..., 1] <= 0.0)
                gt_tracks = gt_norm + float(p)
                if np.any(invalid_gt):
                    gt_tracks = gt_tracks.copy()
                    gt_tracks[invalid_gt] = np.nan

        if self.grayscale:
            gray_frames = [
                cv2.cvtColor(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
                for fr in frames_rgb
            ]
            frames_rgb = np.stack(gray_frames, axis=0)

        rendered = self.draw_tracks_on_video(
            video=frames_rgb,
            tracks=tracks_arr,
            visibility=visibility,
            segm_mask=point_mask,
            gt_tracks=gt_tracks,
            query_frame=q_frame,
            compensate_for_camera_motion=compensate_for_camera_motion,
            return_torch=was_torch,
        )
        if save_video:
            self.save_video(rendered, filename=filename, writer=writer, step=step)
        return rendered

    def save_video(
        self,
        video: Any,
        filename: str,
        writer: Any = None,
        step: int = 0,
    ) -> Path | None:
        """Write rendered frames to TensorBoard ``writer`` or an MP4 file on disk."""
        if writer is not None:
            if _is_torch_tensor(video):
                import torch

                writer.add_video(
                    filename, video.to(torch.uint8), global_step=step, fps=self.fps
                )
            else:
                frames = _normalize_video_frames(video)
                writer.add_video(
                    filename,
                    np.transpose(frames, (0, 3, 1, 2))[None],
                    global_step=step,
                    fps=self.fps,
                )
            return None

        frames = _normalize_video_frames(video)
        save_root = Path(self.save_dir)
        save_root.mkdir(parents=True, exist_ok=True)
        save_path = save_root / f"{filename}.mp4"
        if frames.shape[0] == 0:
            return save_path

        height, width = int(frames.shape[1]), int(frames.shape[2])
        from annolid.postprocessing._video_frame_ops import atomic_video_writer

        try:
            with atomic_video_writer(
                save_path,
                fps=float(self.fps),
                frame_size_wh=(width, height),
            ) as out:
                for frame_rgb in frames:
                    out.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        except RuntimeError:
            import os
            import tempfile
            import imageio

            fd, tmp_name = tempfile.mkstemp(
                dir=str(save_root),
                prefix=f".{save_path.stem}.",
                suffix=".mp4",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                with imageio.get_writer(str(tmp_path), fps=self.fps) as io_writer:
                    for frame_rgb in frames:
                        io_writer.append_data(frame_rgb)
                os.replace(tmp_path, save_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

        logger.info("Saved tracked visualization video to %s", save_path)
        return save_path

    def _compute_track_colors(
        self,
        tracks_arr: np.ndarray,
        query_frame: int,
        segm_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Compute ``(T, N, 3)`` RGB color table for each track and frame."""
        num_frames, num_points, _ = tracks_arr.shape
        if num_points == 0:
            return np.zeros((num_frames, 0, 3), dtype=np.uint8)

        if self.mode == "optical_flow":
            from annolid.motion.flow_viz import flow_uv_to_colors

            disp = tracks_arr - tracks_arr[query_frame : query_frame + 1]
            mag = np.hypot(disp[..., 0], disp[..., 1])
            finite_mag = mag[np.isfinite(mag)]
            scale = max(float(np.max(finite_mag)) if finite_mag.size else 0.0, 1e-5)
            safe_u = np.where(np.isfinite(disp[..., 0]), disp[..., 0], 0.0)
            safe_v = np.where(np.isfinite(disp[..., 1]), disp[..., 1], 0.0)
            return flow_uv_to_colors(
                safe_u / scale,
                safe_v / scale,
                convert_to_bgr=False,
            )

        colors = np.zeros((num_frames, num_points, 3), dtype=np.float32)
        if segm_mask is None:
            if self.mode == "rainbow":
                ys = tracks_arr[query_frame, :, 1]
                finite_ys = ys[np.isfinite(ys)]
                if finite_ys.size:
                    y_min, y_max = float(np.min(finite_ys)), float(np.max(finite_ys))
                else:
                    y_min, y_max = 0.0, 1.0
                safe_ys = np.where(np.isfinite(ys), ys, y_min)
                norm = (safe_ys - y_min) / max(y_max - y_min, 1e-6)
                rgb = _sample_colormap_rgb(norm, "rainbow")
                colors[:] = rgb[None, :, :]
            else:
                t_norm = np.arange(num_frames, dtype=np.float32) / max(1, num_frames)
                rgb = _sample_colormap_rgb(t_norm, self.mode)
                colors[:] = rgb[:, None, :]
        else:
            fg = segm_mask > 0
            if self.mode == "rainbow":
                colors[:, ~fg, :] = 255.0
                if np.any(fg):
                    ys = tracks_arr[query_frame, fg, 1]
                    finite_ys = ys[np.isfinite(ys)]
                    if finite_ys.size:
                        y_min, y_max = (
                            float(np.min(finite_ys)),
                            float(np.max(finite_ys)),
                        )
                    else:
                        y_min, y_max = 0.0, 1.0
                    safe_ys = np.where(np.isfinite(ys), ys, y_min)
                    norm = (safe_ys - y_min) / max(y_max - y_min, 1e-6)
                    colors[:, fg, :] = _sample_colormap_rgb(norm, "rainbow")[None, :, :]
            else:
                fg_rgb = _sample_colormap_rgb(np.array([1.0]), self.mode)[0]
                bg_rgb = _sample_colormap_rgb(np.array([0.0]), self.mode)[0]
                colors[:, fg, :] = fg_rgb
                colors[:, ~fg, :] = bg_rgb

        return np.clip(np.rint(colors), 0, 255).astype(np.uint8)

    def draw_tracks_on_video(
        self,
        video: Any,
        tracks: Any,
        visibility: Any = None,
        segm_mask: Any = None,
        gt_tracks: Any = None,
        query_frame: int = 0,
        compensate_for_camera_motion: bool = False,
        *,
        return_torch: bool | None = None,
    ) -> Any:
        """Overlay tracks, optional traces, and GT crosses onto ``video`` frames."""
        want_torch = _is_torch_tensor(video) if return_torch is None else return_torch
        frames_rgb = _normalize_video_frames(video)
        tracks_arr = _normalize_tracks(tracks)
        num_frames, _h, _w, _c = frames_rgb.shape
        if num_frames == 0:
            if want_torch:
                import torch

                return torch.empty((1, 0, 3, _h, _w), dtype=torch.uint8)
            return frames_rgb
        num_points = int(tracks_arr.shape[1])
        q_frame = int(np.clip(query_frame, 0, max(0, num_frames - 1)))

        vis_arr = _normalize_visibility(visibility, num_frames, num_points)
        gt_arr = _normalize_tracks(gt_tracks) if gt_tracks is not None else None
        mask_arr = _as_numpy(segm_mask).reshape(-1) if segm_mask is not None else None

        res_frames = [frame.copy() for frame in frames_rgb]
        vector_colors = self._compute_track_colors(tracks_arr, q_frame, mask_arr)

        if self.tracks_leave_trace != 0:
            for t in range(q_frame + 1, num_frames):
                first_ind = (
                    max(0, t - self.tracks_leave_trace)
                    if self.tracks_leave_trace >= 0
                    else 0
                )
                curr_tracks = tracks_arr[first_ind : t + 1]
                curr_colors = vector_colors[first_ind : t + 1]
                if compensate_for_camera_motion and mask_arr is not None:
                    bg = mask_arr <= 0
                    fg = mask_arr > 0
                    if np.any(bg):
                        bg_diff = (
                            tracks_arr[first_ind : t + 1, bg]
                            - tracks_arr[t : t + 1, bg]
                        )
                        valid_bg = np.isfinite(bg_diff)
                        counts = np.maximum(valid_bg.sum(axis=1, keepdims=True), 1)
                        diff = (
                            np.where(valid_bg, bg_diff, 0.0).sum(axis=1, keepdims=True)
                            / counts
                        )
                        curr_tracks = curr_tracks - diff
                    curr_tracks = curr_tracks[:, fg]
                    curr_colors = curr_colors[:, fg]

                res_frames[t] = self._draw_pred_tracks(
                    res_frames[t], curr_tracks, curr_colors
                )
                if gt_arr is not None:
                    res_frames[t] = self._draw_gt_tracks(
                        res_frames[t], gt_arr[first_ind : t + 1]
                    )

        radius = max(1, int(self.linewidth * 2))
        for t in range(q_frame, num_frames):
            frame = res_frames[t]
            for i in range(num_points):
                x, y = float(tracks_arr[t, i, 0]), float(tracks_arr[t, i, 1])
                if not (np.isfinite(x) and np.isfinite(y)) or (x == 0.0 and y == 0.0):
                    continue
                if (
                    compensate_for_camera_motion
                    and mask_arr is not None
                    and mask_arr[i] <= 0
                ):
                    continue
                is_vis = True if vis_arr is None else bool(vis_arr[t, i])
                color = tuple(int(c) for c in vector_colors[t, i])
                draw_circle(frame, (x, y), radius=radius, color=color, visible=is_vis)

        if self.show_first_frame > 0 and res_frames:
            res_frames = [res_frames[0]] * self.show_first_frame + res_frames[1:]

        out_np = np.stack(res_frames, axis=0)
        if want_torch:
            import torch

            return torch.from_numpy(out_np).permute(0, 3, 1, 2)[None].byte()
        return out_np

    def _draw_pred_tracks(
        self,
        rgb: np.ndarray,
        tracks: np.ndarray,
        vector_colors: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Draw polyline track histories with smooth temporal fade-out."""
        del alpha
        num_steps, num_points, _ = tracks.shape
        canvas = np.asarray(rgb, dtype=np.uint8).copy()
        if num_steps < 2 or num_points == 0:
            return canvas

        for s in range(num_steps - 1):
            step_colors = vector_colors[s]
            overlay = canvas.copy() if self.tracks_leave_trace > 0 else canvas
            for i in range(num_points):
                x0, y0 = float(tracks[s, i, 0]), float(tracks[s, i, 1])
                x1, y1 = float(tracks[s + 1, i, 0]), float(tracks[s + 1, i, 1])
                if not (
                    np.isfinite(x0)
                    and np.isfinite(y0)
                    and np.isfinite(x1)
                    and np.isfinite(y1)
                ):
                    continue
                if (x0 == 0.0 and y0 == 0.0) or (x1 == 0.0 and y1 == 0.0):
                    continue
                col = tuple(int(c) for c in step_colors[i])
                cv2.line(
                    overlay,
                    (int(round(x0)), int(round(y0))),
                    (int(round(x1)), int(round(y1))),
                    col,
                    self.linewidth,
                    lineType=cv2.LINE_AA,
                )
            if self.tracks_leave_trace > 0:
                blend = float((s / max(1, num_steps)) ** 2)
                canvas = cv2.addWeighted(overlay, blend, canvas, 1.0 - blend, 0.0)
        return canvas

    def _draw_gt_tracks(
        self,
        rgb: np.ndarray,
        gt_tracks: np.ndarray,
    ) -> np.ndarray:
        """Draw ground-truth red crosses across all timesteps and points."""
        num_steps, num_points, _ = gt_tracks.shape
        canvas = np.asarray(rgb, dtype=np.uint8).copy()
        color = (211, 0, 0)
        length = self.linewidth * 3
        for t in range(num_steps):
            for i in range(num_points):
                pt = gt_tracks[t, i]
                x, y = float(pt[0]), float(pt[1])
                if not (np.isfinite(x) and np.isfinite(y)) or x <= 0.0 or y <= 0.0:
                    continue
                ix, iy = int(round(x)), int(round(y))
                cv2.line(
                    canvas,
                    (ix + length, iy + length),
                    (ix - length, iy - length),
                    color,
                    self.linewidth,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    canvas,
                    (ix - length, iy + length),
                    (ix + length, iy - length),
                    color,
                    self.linewidth,
                    lineType=cv2.LINE_AA,
                )
        return canvas


Visualizer = PointTrackVisualizer
