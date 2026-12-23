# This file is originally from DepthCrafter/depthcrafter/utils.py at main · Tencent/DepthCrafter
# SPDX-License-Identifier: MIT License license
#
# This file may have been modified by ByteDance Ltd. and/or its affiliates on [date of modification]
# Original file is released under [ MIT License license], with the full license text available at [https://github.com/Tencent/DepthCrafter?tab=License-1-ov-file].
import numpy as np
import matplotlib
import imageio

try:
    from decord import VideoReader, cpu

    DECORD_AVAILABLE = True
except Exception:
    import cv2

    DECORD_AVAILABLE = False


def ensure_even(value):
    return value if value % 2 == 0 else value + 1


def read_video_frames(video_path, process_length, target_fps=-1, max_res=-1):
    if DECORD_AVAILABLE:
        vid = VideoReader(video_path, ctx=cpu(0))
        original_height, original_width = vid.get_batch([0]).shape[1:3]
        height = original_height
        width = original_width
        if max_res > 0 and max(height, width) > max_res:
            scale = max_res / max(original_height, original_width)
            height = ensure_even(round(original_height * scale))
            width = ensure_even(round(original_width * scale))

        vid = VideoReader(video_path, ctx=cpu(0), width=width, height=height)

        avg_fps = float(vid.get_avg_fps() or 0.0)
        if not np.isfinite(avg_fps) or avg_fps <= 0.0:
            avg_fps = 30.0
        fps = avg_fps if target_fps <= 0 else float(target_fps)
        stride = max(round(avg_fps / fps) if fps > 0.0 else 1, 1)
        frames_idx = list(range(0, len(vid), stride))
        if process_length != -1 and process_length < len(frames_idx):
            frames_idx = frames_idx[:process_length]
        frames = vid.get_batch(frames_idx).asnumpy()
    else:
        cap = cv2.VideoCapture(video_path)
        try:
            original_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not np.isfinite(original_fps) or original_fps <= 0.0:
                original_fps = float(target_fps) if target_fps > 0 else 30.0
            original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

            if max_res > 0 and max(original_height, original_width) > max_res:
                scale = max_res / max(original_height, original_width)
                height = round(original_height * scale)
                width = round(original_width * scale)

            fps = original_fps if target_fps <= 0 else float(target_fps)
            stride = max(round(original_fps / fps) if fps > 0.0 else 1, 1)

            frames = []
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or (process_length > 0 and frame_count >= process_length):
                    break
                if frame_count % stride == 0:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
                    if max_res > 0 and max(original_height, original_width) > max_res:
                        frame = cv2.resize(frame, (width, height))  # Resize frame
                    frames.append(frame)
                frame_count += 1
        finally:
            cap.release()
        frames = (
            np.stack(frames, axis=0)
            if frames
            else np.zeros((0, 0, 0, 3), dtype=np.uint8)
        )

    return frames, fps


def save_video(frames, output_video_path, fps=10, is_depths=False, grayscale=False):
    safe_fps = (
        float(fps)
        if (fps is not None and np.isfinite(float(fps)) and float(fps) > 0.0)
        else 30.0
    )
    writer = imageio.get_writer(
        output_video_path,
        fps=safe_fps,
        macro_block_size=1,
        codec="libx264",
        ffmpeg_params=["-crf", "18"],
    )
    try:
        if is_depths:
            colormaps = getattr(matplotlib, "colormaps", None)
            cmap = (
                colormaps.get_cmap("inferno")
                if colormaps is not None and hasattr(colormaps, "get_cmap")
                else matplotlib.cm.get_cmap("inferno")
            )
            colormap = np.array(cmap.colors)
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
                    (colormap[depth_norm] * 255).astype(np.uint8)
                    if not grayscale
                    else depth_norm
                )
                writer.append_data(depth_vis)
        else:
            for i in range(frames.shape[0]):
                writer.append_data(frames[i])
    finally:
        writer.close()
