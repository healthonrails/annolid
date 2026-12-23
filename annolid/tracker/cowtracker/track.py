"""CoWTracker processor for Annolid.

CoWTracker dependencies are only loaded when load_model() is called,
ensuring no side effects on other trackers until the user explicitly uses this.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any, Callable, Optional

import numpy as np
import torch

from annolid.tracker.point_tracking_processor import BasePointTrackingProcessor
from annolid.utils.cancellation import (
    InferenceCancelledError,
    torch_cancellable_forward,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from cowtracker import CoWTrackerWindowed

# Constants
_PATCH_LCM = 112  # LCM of 14 (ViT) and 16 (ResNet) for dimension alignment
_MODEL_CACHE: dict[tuple[str, int, int], torch.nn.Module] = {}


class CoWTrackerProcessor(BasePointTrackingProcessor):
    """CoWTracker processor with lazy dependency loading.

    Uses CoWTracker's dense tracking model in offline windowed mode.
    Dependencies are loaded only when load_model() is called.
    """

    def __init__(
        self,
        video_path: str,
        json_path: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        model_name: Optional[str] = None,
        window_len: int = 4,
        stride: int = 1,
        **kwargs: Any,
    ):
        """Initialize CoWTrackerProcessor.

        Args:
            video_path: Path to the video file.
            json_path: Optional path to JSON annotations.
            should_stop: Optional callback to check for stop requests.
            model_name: Optional model name (unused, for API compatibility).
            window_len: Number of frames per inference window (default: 4).
            stride: Step size between windows (default: 1).
            **kwargs: Additional arguments passed to parent.
        """
        super().__init__(
            video_path=video_path,
            json_path=json_path,
            is_online=False,
            should_stop=should_stop,
            model_name=model_name,
            **kwargs,
        )
        self.window_len = window_len
        self.stride = stride
        self._incremental_saved = False
        self._last_save_message = ""

    def load_model(self) -> "CoWTrackerWindowed":
        """Load CoWTracker model with lazy dependency import.

        Returns:
            Loaded CoWTrackerWindowed model.

        Raises:
            RuntimeError: If CoWTracker dependencies are not installed.
        """
        # Add cowtracker package to path only when needed
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)

        try:
            from cowtracker.dependencies import validate_cowtracker_runtime
            from cowtracker import CoWTrackerWindowed
        except ImportError as exc:
            raise RuntimeError(
                "CoWTracker dependencies not found. "
                "Please ensure the cowtracker package is properly installed."
            ) from exc
        validate_cowtracker_runtime()

        is_cuda = getattr(self.device, "type", str(self.device)) == "cuda"
        dtype = (
            torch.float16 if (is_cuda and torch.cuda.is_available()) else torch.float32
        )
        cache_key = (str(self.device), self.window_len, self.stride)
        if cache_key in _MODEL_CACHE:
            logger.debug(
                "Reusing cached CoWTracker model on %s (window=%d, stride=%d)",
                self.device,
                self.window_len,
                self.stride,
            )
            return _MODEL_CACHE[cache_key]

        logger.info(
            "Loading CoWTracker model on %s (window=%d, stride=%d)",
            self.device,
            self.window_len,
            self.stride,
        )
        model = CoWTrackerWindowed.from_checkpoint(
            device=str(self.device),
            dtype=dtype,
            window_len=self.window_len,
            stride=self.stride,
        )
        _MODEL_CACHE[cache_key] = model
        return model

    def _process_video_bidirectional(
        self,
        start_frame: int = 0,
        end_frame: int = -1,
        grid_size: int = 10,
        grid_query_frame: int = 0,
    ):
        """Process video using CoWTracker with incremental saving.

        Overrides parent to use CoWTracker's dense tracking and save
        results after each window is processed.
        """
        if self._should_stop():
            self._stop_triggered = True
            return None, None, None

        del grid_size, grid_query_frame
        if hasattr(self.video_loader, "total_frames") and callable(
            self.video_loader.total_frames
        ):
            total_frames = int(self.video_loader.total_frames() or 0)
        else:
            total_frames = int(getattr(self.video_loader, "num_frames", 0) or 0)
        if end_frame is None or int(end_frame) < 0:
            actual_end = (
                max(int(start_frame), total_frames - 1)
                if total_frames > 0
                else int(start_frame)
            )
        else:
            actual_end = (
                min(int(end_frame), max(0, total_frames - 1))
                if total_frames > 0
                else int(end_frame)
            )
        if total_frames > 0 and int(start_frame) > actual_end:
            return None, None, None
        logger.info(
            "Running CoWTracker inference: frames %d to %d", start_frame, actual_end
        )

        # CV2Video.get_frames_between uses half-open [start, end) semantics.
        video = self.video_loader.get_frames_between(int(start_frame), actual_end + 1)
        video_tensor = (
            torch.from_numpy(video).permute(0, 3, 1, 2).float().to(self.device)
        )

        # Pad to multiple of 112 (LCM of ViT patch size 14 and ResNet stride 16)
        video_tensor = self._pad_to_multiple(video_tensor, _PATCH_LCM)

        model = self._ensure_model()
        return self._run_windowed_inference(model, video_tensor, video, start_frame)

    def _pad_to_multiple(self, tensor: torch.Tensor, multiple: int) -> torch.Tensor:
        """Pad tensor dimensions to be multiples of the given value."""
        h, w = tensor.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple

        if pad_h > 0 or pad_w > 0:
            tensor = torch.nn.functional.pad(
                tensor, (0, pad_w, 0, pad_h), mode="constant", value=0
            )
            logger.info(
                "Padded video to (%d, %d) for model constraints", h + pad_h, w + pad_w
            )

        return tensor

    def _run_windowed_inference(
        self,
        model,
        video_tensor: torch.Tensor,
        original_video: np.ndarray,
        start_frame: int,
    ):
        """Run windowed inference with incremental saving."""
        # Normalize to [0, 1] as expected by CoWTracker
        images = (
            video_tensor.unsqueeze(0) / 255.0
            if video_tensor.ndim == 4
            else video_tensor / 255.0
        )
        # Keep input dtype aligned with model weights (e.g., fp16 on CUDA)
        # to avoid conv dtype mismatch errors on platforms like Windows.
        try:
            model_dtype = next(model.parameters()).dtype
        except StopIteration:
            model_dtype = images.dtype
        if images.dtype != model_dtype:
            images = images.to(dtype=model_dtype)

        _B, T_total, _C, H, W = images.shape
        device = images.device

        # Get windowing components
        win_inf = model.windowed
        model_inner = model.model
        windows = win_inf.compute_windows(T_total)
        self._incremental_saved = False
        self._last_save_message = ""

        # Prepare queries for sparse sampling (avoids O(T*H*W) dense VRAM allocation)
        if self.queries is None:
            raise RuntimeError("No query points loaded for CoWTracker.")
        queries = (
            self.queries.detach().cpu().numpy()
            if torch.is_tensor(self.queries)
            else np.asarray(self.queries, dtype=np.float32)
        )
        if queries.ndim < 2 or queries.shape[0] == 0:
            raise RuntimeError("No query points loaded for CoWTracker.")
        N = queries.shape[0]
        q_xs = np.clip(queries[:, 1], 0, max(0, min(self.video_width, W) - 1)).astype(
            np.int64
        )
        q_ys = np.clip(queries[:, 2], 0, max(0, min(self.video_height, H) - 1)).astype(
            np.int64
        )
        q_x_t = torch.as_tensor(q_xs, dtype=torch.long, device=device)
        q_y_t = torch.as_tensor(q_ys, dtype=torch.long, device=device)

        output_tracks = torch.zeros((1, T_total, N, 2), device=self.device)
        output_vis = torch.zeros((1, T_total, N), device=self.device)

        q_times = queries[:, 0]
        finite_q = q_times[np.isfinite(q_times)]
        if finite_q.size > 0:
            q_local = int(
                np.clip(
                    round(float(np.median(finite_q))) - int(start_frame),
                    0,
                    max(0, T_total - 1),
                )
            )
        else:
            q_local = 0
        first_frame = images[:, q_local : q_local + 1]

        # Process each window and sample only the N sparse query points
        for window_idx, (start, end) in enumerate(windows):
            if self._should_stop():
                self._stop_triggered = True
                break

            logger.info(
                "Processing window %d/%d: local [%d, %d), global [%d, %d)",
                window_idx + 1,
                len(windows),
                start,
                end,
                start_frame + start,
                start_frame + end,
            )

            try:
                save_start, sampled_tracks, sampled_vis = self._process_window(
                    model_inner,
                    win_inf,
                    images,
                    first_frame,
                    window_idx,
                    start,
                    end,
                    H,
                    W,
                    q_x_t,
                    q_y_t,
                )
            except InferenceCancelledError:
                self._stop_triggered = True
                break

            if sampled_tracks is not None and sampled_vis is not None:
                output_tracks[0, save_start:end] = sampled_tracks
                output_vis[0, save_start:end] = sampled_vis
                self._last_save_message = self.extract_frame_points(
                    sampled_tracks.unsqueeze(0),
                    sampled_vis.unsqueeze(0),
                    chunk_start_frame=start_frame + save_start,
                )
                self._incremental_saved = True

        if self._stop_triggered:
            return None, None, None

        return output_tracks, output_vis, original_video

    def _process_window(
        self,
        model_inner,
        win_inf,
        images,
        first_frame,
        window_idx: int,
        start: int,
        end: int,
        H: int,
        W: int,
        q_x_t: torch.Tensor,
        q_y_t: torch.Tensor,
    ) -> tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Process a single window and sample only sparse query coordinates."""
        s_actual = end - start
        if window_idx > 0 and win_inf.stride < win_inf.window_len:
            start_offset = min(win_inf.window_len - win_inf.stride, s_actual)
        else:
            start_offset = 0
        save_start = start + start_offset
        if save_start >= end:
            return save_start, None, None

        with (
            torch.inference_mode(),
            torch_cancellable_forward(model_inner, self._resolve_stop_event()),
        ):
            # Gather frames: first + memory + current window
            memory_indices = win_inf.select_memory_frames(window_idx, start)
            parts = [first_frame]
            if memory_indices:
                parts.append(images[:, memory_indices])
            parts.append(images[:, start:end])
            frames = torch.cat(parts, dim=1)

            # Run model inference
            tokens, patch_idx = model_inner.aggregator(frames)
            features = model_inner.feature_extractor(tokens, frames, patch_idx)

            pred = model_inner.tracking_head(
                features[:, 1:],  # Exclude first frame from input
                image_size=(H, W),
                first_frame_features=features[:, 0:1],
            )

            # Slice non-overlapping window segment and sample only the N query coords
            num_memory = len(memory_indices)
            seg_start = num_memory + start_offset
            seg_end = num_memory + s_actual
            seg_tracks = pred["track"][0, seg_start:seg_end]
            seg_vis = pred["vis"][0, seg_start:seg_end]

            sampled_tracks = (
                seg_tracks[:, q_y_t, q_x_t]
                .to(device=self.device, dtype=torch.float32)
                .clone()
            )
            # CoWTracker head outputs sigmoid visibility probabilities in (0, 1);
            # threshold to boolean so occluded keypoints are not forced visible.
            sampled_vis = (
                (seg_vis[:, q_y_t, q_x_t] > 0.5)
                .to(device=self.device, dtype=torch.float32)
                .clone()
            )

            # Cleanup dense window tensors immediately
            del features, tokens, pred, seg_tracks, seg_vis
            return save_start, sampled_tracks, sampled_vis

    def _finalize_tracking(
        self,
        pred_tracks: torch.Tensor,
        pred_visibility: torch.Tensor,
        video_source: torch.Tensor | np.ndarray | list[np.ndarray],
        *,
        grid_query_frame: int,
        need_visualize: bool,
    ) -> str:
        """Avoid redundant full-video re-saving after incremental window saves."""
        if getattr(self, "_incremental_saved", False):
            total_t = int(pred_tracks.shape[1]) if pred_tracks is not None else 0
            if total_t > 0:
                message = (
                    f"Completed. Saved frames {int(self.start_frame)}-"
                    f"{int(self.start_frame) + total_t - 1}"
                )
            else:
                message = getattr(self, "_last_save_message", "") or "No frames saved"
            if need_visualize:
                self._visualize(
                    tracks=pred_tracks,
                    visibility=pred_visibility,
                    video_source=video_source,
                    query_frame=grid_query_frame,
                )
            return message
        return super()._finalize_tracking(
            pred_tracks,
            pred_visibility,
            video_source,
            grid_query_frame=grid_query_frame,
            need_visualize=need_visualize,
        )
