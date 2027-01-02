from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

logger = logging.getLogger(__name__)


class VideoFrameDataset(IterableDataset):
    """Iterable dataset yielding consecutive ``(previous_frame, current_frame)`` pairs."""

    convert_bgr_to_rgb: bool = False

    def __init__(
        self,
        video_file: str | Path,
        root_dir: str | Path | None = None,
        transform: Callable[[np.ndarray], Any] | None = None,
        device: str | torch.device | None = None,
        *,
        convert_bgr_to_rgb: bool = False,
    ) -> None:
        """
        Args:
            video_file: Path to the video file.
            root_dir: Optional directory containing the videos.
            transform: Optional callable applied to each yielded frame.
            device: Target torch device for ``transform_frame``. Defaults to CPU.
            convert_bgr_to_rgb: When True, convert decoded BGR frames to RGB.
        """
        self.video_file = str(video_file)
        self.root_dir = root_dir
        self.transform = transform
        self.convert_bgr_to_rgb = bool(convert_bgr_to_rgb)
        self.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.cap: cv2.VideoCapture | None = cv2.VideoCapture(self.video_file)

    def fps(self, cap: cv2.VideoCapture | None) -> int:
        if cap is None:
            return 0
        return round(cap.get(cv2.CAP_PROP_FPS))

    def frame_width(self, cap: cv2.VideoCapture | None) -> int:
        if cap is None:
            return 0
        return round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    def frame_height(self, cap: cv2.VideoCapture | None) -> int:
        if cap is None:
            return 0
        return round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def save(
        self,
        out_path: str | Path,
        fps: float,
        frame_width: int,
        frame_height: int,
        frames: Iterable[np.ndarray | None] | None = None,
    ) -> None:
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )
        try:
            if callable(getattr(writer, "isOpened", None)) and not writer.isOpened():
                raise RuntimeError(f"Unable to open VideoWriter for output: {out_path}")
            if frames is not None:
                for frame in frames:
                    if frame is not None:
                        writer.write(frame)
            elif self.cap is not None and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                while True:
                    ret, frame = self.cap.read()
                    if not ret or frame is None:
                        break
                    writer.write(frame)
        finally:
            writer.release()

    def transform_frame(
        self,
        frames: Iterable[np.ndarray],
        transform: Callable[[torch.Tensor], Any],
        device: str | torch.device | None = None,
    ) -> tuple[list[torch.Tensor], Any]:
        target_device = torch.device(device) if device is not None else self.device
        with torch.inference_mode():
            frame_tensors = [
                torch.from_numpy(frame).to(target_device).float() for frame in frames
            ]
            return frame_tensors, transform(torch.stack(frame_tensors, 0))

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if getattr(self, "convert_bgr_to_rgb", False):
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        local_cap: cv2.VideoCapture | None = None
        if worker_info is not None:
            local_cap = cv2.VideoCapture(self.video_file)
            cap = local_cap
        else:
            cap = self.cap
        if cap is None or not cap.isOpened():
            if local_cap is not None:
                local_cap.release()
            return
        try:
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            max_pairs = num_frames - 1 if num_frames > 0 else None
            start_pair = 0
            end_pair = max_pairs
            if worker_info is not None and max_pairs is not None and max_pairs > 0:
                per_worker = (
                    max_pairs + worker_info.num_workers - 1
                ) // worker_info.num_workers
                start_pair = worker_info.id * per_worker
                end_pair = min(max_pairs, start_pair + per_worker)
                if start_pair >= end_pair:
                    return
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_pair)
            ret, raw_old_frame = cap.read()
            if not ret or raw_old_frame is None:
                return
            old_frame = self._prepare_frame(raw_old_frame)

            emitted = start_pair
            while end_pair is None or emitted < end_pair:
                ret, raw_frame = cap.read()
                if not ret or raw_frame is None:
                    break
                frame = self._prepare_frame(raw_frame)
                if self.transform:
                    x = self.transform(old_frame)
                    y = self.transform(frame)
                else:
                    x = old_frame
                    y = frame
                old_frame = frame.copy()
                emitted += 1
                yield x, y
        finally:
            if local_cap is not None:
                local_cap.release()

    def close(self) -> None:
        cap = getattr(self, "cap", None)
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except (cv2.error, OSError, RuntimeError, AttributeError):
                logger.debug("Failed releasing VideoCapture handle", exc_info=True)

    def __enter__(self) -> VideoFrameDataset:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def moving_fixed_frame_generator(
    video_file: str | Path,
    *,
    device: str | torch.device | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    from annolid.utils.devices import resolve_torch_device

    resolved_device = resolve_torch_device(
        device, fallback_to_auto=True, torch_module=torch
    )
    with VideoFrameDataset(video_file, device=resolved_device) as video_dataset:
        loader = DataLoader(video_dataset, batch_size=1)
        for moving, fixed in loader:
            # DataLoader(batch_size=1) already adds the batch dimension (1, H, W, C).
            input_moving = moving.to(resolved_device).float()
            input_fixed = fixed.to(resolved_device).float()
            yield input_moving, input_fixed
