from __future__ import print_function, division

import logging

import cv2
import torch

from torch.utils.data import DataLoader, IterableDataset

logger = logging.getLogger(__name__)


class VideoFrameDataset(IterableDataset):
    """Video Frame dataset."""

    def __init__(self, video_file, root_dir=None, transform=None, device=None):
        """
        Args:
            video_file (string): Path to the video file.
            root_dir (string): Directory with all the videos.
            transform (callable, optional): Optional transform to be applied
                on a sample.
            device (string | torch.device, optional): Target torch device for
                ``transform_frame``. Defaults to CPU.
        """
        self.video_file = video_file
        self.root_dir = root_dir
        self.transform = transform
        self.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.cap = cv2.VideoCapture(self.video_file)

    def fps(self, cap):
        return round(cap.get(cv2.CAP_PROP_FPS))

    def frame_width(self, cap):
        return round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    def frame_height(self, cap):
        return round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def save(self, out_path, fps, frame_width, frame_height, frames=None):
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height)
        )
        try:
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

    def transform_frame(self, frames, transform, device=None):
        target_device = torch.device(device) if device is not None else self.device
        with torch.inference_mode():
            frames = [
                torch.from_numpy(frame).to(target_device).float() for frame in frames
            ]
            return frames, transform(torch.stack(frames, 0))

    def __iter__(self):
        cap = self.cap
        if cap is None or not cap.isOpened():
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, old_frame = cap.read()
        if not ret or old_frame is None:
            return

        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if num_frames > 0:
            for _ in range(num_frames - 1):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if self.transform:
                    x = self.transform(old_frame)
                    y = self.transform(frame)
                else:
                    x = old_frame
                    y = frame
                old_frame = frame.copy()
                yield x, y
        else:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if self.transform:
                    x = self.transform(old_frame)
                    y = self.transform(frame)
                else:
                    x = old_frame
                    y = frame
                old_frame = frame.copy()
                yield x, y

    def close(self) -> None:
        cap = getattr(self, "cap", None)
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except (cv2.error, OSError, RuntimeError, AttributeError):
                logger.debug("Failed releasing VideoCapture handle", exc_info=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()


def moving_fixed_frame_generator(video_file):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with VideoFrameDataset(video_file, device=device) as video_dataset:
        loader = DataLoader(video_dataset, batch_size=1)
        for moving, fixed in loader:
            # Generate the moving images and convert them to tensors.
            moving_image, input_fixed = moving.unsqueeze(0), fixed.unsqueeze(0)
            input_moving = moving_image.to(device).float()
            input_fixed = input_fixed.to(device).float()
            yield input_moving, input_fixed
