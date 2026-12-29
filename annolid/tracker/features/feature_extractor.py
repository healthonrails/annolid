"""DeepSORT ReID appearance feature extractor."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from annolid.utils.numerics import IMAGENET_MEAN_F32, IMAGENET_STD_F32
from annolid.utils.safe_torch_load import safe_torch_load

from .model import Net

__all__ = ["Extractor"]

logger = logging.getLogger("root.tracker")

_IMAGENET_MEAN = IMAGENET_MEAN_F32.reshape(3, 1, 1)
_IMAGENET_STD = IMAGENET_STD_F32.reshape(3, 1, 1)


def _normalize_crop_rgb(im: np.ndarray | None, size: tuple[int, int]) -> np.ndarray:
    """Resize a crop safely to ``(width, height) == size`` with 3 float32 channels."""
    width, height = size
    if im is None or im.size == 0:
        return np.zeros((height, width, 3), dtype=np.float32)
    arr = np.asarray(im)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return cv2.resize(arr.astype(np.float32) / 255.0, (width, height))


def _imagenet_to_tensor(im_hwc: np.ndarray) -> torch.Tensor:
    """Convert float32 ``(H, W, 3)`` in ``[0, 1]`` to ImageNet-normalized ``(3, H, W)`` tensor."""
    chw = np.transpose(np.asarray(im_hwc, dtype=np.float32), (2, 0, 1))
    normalized = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(normalized))


class Extractor:
    """DeepSORT appearance feature extractor backed by the ReID CNN."""

    def __init__(self, model_path: str | Path, use_cuda: bool = True) -> None:
        from annolid.utils.devices import resolve_device_str

        self.net = Net(reid=True)
        self.device = (
            resolve_device_str(allow_mps=False, torch_module=torch)
            if use_cuda
            else "cpu"
        )

        ckpt_path = Path(str(model_path)).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"DeepSORT ReID checkpoint not found at {ckpt_path}. "
                "Provide a valid checkpoint via DEEPSORT.REID_CKPT or download ckpt.t7."
            )

        state_dict = safe_torch_load(str(ckpt_path), map_location="cpu")["net_dict"]
        self.net.load_state_dict(state_dict)
        logger.info("Loading weights from %s... Done!", model_path)
        self.net.to(self.device)
        self.net.eval()
        self.size = (64, 128)
        self.norm = _imagenet_to_tensor

    def _preprocess(self, im_crops: Sequence[np.ndarray]) -> torch.Tensor:
        """Resize crops to ``(64, 128)``, scale to ``[0, 1]``, and normalize."""
        return torch.cat(
            [
                self.norm(_normalize_crop_rgb(im, self.size)).unsqueeze(0)
                for im in im_crops
            ],
            dim=0,
        ).float()

    def __call__(self, im_crops: Sequence[np.ndarray]) -> np.ndarray:
        if not im_crops:
            return np.empty((0, 512), dtype=np.float32)
        im_batch = self._preprocess(im_crops)
        with torch.inference_mode():
            features = self.net(im_batch.to(self.device))
        return features.cpu().numpy()
