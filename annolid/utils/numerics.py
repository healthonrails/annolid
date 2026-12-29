"""Lean NumPy numerical activations and ImageNet normalization helpers.

Dependency invariant:
    Uses only the Python standard library and NumPy so every layer (core,
    detector, tracker, pose, segmentation, behavior, GUI) can share exact
    numerical primitives without importing ``torch``, ``scipy``, or GUI code.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_MEAN_F32",
    "IMAGENET_STD",
    "IMAGENET_STD_F32",
    "image_content_signature",
    "normalize_imagenet_chw",
    "normalize_imagenet_hwc",
    "stable_sigmoid",
    "stable_softmax",
]

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

IMAGENET_MEAN_F32: np.ndarray = np.array(IMAGENET_MEAN, dtype=np.float32)
IMAGENET_MEAN_F32.flags.writeable = False

IMAGENET_STD_F32: np.ndarray = np.array(IMAGENET_STD, dtype=np.float32)
IMAGENET_STD_F32.flags.writeable = False


def stable_sigmoid(
    x: Any,
    *,
    clip_range: tuple[float, float] | None = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Compute elementwise logistic sigmoid without overflow on extreme logits."""
    arr = np.asarray(x, dtype=dtype)
    if clip_range is not None:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        clipped = np.clip(arr, lo, hi)
        return (1.0 / (1.0 + np.exp(-clipped))).astype(dtype, copy=False)

    out = np.empty_like(arr, dtype=dtype)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def stable_softmax(
    x: Any,
    *,
    axis: int = -1,
    clip_shifted: tuple[float, float] | None = None,
    eps: float = 0.0,
    dtype: Any = None,
) -> np.ndarray:
    """Compute numerically stable max-shifted softmax along ``axis``."""
    arr = np.asarray(x, dtype=dtype)
    if arr.size == 0:
        return arr.copy()
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    if clip_shifted is not None:
        shifted = np.clip(shifted, float(clip_shifted[0]), float(clip_shifted[1]))
    exps = np.exp(shifted)
    denom = np.sum(exps, axis=axis, keepdims=True)
    if eps > 0.0:
        denom = np.maximum(denom, eps)
    out = exps / denom
    if dtype is not None:
        return out.astype(dtype, copy=False)
    return out


def image_content_signature(image: Any) -> tuple[tuple[int, ...], str, str]:
    """Return a deterministic ``(shape, dtype, blake2b_hex)`` content key for an image array."""
    arr = np.ascontiguousarray(image)
    digest = hashlib.blake2b(arr.view(np.uint8), digest_size=16).hexdigest()
    return (arr.shape, str(arr.dtype), digest)


def normalize_imagenet_hwc(image_rgb: Any) -> np.ndarray:
    """Scale uint8/float ``(H, W, 3)`` RGB image to ``[0, 1]`` and apply ImageNet normalization."""
    arr = np.asarray(image_rgb, dtype=np.float32)
    if arr.ndim != 3 or int(arr.shape[2]) != 3:
        raise ValueError(
            f"Expected 3-channel RGB image with shape (H, W, 3), got {arr.shape}."
        )
    return np.ascontiguousarray((arr / 255.0 - IMAGENET_MEAN_F32) / IMAGENET_STD_F32)


def normalize_imagenet_chw(image_rgb: Any) -> np.ndarray:
    """Apply ImageNet normalization to ``(H, W, 3)`` RGB image and return contiguous ``(3, H, W)``."""
    hwc = normalize_imagenet_hwc(image_rgb)
    return np.ascontiguousarray(np.transpose(hwc, (2, 0, 1)))
