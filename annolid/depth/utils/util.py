"""Affine depth alignment and overlap blending helpers for video depth streams."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "compute_scale",
    "compute_scale_and_shift",
    "compute_scale_and_shift_full",
    "get_interpolate_frames",
]

_MIN_DET: float = 1e-12


def compute_scale_and_shift(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    scale_only: bool = False,
) -> tuple[float, float]:
    """Fit least-squares ``scale * prediction + shift ~= target`` over ``mask``."""
    if scale_only:
        return compute_scale(prediction, target, mask), 0.0
    return compute_scale_and_shift_full(prediction, target, mask)


def _valid_masked_arrays(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return finite, positively weighted ``(pred, tgt, weight)`` float64 1D views."""
    pred = np.asarray(prediction, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)
    valid = (m > 0.0) & np.isfinite(m) & np.isfinite(pred) & np.isfinite(tgt)
    if not np.any(valid):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    return pred[valid], tgt[valid], m[valid]


def compute_scale(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Fit scale-only least-squares factor ``scale * prediction ~= target``."""
    pred, tgt, m = _valid_masked_arrays(prediction, target, mask)
    if pred.size == 0:
        return 0.0

    a_00 = float(np.sum(m * pred * pred))
    b_0 = float(np.sum(m * pred * tgt))
    return float(b_0 / (a_00 + 1e-6))


def compute_scale_and_shift_full(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """Fit full 2-parameter affine alignment ``(scale, shift)`` with singular guard."""
    pred, tgt, m = _valid_masked_arrays(prediction, target, mask)
    if pred.size == 0:
        return 1.0, 0.0

    a_00 = float(np.sum(m * pred * pred))
    a_01 = float(np.sum(m * pred))
    a_11 = float(np.sum(m))

    b_0 = float(np.sum(m * pred * tgt))
    b_1 = float(np.sum(m * tgt))

    det = a_00 * a_11 - a_01 * a_01
    if abs(det) > _MIN_DET:
        scale = (a_11 * b_0 - a_01 * b_1) / det
        shift = (-a_01 * b_0 + a_00 * b_1) / det
        if np.isfinite(scale) and np.isfinite(shift):
            return float(scale), float(shift)
    return 1.0, 0.0


def get_interpolate_frames(
    frame_list_pre: Sequence[np.ndarray],
    frame_list_post: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Linearly cross-fade overlapping depth frame sequences across chunk boundaries."""
    n = len(frame_list_pre)
    if n != len(frame_list_post):
        raise ValueError(
            f"Frame sequence lengths must match, got {n} and {len(frame_list_post)}."
        )
    if n == 0:
        return []
    if n == 1:
        pre = np.asarray(frame_list_pre[0], dtype=np.float32)
        post = np.asarray(frame_list_post[0], dtype=np.float32)
        return [0.5 * pre + 0.5 * post]

    step = 1.0 / float(n - 1)
    weights = [0.0, *(i * step for i in range(1, n - 1)), 1.0]
    return [
        np.asarray(pre, dtype=np.float32) * (1.0 - w)
        + np.asarray(post, dtype=np.float32) * w
        for pre, post, w in zip(frame_list_pre, frame_list_post, weights)
    ]
