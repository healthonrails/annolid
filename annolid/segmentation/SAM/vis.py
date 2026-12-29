"""Shared visualization and preprocessing geometry helpers for Annolid SAM wrappers.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time; ``matplotlib``
    is imported lazily inside :func:`show_box` so lean installs and headless
    desktop bundles never pay eager matplotlib import costs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "get_preprocess_shape",
    "show_box",
    "show_mask",
    "show_points",
]


def get_preprocess_shape(
    oldh: int, oldw: int, long_side_length: int
) -> tuple[int, int]:
    """Compute resized ``(new_h, new_w)`` preserving aspect ratio for ``long_side_length``."""
    scale = float(long_side_length) / float(max(oldh, oldw))
    newh = int(oldh * scale + 0.5)
    neww = int(oldw * scale + 0.5)
    return newh, neww


def show_mask(
    mask: np.ndarray,
    ax: Any,
    random_color: bool = False,
    *,
    default_alpha: float = 0.6,
) -> None:
    """Overlay a 2D segmentation mask onto a Matplotlib axis."""
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30 / 255, 144 / 255, 255 / 255, float(default_alpha)])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(
    coords: np.ndarray,
    labels: np.ndarray,
    ax: Any,
    marker_size: int = 375,
) -> None:
    """Plot positive (green) and negative (red) SAM prompt points onto an axis."""
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(
        pos_points[:, 0],
        pos_points[:, 1],
        color="green",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )
    ax.scatter(
        neg_points[:, 0],
        neg_points[:, 1],
        color="red",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )


def show_box(
    box: Any,
    ax: Any,
    *,
    edgecolor: str = "green",
    lw: float = 2.0,
) -> None:
    """Draw an ``[x1, y1, x2, y2]`` rectangle patch onto a Matplotlib axis."""
    import matplotlib.pyplot as plt

    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(
        plt.Rectangle(
            (x0, y0), w, h, edgecolor=edgecolor, facecolor=(0, 0, 0, 0), lw=lw
        )
    )
