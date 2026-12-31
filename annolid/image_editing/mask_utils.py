"""Image sizing and mask preprocessing helpers for DreamLite2 editing."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter


def align_size_to_multiple(
    width: int,
    height: int,
    *,
    multiple: int = 32,
    minimum: int = 32,
) -> Tuple[int, int]:
    """Round dimensions to a positive multiple required by DreamLite2 (32 px)."""
    step = max(1, int(multiple))
    floor = max(step, int(minimum))
    w = max(floor, int(round(int(width) / step)) * step)
    h = max(floor, int(round(int(height) / step)) * step)
    return (w, h)


def prepare_edit_mask(
    mask_image: Image.Image,
    target_size: Tuple[int, int],
    *,
    dilate_px: int = 0,
    feather_px: int = 0,
    threshold: int = 127,
) -> Image.Image:
    """Return an ``L``-mode edit mask (white = edit, black = keep) sized to ``target_size``."""
    mask = mask_image.convert("L")
    if mask.size != target_size:
        mask = mask.resize(target_size, Image.Resampling.NEAREST)

    arr = np.asarray(mask, dtype=np.uint8)
    binary = np.where(arr > int(threshold), 255, 0).astype(np.uint8)
    out = Image.fromarray(binary, mode="L")

    dilate = max(0, int(dilate_px))
    if dilate > 0:
        kernel = dilate * 2 + 1
        out = out.filter(ImageFilter.MaxFilter(size=kernel))

    feather = max(0, int(feather_px))
    if feather > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(feather)))

    return out


def composite_inpaint_result(
    original: Image.Image,
    edited: Image.Image,
    mask_l: Image.Image,
) -> Image.Image:
    """Blend ``edited`` onto ``original`` strictly through ``mask_l`` (white = edited)."""
    base = original.convert("RGB")
    fg = edited.convert("RGB")
    if fg.size != base.size:
        fg = fg.resize(base.size, Image.Resampling.LANCZOS)
    alpha = mask_l.convert("L")
    if alpha.size != base.size:
        alpha = alpha.resize(base.size, Image.Resampling.BILINEAR)
    return Image.composite(fg, base, alpha)


__all__ = [
    "align_size_to_multiple",
    "composite_inpaint_result",
    "prepare_edit_mask",
]
