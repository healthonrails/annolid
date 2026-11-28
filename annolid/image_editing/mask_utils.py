"""Model-agnostic image and mask preprocessing helpers for image editing."""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter


def align_size_to_multiple(
    width: int,
    height: int,
    *,
    multiple: int = 8,
    minimum: int = 8,
) -> Tuple[int, int]:
    """Round dimensions to a positive multiple required by latent diffusion models."""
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


def mask_to_openai_rgba_png(mask_l: Image.Image) -> bytes:
    """Encode an ``L`` mask (white = edit) as OpenAI-compatible RGBA PNG (alpha=0 = edit)."""
    arr = np.asarray(mask_l.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # OpenAI /images/edits treats transparent pixels (alpha == 0) as editable regions.
    rgba[..., 3] = 255 - arr
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def pil_to_png_bytes(image: Image.Image, *, mode: str = "RGB") -> bytes:
    """Encode a PIL image to PNG bytes."""
    buf = io.BytesIO()
    image.convert(mode).save(buf, format="PNG")
    return buf.getvalue()


__all__ = [
    "align_size_to_multiple",
    "composite_inpaint_result",
    "mask_to_openai_rgba_png",
    "pil_to_png_bytes",
    "prepare_edit_mask",
]
