from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .base import LargeImageLoadResult, LargeImageMetadata

if TYPE_CHECKING:
    from qtpy import QtGui


TIFF_SUFFIXES = {".tif", ".tiff", ".ome.tif", ".ome.tiff", ".btf", ".tf8"}
OPENSLIDE_NATIVE_SUFFIXES = {
    ".svs",
    ".ndpi",
    ".vms",
    ".vmu",
    ".scn",
    ".mrxs",
    ".svslide",
    ".bif",
    ".qptiff",
}
OPENSLIDE_SUFFIXES = TIFF_SUFFIXES | OPENSLIDE_NATIVE_SUFFIXES


def normalize_suffixes(path: Path) -> set[str]:
    suffixes = [s.lower() for s in path.suffixes]
    normalized = set(suffixes)
    if len(suffixes) >= 2:
        normalized.add("".join(suffixes[-2:]))
    return normalized


def is_large_tiff_path(path: str | Path) -> bool:
    return bool(normalize_suffixes(Path(path)) & TIFF_SUFFIXES)


def is_openslide_path(path: str | Path) -> bool:
    return bool(normalize_suffixes(Path(path)) & OPENSLIDE_SUFFIXES)


def normalize_array_to_uint8(
    array: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    arr = np.asarray(array)
    if arr.dtype == np.uint8 and vmin is None and vmax is None:
        return arr
    if arr.dtype == np.bool_ and vmin is None and vmax is None:
        return arr.astype(np.uint8) * 255
    arr_f32 = arr.astype(np.float32)
    finite_mask = np.isfinite(arr_f32)
    if not np.any(finite_mask):
        return np.zeros(arr.shape, dtype=np.uint8)
    finite = arr_f32[finite_mask]
    low = (
        float(vmin)
        if vmin is not None and np.isfinite(float(vmin))
        else float(finite.min())
    )
    high = (
        float(vmax)
        if vmax is not None and np.isfinite(float(vmax))
        else float(finite.max())
    )
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    clean = np.where(finite_mask, arr_f32, low)
    return np.clip((clean - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def array_to_qimage(
    array: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> QtGui.QImage:
    from qtpy import QtGui

    arr = np.asarray(array)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim == 2:
        mode = "L"
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    else:
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    if width <= 0 or height <= 0:
        return QtGui.QImage()

    arr = np.ascontiguousarray(normalize_array_to_uint8(arr, vmin=vmin, vmax=vmax))
    buffer = arr.tobytes()
    if mode == "L":
        qimage = QtGui.QImage(
            buffer,
            width,
            height,
            width,
            QtGui.QImage.Format_Grayscale8,
        )
    elif mode == "RGB":
        qimage = QtGui.QImage(
            buffer,
            width,
            height,
            width * 3,
            QtGui.QImage.Format_RGB888,
        )
    else:
        qimage = QtGui.QImage(
            buffer,
            width,
            height,
            width * 4,
            QtGui.QImage.Format_RGBA8888,
        )
    return qimage.copy()


def load_with_pillow(path: Path) -> LargeImageLoadResult:
    with Image.open(path) as image:
        image.load()
        if image.mode not in {"L", "RGB", "RGBA"}:
            image = image.convert("RGBA")
        qimage = array_to_qimage(np.asarray(image))
        meta = LargeImageMetadata(
            backend_name="pillow",
            width=image.width,
            height=image.height,
            channels=len(image.getbands()),
            dtype="uint8",
        )
        return LargeImageLoadResult(qimage=qimage, metadata=meta)
