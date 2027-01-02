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
    normalized: set[str] = set()
    if suffixes:
        normalized.add(suffixes[-1])
    if len(suffixes) >= 2:
        normalized.add("".join(suffixes[-2:]))
    return normalized


def is_large_tiff_path(path: str | Path) -> bool:
    return bool(normalize_suffixes(Path(path)) & TIFF_SUFFIXES)


def is_openslide_path(path: str | Path) -> bool:
    return bool(normalize_suffixes(Path(path)) & OPENSLIDE_SUFFIXES)


def _normalize_numeric_array_to_uint8(
    arr: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    use_f64 = arr.dtype in (np.float64, np.int64, np.uint64)
    work = arr.astype(np.float64 if use_f64 else np.float32, copy=False)
    finite_mask = np.isfinite(work)
    if not np.any(finite_mask):
        return np.zeros(arr.shape, dtype=np.uint8)
    finite = work[finite_mask]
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
    span = high - low
    if not np.isfinite(span) or span <= 0.0:
        return np.zeros(arr.shape, dtype=np.uint8)
    if not use_f64 and (
        abs(low) > 1e6
        or abs(high) > 1e6
        or span > 1e30
        or (span < 1e-6 and abs(low) > 1.0)
    ):
        work = arr.astype(np.float64, copy=False)
        finite_mask = np.isfinite(work)
    clean = np.where(finite_mask, work, low)
    clipped = np.clip(clean, low, high)
    scaled = (clipped - low) * (255.0 / span)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _normalize_alpha_to_uint8(alpha: np.ndarray) -> np.ndarray:
    arr = np.asarray(alpha)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if np.issubdtype(arr.dtype, np.floating):
        work = arr.astype(np.float64, copy=False)
        finite_mask = np.isfinite(work)
        if not np.any(finite_mask):
            return np.full(arr.shape, 255, dtype=np.uint8)
        hi = float(work[finite_mask].max())
        lo = float(work[finite_mask].min())
        clean = np.where(finite_mask, work, 0.0)
        if lo >= 0.0 and hi <= 1.0:
            return np.clip(clean * 255.0, 0.0, 255.0).astype(np.uint8)
        if lo >= 0.0 and hi <= 255.0:
            return np.clip(clean, 0.0, 255.0).astype(np.uint8)
        return _normalize_numeric_array_to_uint8(arr)
    if arr.dtype == np.uint16:
        return np.clip(arr.astype(np.float32) * (255.0 / 65535.0), 0.0, 255.0).astype(
            np.uint8
        )
    return _normalize_numeric_array_to_uint8(arr)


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
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = _normalize_numeric_array_to_uint8(arr[..., :3], vmin=vmin, vmax=vmax)
        alpha = _normalize_alpha_to_uint8(arr[..., 3])
        out = np.empty(arr.shape, dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = alpha
        return out
    return _normalize_numeric_array_to_uint8(arr, vmin=vmin, vmax=vmax)


def normalize_pil_mode(image: Image.Image) -> Image.Image:
    """Preserve grayscale/RGB/RGBA/16-bit/float modes without destructive 8-bit clamping."""
    mode = str(getattr(image, "mode", "") or "")
    if mode in {"L", "RGB", "RGBA", "I", "I;16", "I;16L", "I;16B", "F"}:
        return image
    if mode == "P":
        if "transparency" in getattr(image, "info", {}):
            return image.convert("RGBA")
        return image.convert("RGB")
    if mode in {"CMYK", "YCbCr", "LAB", "HSV"}:
        return image.convert("RGB")
    if mode == "1":
        return image.convert("L")
    return image.convert("RGBA")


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
    if mode == "L":
        qimage = QtGui.QImage(
            arr.data,
            width,
            height,
            width,
            QtGui.QImage.Format_Grayscale8,
        )
    elif mode == "RGB":
        qimage = QtGui.QImage(
            arr.data,
            width,
            height,
            width * 3,
            QtGui.QImage.Format_RGB888,
        )
    else:
        qimage = QtGui.QImage(
            arr.data,
            width,
            height,
            width * 4,
            QtGui.QImage.Format_RGBA8888,
        )
    return qimage.copy()


def load_with_pillow(path: Path) -> LargeImageLoadResult:
    with Image.open(path) as image:
        image.load()
        normalized = normalize_pil_mode(image)
        arr = np.asarray(normalized)
        qimage = array_to_qimage(arr)
        channels = int(arr.shape[2]) if arr.ndim == 3 else 1
        meta = LargeImageMetadata(
            backend_name="pillow",
            width=normalized.width,
            height=normalized.height,
            channels=channels,
            dtype=str(arr.dtype),
        )
        return LargeImageLoadResult(qimage=qimage, metadata=meta)
