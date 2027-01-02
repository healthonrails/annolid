from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import threading

import numpy as np

from .base import (
    LargeImageBackend,
    LargeImageBackendCapabilities,
    LargeImageLoadResult,
    LargeImageMetadata,
)
from .common import array_to_qimage, is_large_tiff_path, normalize_array_to_uint8

logger = logging.getLogger(__name__)

_MACOS_LIBVIPS_DIRS = ("/opt/homebrew/lib", "/usr/local/lib")
_IMPORT_PYVIPS_LOCK = threading.Lock()
_VIPS_FORMAT_TO_NP_DTYPE = {
    "uchar": np.uint8,
    "char": np.int8,
    "ushort": np.uint16,
    "short": np.int16,
    "uint": np.uint32,
    "int": np.int32,
    "float": np.float32,
    "double": np.float64,
}


def import_pyvips():
    """Import pyvips, adding Homebrew library paths on macOS if needed."""
    with _IMPORT_PYVIPS_LOCK:
        try:
            import pyvips

            return pyvips
        except OSError:
            if sys.platform != "darwin":
                raise
            sys.modules.pop("pyvips", None)
            current = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            parts = [p for p in current.split(":") if p]
            added = False
            for directory in _MACOS_LIBVIPS_DIRS:
                if os.path.exists(os.path.join(directory, "libvips.42.dylib")):
                    if directory not in parts:
                        parts.append(directory)
                        added = True
            if not added:
                raise
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)
            import pyvips

            return pyvips


def _prepare_vips_display_image(image):
    interp = str(getattr(image, "interpretation", "") or "").lower()
    if interp == "cmyk":
        colourspace_fn = getattr(image, "colourspace", None)
        if callable(colourspace_fn):
            try:
                return colourspace_fn("srgb")
            except Exception:
                logger.debug(
                    "Failed converting CMYK pyvips image to sRGB", exc_info=True
                )
    return image


class VipsBackend(LargeImageBackend):
    name = "pyvips"
    DEFAULT_CAPABILITIES = LargeImageBackendCapabilities(
        supports_pages=False,
        supports_pyramids=True,
        supports_region_reads=True,
        supports_label_stack=False,
        supports_metadata_axes=False,
        supports_cache_optimization=True,
    )

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._image = None
        self._level_images: dict[int, object] = {}
        self._level_count_cache: int | None = None
        self._pyramid_mode: str = "none"  # "none" | "subifd" | "page"
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _import_pyvips():
        return import_pyvips()

    def can_handle(self, path: Path) -> bool:
        if not is_large_tiff_path(path):
            return False
        try:
            self._import_pyvips()
            return True
        except Exception:
            return False

    def open(self, path: Path) -> "VipsBackend":
        backend = VipsBackend(path)
        pyvips = backend._import_pyvips()
        backend._image = pyvips.Image.new_from_file(str(path), access="random")
        backend._level_images[0] = backend._image
        return backend

    def _opened_image(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("VipsBackend is closed")
            if self._image is None:
                if self.path is None:
                    raise ValueError("Backend is not opened")
                pyvips = self._import_pyvips()
                self._image = pyvips.Image.new_from_file(
                    str(self.path), access="random"
                )
                self._level_images[0] = self._image
            return self._image

    @staticmethod
    def _vips_int_field(image, field: str) -> int:
        get_typeof = getattr(image, "get_typeof", None)
        get_field = getattr(image, "get", None)
        if not callable(get_typeof) or not callable(get_field):
            return 0
        try:
            if int(get_typeof(field) or 0) <= 0:
                return 0
            return max(0, int(get_field(field) or 0))
        except Exception:
            logger.debug("Could not read pyvips field %s", field, exc_info=True)
            return 0

    def _detect_subifd_count(self, image) -> int:
        return self._vips_int_field(image, "n-subifds")

    def _detect_page_pyramid_levels_locked(self, image) -> int:
        n_pages = self._vips_int_field(image, "n-pages")
        if n_pages <= 1 or self.path is None:
            return 1
        pyvips = self._import_pyvips()
        prev_w = int(image.width)
        prev_h = int(image.height)
        levels = 1
        for page_idx in range(1, n_pages):
            try:
                cand = pyvips.Image.new_from_file(
                    str(self.path), page=page_idx, access="random"
                )
            except Exception:
                logger.debug(
                    "Failed probing pyvips page %d for %s",
                    page_idx,
                    self.path,
                    exc_info=True,
                )
                break
            cw, ch = int(cand.width), int(cand.height)
            prev_aspect = float(prev_w) / max(1.0, float(prev_h))
            cand_aspect = float(cw) / max(1.0, float(ch))
            aspect_delta = (
                abs((cand_aspect / prev_aspect) - 1.0) if prev_aspect > 0.0 else 0.0
            )
            if (
                cw > 0
                and ch > 0
                and cw < prev_w
                and ch < prev_h
                and aspect_delta <= 0.25
            ):
                self._level_images[levels] = cand
                prev_w, prev_h = cw, ch
                levels += 1
            else:
                break
        return levels

    def _level_image(self, level: int = 0):
        lvl = int(level)
        if lvl < 0 or lvl >= self.get_level_count():
            raise IndexError(f"Invalid pyvips pyramid level: {level}")
        if lvl == 0:
            return self._opened_image()
        with self._lock:
            if self._closed:
                raise RuntimeError("VipsBackend is closed")
            cached = self._level_images.get(lvl)
            if cached is not None:
                return cached
            if self.path is None:
                raise ValueError("Backend is not opened")
            pyvips = self._import_pyvips()
            if self._pyramid_mode == "page":
                sub_image = pyvips.Image.new_from_file(
                    str(self.path), page=lvl, access="random"
                )
            else:
                sub_image = pyvips.Image.new_from_file(
                    str(self.path), subifd=lvl - 1, access="random"
                )
            self._level_images[lvl] = sub_image
            return sub_image

    def probe(self, path: str | Path | None = None):
        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        target = self if path is None else self.open(resolved)
        try:
            image = target._opened_image()
            if image is None:
                return None
            return LargeImageMetadata(
                backend_name=self.name,
                width=int(image.width),
                height=int(image.height),
                channels=int(image.bands),
                dtype=str(image.format),
                levels=target.get_level_count(),
            )
        finally:
            if target is not self:
                target.close()

    def get_level_count(self) -> int:
        with self._lock:
            if self._level_count_cache is not None:
                return self._level_count_cache
            if self._image is None and self.path is None:
                return 1
            image = self._opened_image()
            subifds = self._detect_subifd_count(image)
            if subifds > 0:
                self._pyramid_mode = "subifd"
                self._level_count_cache = 1 + subifds
            else:
                page_levels = self._detect_page_pyramid_levels_locked(image)
                if page_levels > 1:
                    self._pyramid_mode = "page"
                    self._level_count_cache = page_levels
                else:
                    self._pyramid_mode = "none"
                    self._level_count_cache = 1
            return self._level_count_cache

    def get_level_shape(self, level: int) -> tuple[int, int]:
        image = self._level_image(level)
        return int(image.width), int(image.height)

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        image = _prepare_vips_display_image(self._level_image(level))
        x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
        x0 = max(0, x_int)
        y0 = max(0, y_int)
        x1 = min(int(image.width), x_int + w_int)
        y1 = min(int(image.height), y_int + h_int)
        width = max(0, x1 - x0)
        height = max(0, y1 - y0)
        if width <= 0 or height <= 0:
            fmt = str(getattr(image, "format", "uchar") or "uchar").lower()
            dtype = _VIPS_FORMAT_TO_NP_DTYPE.get(fmt, np.uint8)
            bands = int(getattr(image, "bands", 1) or 1)
            if bands <= 1:
                return np.zeros((0, 0), dtype=dtype)
            return np.zeros((0, 0, bands), dtype=dtype)
        region = image.crop(x0, y0, width, height)
        return region.numpy()

    def get_thumbnail(self, max_size: int = 2048):
        image = _prepare_vips_display_image(self._opened_image())
        target_max = max(1, int(max_size))
        fmt = str(getattr(image, "format", "uchar") or "uchar").lower()
        if max(int(image.width), int(image.height)) <= target_max:
            arr = np.asarray(image.numpy())
            return arr if fmt == "uchar" else normalize_array_to_uint8(arr)

        # Pick the coarsest pyramid level whose max dimension >= target_max so we
        # never decode full level 0 when a pyramid overview already exists.
        source_image = image
        levels = self.get_level_count()
        if levels > 1:
            for lvl in range(levels - 1, 0, -1):
                try:
                    candidate = _prepare_vips_display_image(self._level_image(lvl))
                except Exception:
                    logger.debug(
                        "Failed loading pyvips level %d for thumbnail",
                        lvl,
                        exc_info=True,
                    )
                    continue
                if max(int(candidate.width), int(candidate.height)) >= target_max:
                    source_image = candidate
                    break
        cur_max = max(1, int(source_image.width), int(source_image.height))
        if fmt == "uchar":
            if cur_max > target_max:
                thumb = source_image.thumbnail_image(
                    target_max, height=target_max, size="down"
                )
                return thumb.numpy()
            return np.asarray(source_image.numpy())
        # Preserve full dynamic range for 16-bit/float microscopy images before uint8 conversion.
        if cur_max > target_max:
            scale = float(target_max) / float(cur_max)
            source_image = source_image.resize(scale)
        return normalize_array_to_uint8(np.asarray(source_image.numpy()))

    def load(self, path: str | Path | None = None) -> LargeImageLoadResult:
        if path is not None:
            opened = self.open(Path(path))
            try:
                metadata = opened.probe()
                thumbnail = opened.get_thumbnail()
            finally:
                opened.close()
        else:
            metadata = self.probe()
            thumbnail = self.get_thumbnail()
        return LargeImageLoadResult(
            qimage=array_to_qimage(np.asarray(thumbnail)),
            metadata=metadata,
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._level_images.clear()
            self._image = None
            self._level_count_cache = None
            self._pyramid_mode = "none"

    def capabilities(self) -> LargeImageBackendCapabilities:
        if self.path is None and self._image is None:
            return self.default_capabilities()
        levels = self.get_level_count()
        return LargeImageBackendCapabilities(
            supports_pages=False,
            supports_pyramids=levels > 1,
            supports_region_reads=True,
            supports_label_stack=False,
            supports_metadata_axes=False,
            supports_cache_optimization=True,
        )
