from __future__ import annotations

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

_MACOS_LIBVIPS_DIRS = ("/opt/homebrew/lib", "/usr/local/lib")


def import_pyvips():
    """Import pyvips, adding Homebrew library paths on macOS if needed."""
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
            if self._image is None:
                if self.path is None:
                    raise ValueError("Backend is not opened")
                pyvips = self._import_pyvips()
                self._image = pyvips.Image.new_from_file(
                    str(self.path), access="random"
                )
                self._level_images[0] = self._image
            return self._image

    def _detect_subifd_count(self, image) -> int:
        get_typeof = getattr(image, "get_typeof", None)
        get_field = getattr(image, "get", None)
        if not callable(get_typeof) or not callable(get_field):
            return 0
        try:
            if int(get_typeof("n-subifds") or 0) <= 0:
                return 0
            count = int(get_field("n-subifds") or 0)
            return max(0, count)
        except Exception:
            return 0

    def _level_image(self, level: int = 0):
        lvl = int(level)
        if lvl < 0 or lvl >= self.get_level_count():
            raise IndexError(f"Invalid pyvips pyramid level: {level}")
        if lvl == 0:
            return self._opened_image()
        with self._lock:
            cached = self._level_images.get(lvl)
            if cached is not None:
                return cached
            if self.path is None:
                raise ValueError("Backend is not opened")
            pyvips = self._import_pyvips()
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
            self._level_count_cache = 1 + subifds
            return self._level_count_cache

    def get_level_shape(self, level: int) -> tuple[int, int]:
        image = self._level_image(level)
        return int(image.width), int(image.height)

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        image = self._level_image(level)
        x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
        x0 = max(0, x_int)
        y0 = max(0, y_int)
        x1 = min(int(image.width), x_int + w_int)
        y1 = min(int(image.height), y_int + h_int)
        width = max(0, x1 - x0)
        height = max(0, y1 - y0)
        if width <= 0 or height <= 0:
            return np.zeros((0, 0, int(image.bands)), dtype=np.uint8)
        region = image.crop(x0, y0, width, height)
        return region.numpy()

    def get_thumbnail(self, max_size: int = 2048):
        image = self._opened_image()
        target_max = max(1, int(max_size))
        fmt = str(getattr(image, "format", "uchar") or "uchar").lower()
        if max(int(image.width), int(image.height)) <= target_max:
            arr = np.asarray(image.numpy())
            return arr if fmt == "uchar" else normalize_array_to_uint8(arr)
        if fmt == "uchar":
            thumb = image.thumbnail_image(target_max, height=target_max, size="down")
            return thumb.numpy()
        # Preserve full dynamic range for 16-bit/float microscopy images:
        # libvips.thumbnail_image() downcasts directly to uchar (turning 12-bit/float
        # intensities near-black), so pick the coarsest sufficient pyramid level and
        # resize in native precision before normalizing to uint8.
        source_image = image
        levels = self.get_level_count()
        if levels > 1:
            for lvl in range(levels - 1, 0, -1):
                try:
                    candidate = self._level_image(lvl)
                except Exception:
                    continue
                if max(int(candidate.width), int(candidate.height)) >= target_max:
                    source_image = candidate
                    break
        cur_max = max(1, int(source_image.width), int(source_image.height))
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
            self._level_images.clear()
            self._image = None
            self._level_count_cache = None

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
