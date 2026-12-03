from __future__ import annotations

import logging
from pathlib import Path
import sys

import numpy as np

from .base import (
    LargeImageBackend,
    LargeImageBackendCapabilities,
    LargeImageLoadResult,
    LargeImageMetadata,
)
from .common import array_to_qimage, is_large_tiff_path

logger = logging.getLogger(__name__)


class OpenSlideBackend(LargeImageBackend):
    name = "openslide"
    DEFAULT_CAPABILITIES = LargeImageBackendCapabilities(
        supports_pages=False,
        supports_pyramids=True,
        supports_region_reads=True,
        supports_label_stack=False,
        supports_metadata_axes=False,
        supports_cache_optimization=False,
    )

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._slide = None

    @staticmethod
    def _import_openslide():
        import openslide

        return openslide

    def can_handle(self, path: Path) -> bool:
        if not is_large_tiff_path(path):
            return False
        try:
            openslide = self._import_openslide()
            return bool(openslide.OpenSlide.detect_format(str(path)))
        except Exception:
            return False

    def open(self, path: Path) -> "OpenSlideBackend":
        openslide = self._import_openslide()
        backend = OpenSlideBackend(path)
        backend._slide = openslide.OpenSlide(str(path))
        return backend

    def _opened_slide(self):
        if self._slide is None:
            if self.path is None:
                raise ValueError("Backend is not opened")
            self._slide = self.open(self.path)._slide
        return self._slide

    def probe(self, path: str | Path | None = None):
        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        temporary = None
        if path is None:
            slide = self._opened_slide()
        else:
            temporary = self.open(resolved)
            slide = temporary._slide
        try:
            if slide is None:
                return None
            return LargeImageMetadata(
                backend_name=self.name,
                width=int(slide.dimensions[0]),
                height=int(slide.dimensions[1]),
                levels=int(slide.level_count),
            )
        finally:
            if temporary is not None:
                temporary.close()

    def get_level_count(self) -> int:
        slide = self._opened_slide()
        return int(slide.level_count)

    def get_level_shape(self, level: int) -> tuple[int, int]:
        slide = self._opened_slide()
        dims = slide.level_dimensions[int(level)]
        return int(dims[0]), int(dims[1])

    def _level_to_level0_origin(
        self, slide, x: int, y: int, level: int
    ) -> tuple[int, int]:
        if level == 0:
            return int(x), int(y)
        downsamples = getattr(slide, "level_downsamples", None)
        if downsamples is not None and 0 <= level < len(downsamples):
            factor = float(downsamples[level])
            return int(round(float(x) * factor)), int(round(float(y) * factor))
        base_w, base_h = slide.level_dimensions[0]
        lvl_w, lvl_h = slide.level_dimensions[level]
        scale_x = float(base_w) / max(1.0, float(lvl_w))
        scale_y = float(base_h) / max(1.0, float(lvl_h))
        return int(round(float(x) * scale_x)), int(round(float(y) * scale_y))

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        slide = self._opened_slide()
        lvl = int(level)
        lvl_w, lvl_h = self.get_level_shape(lvl)
        x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
        x0 = max(0, x_int)
        y0 = max(0, y_int)
        x1 = min(lvl_w, x_int + w_int)
        y1 = min(lvl_h, y_int + h_int)
        width = max(0, x1 - x0)
        height = max(0, y1 - y0)
        if width <= 0 or height <= 0:
            return np.zeros((0, 0, 4), dtype=np.uint8)
        loc_x, loc_y = self._level_to_level0_origin(slide, x0, y0, lvl)
        region = slide.read_region((loc_x, loc_y), lvl, (width, height))
        return np.asarray(region.convert("RGBA"))

    def get_thumbnail(self, max_size: int = 2048):
        slide = self._opened_slide()
        thumb = slide.get_thumbnail((int(max_size), int(max_size)))
        return np.asarray(thumb.convert("RGBA"))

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
        slide = self._slide
        self._slide = None
        if slide is not None:
            close_fn = getattr(slide, "close", None)
            if callable(close_fn):
                close_errors: tuple[type[BaseException], ...] = (
                    OSError,
                    RuntimeError,
                    AttributeError,
                    ValueError,
                )
                openslide_mod = sys.modules.get("openslide")
                openslide_err = getattr(openslide_mod, "OpenSlideError", None)
                if isinstance(openslide_err, type) and issubclass(
                    openslide_err, Exception
                ):
                    close_errors = (*close_errors, openslide_err)
                try:
                    close_fn()
                except close_errors:
                    logger.debug(
                        "Failed to close OpenSlide handle cleanly for %s",
                        self.path,
                        exc_info=True,
                    )

    def capabilities(self) -> LargeImageBackendCapabilities:
        if self.path is None and self._slide is None:
            return self.default_capabilities()
        slide = self._opened_slide()
        levels = int(getattr(slide, "level_count", 1) or 1) if slide is not None else 1
        return LargeImageBackendCapabilities(
            supports_pages=False,
            supports_pyramids=levels > 1,
            supports_region_reads=True,
            supports_label_stack=False,
            supports_metadata_axes=False,
            supports_cache_optimization=False,
        )
