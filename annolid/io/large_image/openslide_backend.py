from __future__ import annotations

import logging
import math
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
from .common import array_to_qimage, is_openslide_path

logger = logging.getLogger(__name__)


def _parse_positive_float(raw: object) -> float | None:
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0.0 else None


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
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _import_openslide():
        import openslide

        return openslide

    def can_handle(self, path: Path) -> bool:
        if not is_openslide_path(path):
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
        with self._lock:
            if self._closed:
                raise RuntimeError("OpenSlideBackend is closed")
            if self._slide is None:
                if self.path is None:
                    raise ValueError("Backend is not opened")
                openslide = self._import_openslide()
                self._slide = openslide.OpenSlide(str(self.path))
            return self._slide

    def probe(self, path: str | Path | None = None):
        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        temporary = None
        try:
            with self._lock:
                if path is None:
                    slide = self._opened_slide()
                else:
                    temporary = self.open(resolved)
                    slide = temporary._slide
                if slide is None:
                    return None
                props = getattr(slide, "properties", None) or {}
                mpp_x = _parse_positive_float(props.get("openslide.mpp-x"))
                mpp_y = _parse_positive_float(props.get("openslide.mpp-y"))
                unit = "µm" if (mpp_x is not None or mpp_y is not None) else None
                return LargeImageMetadata(
                    backend_name=self.name,
                    width=int(slide.dimensions[0]),
                    height=int(slide.dimensions[1]),
                    channels=4,
                    dtype="uint8",
                    levels=int(slide.level_count),
                    page_count=1,
                    physical_pixel_size_x=mpp_x,
                    physical_pixel_size_y=mpp_y,
                    physical_pixel_unit=unit,
                )
        finally:
            if temporary is not None:
                temporary.close()

    def get_level_count(self) -> int:
        with self._lock:
            slide = self._opened_slide()
            return int(slide.level_count)

    def get_level_shape(self, level: int) -> tuple[int, int]:
        with self._lock:
            slide = self._opened_slide()
            lvl = int(level)
            level_count = int(slide.level_count)
            if lvl < 0 or lvl >= level_count:
                raise IndexError(f"Invalid OpenSlide pyramid level: {level}")
            dims = slide.level_dimensions[lvl]
            return int(dims[0]), int(dims[1])

    def _level_to_level0_origin(
        self, slide, x: int, y: int, level: int
    ) -> tuple[int, int]:
        if level == 0:
            return int(x), int(y)
        level_dims = getattr(slide, "level_dimensions", None)
        if level_dims is not None and 0 <= level < len(level_dims):
            base_w, base_h = level_dims[0]
            lvl_w, lvl_h = level_dims[level]
            if (
                int(lvl_w) > 0
                and int(lvl_h) > 0
                and int(base_w) > 0
                and int(base_h) > 0
            ):
                scale_x = float(base_w) / float(lvl_w)
                scale_y = float(base_h) / float(lvl_h)
                return int(round(float(x) * scale_x)), int(round(float(y) * scale_y))
        downsamples = getattr(slide, "level_downsamples", None)
        if downsamples is not None and 0 <= level < len(downsamples):
            factor = _parse_positive_float(downsamples[level])
            if factor is not None:
                return int(round(float(x) * factor)), int(round(float(y) * factor))
        return int(x), int(y)

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        with self._lock:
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
            if getattr(region, "mode", None) != "RGBA":
                region = region.convert("RGBA")
            return np.asarray(region)

    def get_thumbnail(self, max_size: int = 2048):
        target_max = max(1, int(max_size))
        with self._lock:
            slide = self._opened_slide()
            thumb = slide.get_thumbnail((target_max, target_max))
            if getattr(thumb, "mode", None) != "RGBA":
                thumb = thumb.convert("RGBA")
            return np.asarray(thumb)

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
        with self._lock:
            slide = self._opened_slide()
            levels = (
                int(getattr(slide, "level_count", 1) or 1) if slide is not None else 1
            )
        return LargeImageBackendCapabilities(
            supports_pages=False,
            supports_pyramids=levels > 1,
            supports_region_reads=True,
            supports_label_stack=False,
            supports_metadata_axes=False,
            supports_cache_optimization=False,
        )
