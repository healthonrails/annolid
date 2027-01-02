from __future__ import annotations

from collections import OrderedDict
import html
import logging
import math
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from .base import (
    LargeImageBackend,
    LargeImageBackendCapabilities,
    LargeImageLoadResult,
    LargeImageMetadata,
)
from .common import array_to_qimage, is_large_tiff_path, normalize_array_to_uint8

logger = logging.getLogger(__name__)

DEFAULT_MAX_CACHED_PAGES = 8
DEFAULT_MAX_CACHED_LEVELS = 2
DEFAULT_MAX_LEVEL_CACHE_BYTES = 128 * 1024 * 1024
_STACK_AXES = ("Q", "I", "T", "Z")


def _extract_physical_pixel_metadata(
    tif,
) -> tuple[Optional[float], Optional[float], Optional[str]]:
    unit = None
    size_x = None
    size_y = None
    try:
        ome_meta = getattr(tif, "ome_metadata", None)
        if isinstance(ome_meta, str) and (
            "PhysicalSizeX" in ome_meta or "PhysicalSizeY" in ome_meta
        ):
            import re

            match_x = re.search(r'PhysicalSizeX="([^"]+)"', ome_meta)
            match_y = re.search(r'PhysicalSizeY="([^"]+)"', ome_meta)
            match_unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', ome_meta) or (
                re.search(r'PhysicalSizeYUnit="([^"]+)"', ome_meta)
            )
            if match_x:
                val_x = float(match_x.group(1))
                if math.isfinite(val_x) and val_x > 0.0:
                    size_x = val_x
            if match_y:
                val_y = float(match_y.group(1))
                if math.isfinite(val_y) and val_y > 0.0:
                    size_y = val_y
            if match_unit:
                raw_unit = html.unescape(match_unit.group(1)).strip()
                if raw_unit:
                    unit = raw_unit
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Could not parse OME physical pixel metadata", exc_info=True)
    return size_x, size_y, unit


def _is_missing_codec_error(exc: Exception) -> bool:
    message = str(exc or "").lower()
    return "imagecodecs" in message or "requires the 'imagecodecs' package" in message


def _is_memmap_backed(arr: Any) -> bool:
    current = arr
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            isinstance(current, np.memmap)
            or getattr(current, "_mmap", None) is not None
        ):
            return True
        current = getattr(current, "base", None)
    return False


def _normalize_tiff_array_axes(
    arr: np.ndarray, axes: str = "", *, page_index: int = 0
) -> np.ndarray:
    normalized = np.asarray(arr)
    raw_axes = str(axes or "").upper()
    page_used = False

    if (
        raw_axes
        and len(raw_axes) == normalized.ndim
        and "Y" in raw_axes
        and "X" in raw_axes
    ):
        keep_axes: list[str] = []
        indexer: list[Any] = []
        for dim_idx, ax in enumerate(raw_axes):
            dim_size = int(normalized.shape[dim_idx])
            if ax in {"Y", "X", "C", "S"}:
                indexer.append(slice(None))
                keep_axes.append(ax)
            elif ax in _STACK_AXES and not page_used and dim_size > 1:
                indexer.append(min(max(0, int(page_index)), dim_size - 1))
                page_used = True
            else:
                indexer.append(0)
        if len(keep_axes) < normalized.ndim:
            normalized = normalized[tuple(indexer)]
        rem_axes = "".join(keep_axes)
        if normalized.ndim == 3:
            c_axis = "S" if "S" in rem_axes else ("C" if "C" in rem_axes else "")
            if c_axis and "Y" in rem_axes and "X" in rem_axes:
                perm = (
                    rem_axes.index("Y"),
                    rem_axes.index("X"),
                    rem_axes.index(c_axis),
                )
                if perm != (0, 1, 2):
                    normalized = np.transpose(normalized, perm)
        elif normalized.ndim == 2 and rem_axes == "XY":
            normalized = np.transpose(normalized, (1, 0))
    else:
        while normalized.ndim > 3:
            dim_size = int(normalized.shape[0])
            if not page_used and dim_size > 1:
                idx = min(max(0, int(page_index)), dim_size - 1)
                page_used = True
            else:
                idx = 0
            normalized = normalized[idx]
        trimmed_axes = raw_axes[-normalized.ndim :] if raw_axes else ""
        if normalized.ndim == 3:
            if trimmed_axes[:1] in {"S", "C"}:
                normalized = np.moveaxis(normalized, 0, -1)
            elif (
                not trimmed_axes
                and normalized.shape[0] in (3, 4)
                and normalized.shape[-1] not in (3, 4)
            ):
                normalized = np.moveaxis(normalized, 0, -1)

    if normalized.ndim == 3 and normalized.shape[-1] == 1:
        normalized = normalized[:, :, 0]

    # Detach views that would otherwise pin a much larger decoded stack in RAM.
    if (
        normalized.base is not None
        and not _is_memmap_backed(normalized)
        and int(getattr(normalized.base, "nbytes", 0)) > int(normalized.nbytes)
    ):
        normalized = np.array(normalized, copy=True)
    return normalized


class TiffFileBackend(LargeImageBackend):
    name = "tifffile"
    DEFAULT_CAPABILITIES = LargeImageBackendCapabilities(
        supports_pages=True,
        supports_pyramids=True,
        supports_region_reads=True,
        supports_label_stack=True,
        supports_metadata_axes=True,
        supports_cache_optimization=True,
    )

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_cached_pages: int = DEFAULT_MAX_CACHED_PAGES,
        max_cached_levels: int = DEFAULT_MAX_CACHED_LEVELS,
        max_level_cache_bytes: int = DEFAULT_MAX_LEVEL_CACHE_BYTES,
    ):
        self.path = Path(path) if path is not None else None
        self._metadata_cache: Optional[LargeImageMetadata] = None
        self._level_shapes_cache: dict[int, tuple[int, int]] = {}
        self._page_shapes_cache: dict[int, tuple[int, int]] = {}
        self._level_memmap_cache: dict[int, np.ndarray] = {}
        self._raw_level_memmap_cache: dict[int, np.ndarray] = {}
        self._level_zarr_cache: dict[int, tuple[Any, Any, str]] = {}
        self._level_array_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._active_page_index: int = 0
        self._max_cached_pages: int = max(1, int(max_cached_pages))
        self._max_cached_levels: int = max(1, int(max_cached_levels))
        self._max_level_cache_bytes: int = max(0, int(max_level_cache_bytes))
        self._page_array_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._closed = False
        self._memmap_failure_logged_levels: set[int] = set()
        self._zarr_failed_levels: set[int] = set()
        self._tile_read_failed_levels: set[int] = set()

    def can_handle(self, path: Path) -> bool:
        if not is_large_tiff_path(path):
            return False
        try:
            import tifffile  # noqa: F401

            return True
        except Exception:
            return False

    def open(self, path: Path) -> "TiffFileBackend":
        return TiffFileBackend(path)

    def _require_path(self) -> Path:
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("TiffFileBackend is closed")
            if self.path is None:
                raise ValueError("Backend is not opened")
            return self.path

    @staticmethod
    def _series_level(series: Any, level: int = 0) -> Any:
        levels = list(getattr(series, "levels", []) or [])
        if not levels:
            if level != 0:
                raise IndexError(f"Invalid TIFF pyramid level: {level}")
            return series
        if level < 0 or level >= len(levels):
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        return levels[level]

    @staticmethod
    def _series_axes(series: Any, level: int = 0) -> str:
        target = TiffFileBackend._series_level(series, level=level)
        return str(getattr(target, "axes", "") or "")

    @classmethod
    def _normalized_shape_and_axes(
        cls, series: Any, level: int = 0
    ) -> tuple[tuple[int, ...], str]:
        target = cls._series_level(series, level=level)
        shape = tuple(int(v) for v in getattr(target, "shape", ()) or ())
        axes = str(getattr(target, "axes", "") or "").upper()
        if axes and len(axes) == len(shape) and "Y" in axes and "X" in axes:
            keep = [
                (shape[i], ax)
                for i, ax in enumerate(axes)
                if ax in {"Y", "X", "C", "S"}
            ]
            shape = tuple(v for v, _ in keep)
            axes = "".join(ax for _, ax in keep)
            if len(shape) == 3:
                c_ax = "S" if "S" in axes else ("C" if "C" in axes else "")
                if c_ax and "Y" in axes and "X" in axes:
                    yi, xi, ci = axes.index("Y"), axes.index("X"), axes.index(c_ax)
                    shape = (shape[yi], shape[xi], shape[ci])
                    axes = f"YX{c_ax}"
            elif len(shape) == 2 and axes == "XY":
                shape = (shape[1], shape[0])
                axes = "YX"
            return shape, axes
        while len(shape) > 3:
            shape = shape[1:]
            if axes:
                axes = axes[-len(shape) :]
        if axes and len(axes) > len(shape):
            axes = axes[-len(shape) :]
        if len(shape) == 3:
            if axes[:1] in {"S", "C"} or (
                not axes and shape[0] in (3, 4) and shape[-1] not in (3, 4)
            ):
                shape = (shape[1], shape[2], shape[0])
                if len(axes) == 3:
                    axes = axes[1] + axes[2] + axes[0]
        return shape, axes

    @classmethod
    def _normalized_shape(cls, series: Any, level: int = 0) -> tuple[int, ...]:
        shape, _axes = cls._normalized_shape_and_axes(series, level=level)
        return shape

    @classmethod
    def _normalized_level_shape(cls, series: Any, level: int = 0) -> tuple[int, int]:
        shape, axes = cls._normalized_shape_and_axes(series, level=level)
        if axes and len(axes) == len(shape):
            if "Y" in axes and "X" in axes:
                height = int(shape[axes.index("Y")])
                width = int(shape[axes.index("X")])
                return width, height
        if len(shape) == 3 and shape[-1] in (3, 4):
            height = int(shape[0])
            width = int(shape[1])
        elif len(shape) >= 2:
            height = int(shape[-2])
            width = int(shape[-1])
        elif len(shape) == 1:
            height = int(shape[0])
            width = int(shape[0])
        else:
            width = 0
            height = 0
        return width, height

    @classmethod
    def _series_stack_page_axis(
        cls, series: Any, level: int = 0
    ) -> tuple[int, int] | None:
        target = cls._series_level(series, level=level)
        shape = tuple(int(v) for v in getattr(target, "shape", ()) or ())
        axes = str(getattr(target, "axes", "") or "").upper()
        if not shape or not axes or len(shape) != len(axes):
            return None
        for axis_name in ("Q", "I", "T", "Z"):
            axis_index = axes.find(axis_name)
            if axis_index >= 0 and int(shape[axis_index]) > 1:
                return axis_index, int(shape[axis_index])
        return None

    def _page_stack_enabled(self) -> bool:
        metadata = self.probe()
        if metadata is None:
            return False
        return int(metadata.page_count or 1) > 1 and int(metadata.levels or 1) <= 1

    def _page_array(self, page_index: int) -> np.ndarray:
        normalized_page = max(0, int(page_index))
        with self._cache_lock:
            cached = self._page_array_cache.get(normalized_page)
            if cached is not None:
                self._page_array_cache.move_to_end(normalized_page)
                return cached
        import tifffile

        path = self._require_path()
        page_axes = ""
        with tifffile.TiffFile(path) as tif:
            series_list = list(getattr(tif, "series", []) or [])
            series = series_list[0] if series_list else None
            stack_axis = (
                self._series_stack_page_axis(series, level=0)
                if series is not None
                else None
            )
            series_axes = (
                self._series_axes(series, level=0) if series is not None else ""
            )
            if stack_axis is not None and (
                len(tif.pages) <= 1 or len(tif.pages) != int(stack_axis[1])
            ):
                axis_index = int(stack_axis[0])
                arr = self._series_page_array_from_stack(
                    series, normalized_page, axis_index=axis_index
                )
                if series_axes and 0 <= axis_index < len(series_axes):
                    page_axes = series_axes[:axis_index] + series_axes[axis_index + 1 :]
                else:
                    page_axes = series_axes
            else:
                page = tif.pages[normalized_page]
                page_axes = str(getattr(page, "axes", "") or "")
                try:
                    arr = np.asarray(page.asarray())
                except Exception as exc:
                    if not _is_missing_codec_error(exc):
                        raise
                    arr = self._page_array_with_pillow(normalized_page)
        arr = _normalize_tiff_array_axes(arr, page_axes)
        with self._cache_lock:
            self._page_array_cache[normalized_page] = arr
            self._page_array_cache.move_to_end(normalized_page)
            while len(self._page_array_cache) > self._max_cached_pages or (
                self._max_level_cache_bytes > 0
                and len(self._page_array_cache) > 1
                and sum(
                    int(getattr(item, "nbytes", 0))
                    for item in self._page_array_cache.values()
                )
                > self._max_level_cache_bytes
            ):
                self._page_array_cache.popitem(last=False)
        return arr

    def _raw_memmap_level_array(self, level: int = 0) -> np.ndarray | None:
        lvl = int(level)
        if lvl < 0:
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("TiffFileBackend is closed")
            cached = self._raw_level_memmap_cache.get(lvl)
            if cached is not None:
                return cached
        path = self._require_path()
        try:
            raw_mm = __import__("tifffile").memmap(path, series=0, level=lvl)
            arr = raw_mm if isinstance(raw_mm, np.ndarray) else np.asarray(raw_mm)
        except Exception as exc:
            with self._cache_lock:
                first_failure = lvl not in self._memmap_failure_logged_levels
                if first_failure:
                    self._memmap_failure_logged_levels.add(lvl)
            if first_failure:
                logger.info(
                    "Large TIFF tifffile memmap unavailable path=%s level=%d reason=%s",
                    str(path),
                    lvl,
                    str(exc),
                )
            return None
        duplicate_mmaps: list[Any] = []
        with self._cache_lock:
            if self._closed:
                duplicate_mmaps = self._collect_memmap_handles([arr])
                arr = None  # type: ignore[assignment]
            else:
                existing = self._raw_level_memmap_cache.get(lvl)
                if existing is not None:
                    duplicate_mmaps = self._collect_memmap_handles([arr])
                    arr = existing
                else:
                    self._raw_level_memmap_cache[lvl] = arr
        for mmap_obj in duplicate_mmaps:
            close_fn = getattr(mmap_obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (BufferError, OSError, RuntimeError, ValueError):
                    pass
        if arr is None:
            raise RuntimeError("TiffFileBackend is closed")
        return arr

    def _series_page_array_from_stack(
        self, series: Any, page_index: int, *, axis_index: int
    ) -> np.ndarray:
        arr = self._raw_memmap_level_array(level=0)
        if arr is None:
            target = self._series_level(series, level=0)
            arr = np.asarray(target.asarray())
        if axis_index < 0 or axis_index >= arr.ndim:
            raise IndexError(f"Invalid stack axis: {axis_index}")
        if page_index < 0 or page_index >= int(arr.shape[axis_index]):
            raise IndexError(f"Invalid TIFF page index: {page_index}")
        return np.take(arr, indices=int(page_index), axis=axis_index)

    def _page_array_with_pillow(self, page_index: int) -> np.ndarray:
        path = self._require_path()
        with Image.open(path) as image:
            try:
                image.seek(max(0, int(page_index)))
            except EOFError as exc:
                raise IndexError(f"Invalid TIFF page index: {page_index}") from exc
            frame = image.copy()
        return _normalize_tiff_array_axes(np.asarray(frame))

    def _memmap_level_array(
        self, level: int = 0, *, page_index: int = 0
    ) -> np.ndarray | None:
        lvl = int(level)
        if lvl < 0:
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        use_page_key = self.get_page_count() > 1
        with self._cache_lock:
            if not use_page_key:
                cached = self._level_memmap_cache.get(lvl)
                if cached is not None:
                    return cached
        raw_arr = self._raw_memmap_level_array(level=lvl)
        if raw_arr is None:
            return None
        path = self._require_path()
        with __import__("tifffile").TiffFile(path) as tif:
            series = tif.series[0] if tif.series else None
            axes = self._series_axes(series, level=lvl) if series is not None else ""
        arr = _normalize_tiff_array_axes(raw_arr, axes, page_index=page_index)
        if not use_page_key:
            with self._cache_lock:
                self._level_memmap_cache[lvl] = arr
        return arr

    def _invalidate_zarr_level(self, level: int) -> None:
        removed_store = None
        with self._cache_lock:
            self._zarr_failed_levels.add(level)
            entry = self._level_zarr_cache.pop(level, None)
            if entry is not None:
                removed_store = entry[0]
        if removed_store is not None:
            close_fn = getattr(removed_store, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (OSError, RuntimeError, ValueError):
                    logger.debug("Failed closing invalidated zarr store", exc_info=True)

    def _zarr_level_entry(self, level: int = 0) -> tuple[Any, str] | None:
        lvl = int(level)
        if lvl < 0:
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("TiffFileBackend is closed")
            if lvl in self._zarr_failed_levels:
                return None
            cached = self._level_zarr_cache.get(lvl)
            if cached is not None:
                return cached[1], cached[2]
        path = self._require_path()
        store = None
        try:
            import tifffile
            import zarr

            with tifffile.TiffFile(path) as tif:
                series = tif.series[0] if tif.series else None
                axes = (
                    self._series_axes(series, level=lvl) if series is not None else ""
                )
            store = tifffile.imread(path, series=0, level=lvl, aszarr=True)
            z_obj = zarr.open(store, mode="r")
            if not hasattr(z_obj, "shape"):
                keys = (str(lvl), "0") if lvl == 0 else (str(lvl),)
                sub = None
                for key in keys:
                    try:
                        cand = z_obj[key]
                        if hasattr(cand, "shape"):
                            sub = cand
                            break
                    except (KeyError, IndexError, TypeError):
                        continue
                if sub is None:
                    raise TypeError("Opened zarr store is not an array")
                z_arr = sub
            else:
                z_arr = z_obj
        except IndexError:
            if store is not None:
                close_fn = getattr(store, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except (OSError, RuntimeError, ValueError):
                        pass
            raise
        except Exception as exc:
            if store is not None:
                close_fn = getattr(store, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except (OSError, RuntimeError, ValueError):
                        pass
            with self._cache_lock:
                self._zarr_failed_levels.add(lvl)
            logger.debug(
                "Large TIFF tifffile zarr chunk reader unavailable path=%s level=%d reason=%s",
                str(path),
                lvl,
                str(exc),
            )
            return None
        with self._cache_lock:
            if self._closed:
                close_fn = getattr(store, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except (OSError, RuntimeError, ValueError):
                        pass
                raise RuntimeError("TiffFileBackend is closed")
            existing = self._level_zarr_cache.get(lvl)
            if existing is not None:
                close_fn = getattr(store, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except (OSError, RuntimeError, ValueError):
                        pass
                return existing[1], existing[2]
            self._level_zarr_cache[lvl] = (store, z_arr, axes)
            return z_arr, axes

    def _build_zarr_spatial_index(
        self,
        raw_shape: tuple[int, ...],
        raw_axes: str,
        *,
        y_slice: slice,
        x_slice: slice,
        page_index: int = 0,
    ) -> tuple[tuple[Any, ...], str, int, int, int | None] | None:
        if len(raw_shape) < 2:
            return None
        axes_upper = str(raw_axes or "").upper()
        if (
            axes_upper
            and len(axes_upper) == len(raw_shape)
            and "Y" in axes_upper
            and "X" in axes_upper
        ):
            y_idx = axes_upper.index("Y")
            x_idx = axes_upper.index("X")
            c_idx = (
                axes_upper.index("S")
                if "S" in axes_upper
                else (axes_upper.index("C") if "C" in axes_upper else None)
            )
            indexer: list[Any] = []
            out_axes: list[str] = []
            page_used = False
            for i, ax in enumerate(axes_upper):
                if i == y_idx:
                    indexer.append(y_slice)
                    out_axes.append("Y")
                elif i == x_idx:
                    indexer.append(x_slice)
                    out_axes.append("X")
                elif c_idx is not None and i == c_idx:
                    indexer.append(slice(None))
                    out_axes.append(ax)
                elif ax in _STACK_AXES and not page_used and raw_shape[i] > 1:
                    indexer.append(min(max(0, int(page_index)), raw_shape[i] - 1))
                    page_used = True
                else:
                    indexer.append(0)
            return tuple(indexer), "".join(out_axes), y_idx, x_idx, c_idx

        prefix_dims = max(0, len(raw_shape) - 3)
        tail_shape = raw_shape[prefix_dims:]
        tail_axes = axes_upper[-len(tail_shape) :] if axes_upper else ""
        if len(tail_shape) == 3 and (
            tail_axes[:1] in {"S", "C"}
            or (
                not tail_axes
                and tail_shape[0] in (3, 4)
                and tail_shape[-1] not in (3, 4)
            )
        ):
            y_rel, x_rel, c_rel = 1, 2, 0
        elif len(tail_shape) == 3 and tail_shape[-1] in (3, 4):
            y_rel, x_rel, c_rel = 0, 1, 2
        elif len(tail_shape) >= 2:
            y_rel, x_rel = len(tail_shape) - 2, len(tail_shape) - 1
            c_rel = (
                (set(range(len(tail_shape))) - {y_rel, x_rel}).pop()
                if len(tail_shape) == 3
                else None
            )
        else:
            return None

        prefix_idx: list[Any] = []
        page_used = False
        for i in range(prefix_dims):
            if not page_used and raw_shape[i] > 1:
                prefix_idx.append(min(max(0, int(page_index)), raw_shape[i] - 1))
                page_used = True
            else:
                prefix_idx.append(0)
        index = prefix_idx + [slice(None)] * len(tail_shape)
        index[prefix_dims + y_rel] = y_slice
        index[prefix_dims + x_rel] = x_slice
        return (
            tuple(index),
            tail_axes,
            prefix_dims + y_rel,
            prefix_dims + x_rel,
            (prefix_dims + c_rel) if c_rel is not None else None,
        )

    def _read_region_via_zarr(
        self, x: int, y: int, w: int, h: int, level: int = 0, *, page_index: int = 0
    ) -> np.ndarray | None:
        entry = self._zarr_level_entry(level=level)
        if entry is None:
            return None
        z_arr, axes = entry
        raw_shape = tuple(int(v) for v in getattr(z_arr, "shape", ()) or ())
        layout = self._build_zarr_spatial_index(
            raw_shape,
            axes,
            y_slice=slice(None),
            x_slice=slice(None),
            page_index=page_index,
        )
        if layout is None:
            return None
        _dummy_idx, out_axes, y_idx, x_idx, c_idx = layout
        img_h = int(raw_shape[y_idx])
        img_w = int(raw_shape[x_idx])
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(int(x + w), img_w)
        y1 = min(int(y + h), img_h)
        if x1 <= x0 or y1 <= y0:
            if c_idx is not None and int(raw_shape[c_idx]) > 1:
                return np.zeros((0, 0, int(raw_shape[c_idx])), dtype=z_arr.dtype)
            return np.zeros((0, 0), dtype=z_arr.dtype)

        sliced_layout = self._build_zarr_spatial_index(
            raw_shape,
            axes,
            y_slice=slice(y0, y1),
            x_slice=slice(x0, x1),
            page_index=page_index,
        )
        if sliced_layout is None:
            return None
        idx_tuple = sliced_layout[0]
        try:
            with self._cache_lock:
                if self._closed:
                    raise RuntimeError("TiffFileBackend is closed")
                chunk = np.asarray(z_arr[idx_tuple])
        except Exception as exc:
            if self._closed and isinstance(exc, RuntimeError):
                raise
            self._invalidate_zarr_level(int(level))
            logger.debug(
                "Large TIFF zarr chunk read failed path=%s level=%d reason=%s",
                str(self.path),
                int(level),
                str(exc),
            )
            return None
        return _normalize_tiff_array_axes(chunk, out_axes)

    def _read_region_via_tiles(
        self, x: int, y: int, w: int, h: int, level: int = 0
    ) -> np.ndarray | None:
        with self._cache_lock:
            if level in self._tile_read_failed_levels:
                return None
        path = self._require_path()
        try:
            import tifffile

            with tifffile.TiffFile(path) as tif:
                series = tif.series[0] if tif.series else None
                if series is None:
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                target = self._series_level(series, level=level)
                pages = list(getattr(target, "pages", []) or [])
                if len(pages) != 1 or pages[0] is None:
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                page = pages[0]
                keyframe = getattr(page, "keyframe", page)
                if not bool(getattr(keyframe, "is_tiled", False)):
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                if getattr(keyframe, "jpegheader", None) is not None and 273 in getattr(
                    page, "tags", {}
                ):
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                shaped = getattr(keyframe, "shaped", None)
                dtype = getattr(keyframe, "dtype", None)
                if (
                    not isinstance(shaped, tuple)
                    or len(shaped) != 5
                    or 0 in shaped
                    or dtype is None
                ):
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                implanes, imdepth, imlength, imwidth, contig_samples = (
                    int(v) for v in shaped
                )
                tile_w = int(getattr(keyframe, "tilewidth", 0) or 0)
                tile_h = int(getattr(keyframe, "tilelength", 0) or 0)
                tile_d = int(getattr(keyframe, "tiledepth", 1) or 1)
                planarconfig = int(getattr(keyframe, "planarconfig", 1) or 1)
                if (
                    imdepth != 1
                    or tile_d != 1
                    or tile_w <= 0
                    or tile_h <= 0
                    or self._normalized_level_shape(series, level=level)
                    != (imwidth, imlength)
                ):
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                if planarconfig == 1 and implanes == 1:
                    channels = contig_samples
                elif (
                    planarconfig == 2 and contig_samples == 1 and implanes in (1, 3, 4)
                ):
                    channels = implanes
                else:
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None
                offsets = getattr(page, "dataoffsets", None)
                bytecounts = getattr(page, "databytecounts", None)
                n_x = (imwidth + tile_w - 1) // tile_w
                n_y = (imlength + tile_h - 1) // tile_h
                expected_tiles = implanes * n_y * n_x
                if (
                    not offsets
                    or not bytecounts
                    or len(offsets) != expected_tiles
                    or len(bytecounts) != expected_tiles
                ):
                    with self._cache_lock:
                        self._tile_read_failed_levels.add(level)
                    return None

                x0 = max(0, int(x))
                y0 = max(0, int(y))
                x1 = min(int(x + w), imwidth)
                y1 = min(int(y + h), imlength)
                if x1 <= x0 or y1 <= y0:
                    if channels > 1:
                        return np.zeros((0, 0, channels), dtype=dtype)
                    return np.zeros((0, 0), dtype=dtype)

                nodata = getattr(keyframe, "nodata", 0)
                fill_value = 0 if nodata is None else nodata
                out_shape = (
                    (y1 - y0, x1 - x0, channels) if channels > 1 else (y1 - y0, x1 - x0)
                )
                out = np.full(out_shape, fill_value, dtype=dtype)

                tx0 = x0 // tile_w
                tx1 = (x1 - 1) // tile_w + 1
                ty0 = y0 // tile_h
                ty1 = (y1 - 1) // tile_h + 1

                decodeargs: dict[str, Any] = {}
                if getattr(keyframe, "compression", 1) in {6, 7, 34892, 33007}:
                    decodeargs["jpegtables"] = getattr(page, "jpegtables", None)
                    decodeargs["jpegheader"] = getattr(keyframe, "jpegheader", None)

                decode_fn = keyframe.decode
                fh = page.parent.filehandle
                for plane_idx in range(implanes):
                    plane_base = plane_idx * n_y * n_x
                    for ty in range(ty0, ty1):
                        row_base = plane_base + ty * n_x
                        for tx in range(tx0, tx1):
                            seg_idx = row_base + tx
                            offset = int(offsets[seg_idx])
                            bytecount = int(bytecounts[seg_idx])
                            if offset <= 0 or bytecount <= 0:
                                continue
                            with fh.lock:
                                fh.seek(offset)
                                raw = fh.read(bytecount)
                            seg_arr, seg_indices, _seg_shape = decode_fn(
                                raw, seg_idx, **decodeargs
                            )
                            if seg_arr is None:
                                continue
                            if seg_arr.ndim != 4 or seg_arr.shape[0] < 1:
                                raise ValueError(
                                    f"Unexpected decoded TIFF tile shape: {seg_arr.shape}"
                                )
                            seg_y = int(seg_indices[2])
                            seg_x = int(seg_indices[3])
                            seg_h = min(int(seg_arr.shape[1]), imlength - seg_y)
                            seg_w = min(int(seg_arr.shape[2]), imwidth - seg_x)
                            iy0 = max(y0, seg_y)
                            iy1 = min(y1, seg_y + seg_h)
                            ix0 = max(x0, seg_x)
                            ix1 = min(x1, seg_x + seg_w)
                            if iy1 <= iy0 or ix1 <= ix0:
                                continue
                            patch = seg_arr[
                                0,
                                iy0 - seg_y : iy1 - seg_y,
                                ix0 - seg_x : ix1 - seg_x,
                                :,
                            ]
                            if channels == 1:
                                out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = patch[
                                    :, :, 0
                                ]
                            elif planarconfig == 1:
                                out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0, :] = patch
                            else:
                                out[
                                    iy0 - y0 : iy1 - y0,
                                    ix0 - x0 : ix1 - x0,
                                    plane_idx,
                                ] = patch[:, :, 0]
                return out
        except IndexError:
            raise
        except Exception as exc:
            with self._cache_lock:
                self._tile_read_failed_levels.add(level)
            logger.debug(
                "Large TIFF direct tile read unavailable path=%s level=%d reason=%s",
                str(path),
                int(level),
                str(exc),
            )
            return None

    def _thumbnail_array_via_zarr(
        self, level: int, max_size: int, *, page_index: int = 0
    ) -> np.ndarray | None:
        entry = self._zarr_level_entry(level=level)
        if entry is None:
            return None
        z_arr, axes = entry
        raw_shape = tuple(int(v) for v in getattr(z_arr, "shape", ()) or ())
        layout = self._build_zarr_spatial_index(
            raw_shape,
            axes,
            y_slice=slice(None),
            x_slice=slice(None),
            page_index=page_index,
        )
        if layout is None:
            return None
        _dummy, out_axes, y_idx, x_idx, _c_idx = layout
        img_h = int(raw_shape[y_idx])
        img_w = int(raw_shape[x_idx])
        target_max = max(1, int(max_size))
        step = (
            max(1, max(img_h, img_w) // (target_max * 2))
            if max(img_h, img_w) >= target_max * 2
            else 1
        )
        sliced_layout = self._build_zarr_spatial_index(
            raw_shape,
            axes,
            y_slice=slice(None, None, step),
            x_slice=slice(None, None, step),
            page_index=page_index,
        )
        if sliced_layout is None:
            return None
        try:
            with self._cache_lock:
                if self._closed:
                    raise RuntimeError("TiffFileBackend is closed")
                sub = np.asarray(z_arr[sliced_layout[0]])
        except Exception as exc:
            if self._closed and isinstance(exc, RuntimeError):
                raise
            self._invalidate_zarr_level(int(level))
            logger.debug(
                "Large TIFF zarr thumbnail read failed path=%s level=%d reason=%s",
                str(self.path),
                int(level),
                str(exc),
            )
            return None
        return _normalize_tiff_array_axes(sub, out_axes)

    def _cache_decoded_level_locked(self, level: int, image: np.ndarray) -> None:
        img_bytes = int(getattr(image, "nbytes", 0))
        if self._max_level_cache_bytes <= 0 or img_bytes > self._max_level_cache_bytes:
            return
        self._level_array_cache[level] = image
        self._level_array_cache.move_to_end(level)
        while len(self._level_array_cache) > self._max_cached_levels or (
            len(self._level_array_cache) > 1
            and sum(
                int(getattr(arr, "nbytes", 0))
                for arr in self._level_array_cache.values()
            )
            > self._max_level_cache_bytes
        ):
            self._level_array_cache.popitem(last=False)

    def _decoded_level_array(
        self, level: int = 0, *, page_index: int = 0
    ) -> np.ndarray:
        lvl = int(level)
        if lvl < 0:
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        use_page_key = self.get_page_count() > 1
        with self._cache_lock:
            if not use_page_key:
                cached = self._level_array_cache.get(lvl)
                if cached is not None:
                    self._level_array_cache.move_to_end(lvl)
                    return cached
        import tifffile

        path = self._require_path()
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            try:
                image = self._select_series_array(
                    series, level=lvl, page_index=page_index
                )
            except Exception as exc:
                if lvl == 0 and _is_missing_codec_error(exc):
                    image = self._page_array_with_pillow(page_index)
                else:
                    raise
        logger.info(
            "Large TIFF tifffile decoded level path=%s level=%d shape=%s",
            str(path),
            lvl,
            "x".join(str(int(v)) for v in image.shape[:2][::-1])
            if getattr(image, "shape", None) is not None and len(image.shape) >= 2
            else "unknown",
        )
        if not use_page_key:
            with self._cache_lock:
                existing = self._level_array_cache.get(lvl)
                if existing is not None:
                    self._level_array_cache.move_to_end(lvl)
                    return existing
                self._cache_decoded_level_locked(lvl, image)
        return image

    def probe(self, path: str | Path | None = None) -> Optional[LargeImageMetadata]:
        import tifffile

        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        if path is None:
            with self._cache_lock:
                if self._closed:
                    raise RuntimeError("TiffFileBackend is closed")
                if self._metadata_cache is not None:
                    return self._metadata_cache
        with tifffile.TiffFile(resolved) as tif:
            series = tif.series[0] if tif.series else None
            axes = str(getattr(series, "axes", "") or "")
            width, height = self._normalized_level_shape(series, level=0)
            shape, norm_axes = self._normalized_shape_and_axes(series, level=0)
            channels = None
            if len(shape) >= 3:
                if shape[-1] in (3, 4):
                    channels = int(shape[-1])
                elif norm_axes and len(norm_axes) == len(shape):
                    for idx, axis in enumerate(norm_axes):
                        if axis in {"C", "S"}:
                            channels = int(shape[idx])
                            break
            levels = len(getattr(series, "levels", []) or [])
            raw_page_count = len(tif.pages)
            stack_axis = (
                self._series_stack_page_axis(series, level=0)
                if series is not None
                else None
            )
            if stack_axis is not None:
                page_count = int(stack_axis[1])
            elif levels > 1 and raw_page_count == levels:
                # Multi-IFD pyramidal TIFF where each IFD is a pyramid level,
                # not a multi-page Z/T/I/Q stack.
                page_count = 1
            else:
                page_count = max(1, raw_page_count)
            dtype = None
            if series is not None and getattr(series, "dtype", None) is not None:
                dtype = str(series.dtype)
            size_x, size_y, unit = _extract_physical_pixel_metadata(tif)
            metadata = LargeImageMetadata(
                backend_name=self.name,
                width=width,
                height=height,
                channels=channels,
                dtype=dtype,
                levels=levels if levels > 0 else 1,
                page_count=page_count,
                axes=axes or None,
                is_ome=bool(getattr(tif, "is_ome", False)),
                physical_pixel_size_x=size_x,
                physical_pixel_size_y=size_y,
                physical_pixel_unit=unit,
            )
            if path is None:
                with self._cache_lock:
                    if not self._closed:
                        self._metadata_cache = metadata
            return metadata

    @staticmethod
    def _select_series_array(
        series: Any, level: int = 0, *, page_index: int = 0
    ) -> np.ndarray:
        target = TiffFileBackend._series_level(series, level=int(level))
        return _normalize_tiff_array_axes(
            target.asarray(),
            str(getattr(target, "axes", "") or ""),
            page_index=page_index,
        )

    def get_level_count(self) -> int:
        if self._page_stack_enabled():
            return 1
        metadata = self.probe()
        if metadata is not None and metadata.levels is not None:
            return max(1, int(metadata.levels))
        import tifffile

        path = self._require_path()
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            levels = list(getattr(series, "levels", []) or [])
            return len(levels) if levels else 1

    def _page_shape(self, page_index: int) -> tuple[int, int]:
        normalized_page = max(0, int(page_index))
        with self._cache_lock:
            cached = self._page_shapes_cache.get(normalized_page)
        if cached is not None:
            return cached
        import tifffile

        path = self._require_path()
        with tifffile.TiffFile(path) as tif:
            series_list = list(getattr(tif, "series", []) or [])
            series = series_list[0] if series_list else None
            stack_axis = (
                self._series_stack_page_axis(series, level=0)
                if series is not None
                else None
            )
            if len(tif.pages) <= 1 and stack_axis is not None and series is not None:
                size = self._normalized_level_shape(series, level=0)
            else:
                page = tif.pages[normalized_page]
                img_w = getattr(page, "imagewidth", None)
                img_h = getattr(page, "imagelength", None)
                if img_w and img_h:
                    size = (int(img_w), int(img_h))
                else:
                    size = self._normalized_level_shape(page, level=0)
        with self._cache_lock:
            self._page_shapes_cache[normalized_page] = size
        return size

    def get_level_shape(self, level: int) -> tuple[int, int]:
        lvl = int(level)
        if lvl < 0 or lvl >= self.get_level_count():
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        if self._page_stack_enabled():
            return self._page_shape(self.get_current_page())
        import tifffile

        with self._cache_lock:
            cached = self._level_shapes_cache.get(lvl)
        if cached is not None:
            return cached
        path = self._require_path()
        with tifffile.TiffFile(path) as tif:
            size = self._normalized_level_shape(tif.series[0], level=lvl)
        with self._cache_lock:
            self._level_shapes_cache[lvl] = size
        return size

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        lvl = int(level)
        if lvl < 0 or lvl >= self.get_level_count():
            raise IndexError(f"Invalid TIFF pyramid level: {level}")
        page_index = self.get_current_page()
        if self._page_stack_enabled():
            image = self._page_array(page_index)
        else:
            image = (
                self._memmap_level_array(level=lvl)
                if page_index == 0
                else self._memmap_level_array(level=lvl, page_index=page_index)
            )
            if image is None:
                zarr_region = self._read_region_via_zarr(
                    x, y, w, h, level=lvl, page_index=page_index
                )
                if zarr_region is not None:
                    return zarr_region
                if self.get_page_count() <= 1:
                    tiled_region = self._read_region_via_tiles(x, y, w, h, level=lvl)
                    if tiled_region is not None:
                        return tiled_region
                image = (
                    self._decoded_level_array(level=lvl)
                    if page_index == 0
                    else self._decoded_level_array(level=lvl, page_index=page_index)
                )
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("TiffFileBackend is closed")
            x0 = max(0, int(x))
            y0 = max(0, int(y))
            x1 = min(int(x + w), int(image.shape[1]))
            y1 = min(int(y + h), int(image.shape[0]))
            if x1 <= x0 or y1 <= y0:
                if image.ndim == 3:
                    return np.zeros((0, 0, int(image.shape[2])), dtype=image.dtype)
                return np.zeros((0, 0), dtype=image.dtype)
            return np.array(image[y0:y1, x0:x1], copy=True)

    def _select_thumbnail_level(self, target_max: int) -> int:
        level_count = self.get_level_count()
        if level_count <= 1:
            return 0
        for lvl in range(level_count - 1, -1, -1):
            try:
                w, h = self.get_level_shape(lvl)
            except Exception:
                continue
            if max(w, h) >= target_max:
                return lvl
        return level_count - 1

    def get_thumbnail(self, max_size: int = 2048):
        self._require_path()
        target_max = max(1, int(max_size))
        page_index = self.get_current_page()
        if self._page_stack_enabled():
            image = self._page_array(page_index)
        else:
            level = self._select_thumbnail_level(target_max)
            image = (
                self._memmap_level_array(level=level)
                if page_index == 0
                else self._memmap_level_array(level=level, page_index=page_index)
            )
            if image is None:
                image = self._thumbnail_array_via_zarr(
                    level=level, max_size=target_max, page_index=page_index
                )
            if image is None:
                image = (
                    self._decoded_level_array(level=level)
                    if page_index == 0
                    else self._decoded_level_array(level=level, page_index=page_index)
                )
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("TiffFileBackend is closed")
            height, width = int(image.shape[0]), int(image.shape[1])
            if max(height, width) >= target_max * 2:
                step = max(1, max(height, width) // (target_max * 2))
                image_arr = np.array(image[::step, ::step], copy=True)
            else:
                image_arr = np.array(image, copy=True)
        if image_arr.ndim == 3:
            if image_arr.shape[2] == 1:
                image_arr = image_arr[:, :, 0]
            elif image_arr.shape[2] == 2:
                image_arr = image_arr[:, :, 0]
            elif image_arr.shape[2] > 4:
                image_arr = image_arr[:, :, :3]
        if image_arr.dtype != np.uint8:
            image_arr = normalize_array_to_uint8(image_arr)
        pil_image = Image.fromarray(image_arr)
        if pil_image.mode not in {"L", "RGB", "RGBA"}:
            pil_image = pil_image.convert("RGBA")
        pil_image.thumbnail((target_max, target_max), Image.Resampling.LANCZOS)
        return np.asarray(pil_image)

    def load(self, path: str | Path | None = None) -> LargeImageLoadResult:
        if path is not None:
            with TiffFileBackend(path) as tmp:
                metadata = tmp.probe()
                thumbnail = tmp.get_thumbnail()
            return LargeImageLoadResult(
                qimage=array_to_qimage(thumbnail),
                metadata=metadata,
            )
        self._require_path()
        metadata = self.probe()
        thumbnail = self.get_thumbnail()
        return LargeImageLoadResult(
            qimage=array_to_qimage(thumbnail),
            metadata=metadata,
        )

    def get_page_count(self) -> int:
        metadata = self.probe()
        return max(1, int(getattr(metadata, "page_count", 1) or 1))

    def get_current_page(self) -> int:
        page_count = self.get_page_count()
        with self._cache_lock:
            active = int(self._active_page_index or 0)
        return min(max(0, active), page_count - 1)

    def set_page(self, page_index: int) -> None:
        page_count = self.get_page_count()
        normalized = int(page_index)
        if normalized < 0 or normalized >= page_count:
            raise IndexError(f"Invalid TIFF page index: {page_index}")
        with self._cache_lock:
            self._active_page_index = normalized

    @staticmethod
    def _collect_memmap_handles(arrays: list[Any]) -> list[Any]:
        handles: list[Any] = []
        seen_objs: set[int] = set()
        seen_mmaps: set[int] = set()
        for arr in arrays:
            current = arr
            while current is not None and id(current) not in seen_objs:
                seen_objs.add(id(current))
                mmap_obj = getattr(current, "_mmap", None)
                if mmap_obj is not None and id(mmap_obj) not in seen_mmaps:
                    seen_mmaps.add(id(mmap_obj))
                    handles.append(mmap_obj)
                current = getattr(current, "base", None)
        return handles

    def close(self) -> None:
        with self._cache_lock:
            self._closed = True
            cached_arrays: list[Any] = [
                *self._page_array_cache.values(),
                *self._level_array_cache.values(),
                *self._level_memmap_cache.values(),
                *self._raw_level_memmap_cache.values(),
            ]
            zarr_stores = [
                store for store, _arr, _axes in self._level_zarr_cache.values()
            ]
            mmap_handles = self._collect_memmap_handles(cached_arrays)
            self._page_array_cache.clear()
            self._level_array_cache.clear()
            self._level_memmap_cache.clear()
            self._raw_level_memmap_cache.clear()
            self._level_zarr_cache.clear()
            self._zarr_failed_levels.clear()
            self._tile_read_failed_levels.clear()
            self._memmap_failure_logged_levels.clear()
            self._level_shapes_cache.clear()
            self._page_shapes_cache.clear()
            self._metadata_cache = None
            del cached_arrays
        for store in zarr_stores:
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (OSError, RuntimeError, ValueError):
                    logger.debug(
                        "Failed to close TIFF zarr store cleanly",
                        exc_info=True,
                    )
        for mmap_obj in mmap_handles:
            close_fn = getattr(mmap_obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (BufferError, OSError, RuntimeError, ValueError):
                    logger.debug(
                        "Failed to close TIFF memmap handle cleanly",
                        exc_info=True,
                    )

    def capabilities(self) -> LargeImageBackendCapabilities:
        if self.path is None:
            return self.default_capabilities()
        metadata = self.probe()
        page_count = int(getattr(metadata, "page_count", 1) or 1) if metadata else 1
        levels = int(getattr(metadata, "levels", 1) or 1) if metadata else 1
        axes = str(getattr(metadata, "axes", "") or "") if metadata else ""
        return LargeImageBackendCapabilities(
            supports_pages=page_count > 1,
            supports_pyramids=levels > 1,
            supports_region_reads=True,
            supports_label_stack=page_count > 1,
            supports_metadata_axes=bool(axes),
            supports_cache_optimization=True,
        )


def probe_tiff_metadata(path: str | Path) -> LargeImageMetadata:
    with TiffFileBackend(path) as backend:
        metadata = backend.probe()
    if metadata is None:
        raise ValueError(f"Could not probe TIFF metadata for {path}")
    return metadata


def load_tiff_with_tifffile(
    path: str | Path, *, max_preview_size: int = 4096
) -> LargeImageLoadResult:
    with TiffFileBackend(path) as backend:
        thumbnail = backend.get_thumbnail(max_preview_size)
        return LargeImageLoadResult(
            qimage=array_to_qimage(thumbnail),
            metadata=backend.probe(),
        )
