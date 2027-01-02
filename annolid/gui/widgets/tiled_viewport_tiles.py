"""Viewport pan/zoom state, pyramid level-of-detail tile scheduling, async polling, and HUD status for TiledImageView."""

from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import threading
from typing import Iterable
import weakref

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.label_image_overlay import colorize_label_image
from annolid.gui.large_image_modes import large_image_draw_mode_label
from annolid.gui.shape_geometry import shapes_bounding_box
from annolid.gui.tile_scheduler import TileRenderPlan, TileRequestScheduler
from annolid.gui.widgets.tiled_overlay_geometry import (
    TileCache,
    TileKey,
    prefetch_tile_keys,
    prioritize_tile_keys,
    select_pyramid_level,
    tile_scene_metrics,
    visible_tile_keys_for_rect,
)
from annolid.io.large_image import LargeImageBackend
from annolid.io.large_image.common import array_to_qimage
from annolid.utils.logger import logger

_DISPLAY_RANGE_INIT_LOCK = threading.Lock()
_MAX_DISPLAY_RANGE_CACHE_ENTRIES = 32


def _compute_percentile_display_range(
    sample: np.ndarray,
) -> tuple[float, float] | None:
    sample_f32 = np.asarray(sample, dtype=np.float32)
    finite = sample_f32[np.isfinite(sample_f32)]
    if finite.size == 0:
        return None
    vmin = float(np.percentile(finite, 1.0))
    vmax = float(np.percentile(finite, 99.0))
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmax <= vmin:
        vmin = float(finite.min())
        vmax = float(finite.max())
    if not math.isfinite(vmin) or not math.isfinite(vmax):
        return None
    if vmax <= vmin:
        return (vmin, vmin + 1.0)
    return (vmin, vmax)


def _array_to_qimage_with_range(
    region: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> QtGui.QImage:
    if vmin is None or vmax is None:
        return array_to_qimage(region)
    try:
        return array_to_qimage(region, vmin=vmin, vmax=vmax)
    except TypeError:
        arr = np.asarray(region)
        if arr.dtype == np.uint8 or arr.dtype == np.bool_:
            return array_to_qimage(arr)
        arr_f32 = arr.astype(np.float32)
        finite_mask = np.isfinite(arr_f32)
        if not np.any(finite_mask) or float(vmax) <= float(vmin):
            return array_to_qimage(np.zeros(arr.shape, dtype=np.uint8))
        clean = np.where(finite_mask, arr_f32, float(vmin))
        scaled = np.clip(
            (clean - float(vmin)) * 255.0 / (float(vmax) - float(vmin)),
            0.0,
            255.0,
        ).astype(np.uint8)
        return array_to_qimage(scaled)


class TiledViewportTilesMixin:
    """Tile cache/level-of-detail scheduling, async tile result polling, viewport zoom/fit, and status HUD."""

    def _queue_visible_tiles_refresh(self) -> None:
        timer = getattr(self, "_visible_tiles_refresh_timer", None)
        if timer is None:
            self._refresh_visible_tiles_now()
            return
        try:
            timer.start()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed starting visible tiles refresh timer: %s", exc)
            self._refresh_visible_tiles_now()

    def viewport_state(self) -> dict[str, float | int | str]:
        center = self.mapToScene(self.viewport().rect().center())
        zoom_percent = int(round(self.current_scale() * 100.0))
        return {
            "zoom_percent": max(1, zoom_percent),
            "center_x": float(center.x()),
            "center_y": float(center.y()),
            "fit_mode": str(self._fit_mode or "manual"),
        }

    def apply_viewport_state(self, state: dict | None) -> None:
        data = dict(state or {})
        fit_mode = str(data.get("fit_mode", self._fit_mode or "manual") or "manual")
        if fit_mode == "fit_window":
            self.fit_to_window()
        elif fit_mode == "fit_width":
            self.fit_to_width()
        else:
            raw_zoom = data.get("zoom_percent", 100)
            try:
                zoom_val = float(raw_zoom)
            except (TypeError, ValueError):
                zoom_val = 100.0
            if not math.isfinite(zoom_val) or zoom_val <= 0.0:
                zoom_val = 100.0
            self.set_zoom_percent(max(1, int(round(zoom_val))))
        if "center_x" in data and "center_y" in data:
            try:
                cx = float(data.get("center_x"))
                cy = float(data.get("center_y"))
            except (TypeError, ValueError):
                cx, cy = math.nan, math.nan
            if math.isfinite(cx) and math.isfinite(cy):
                self.centerOn(cx, cy)
                self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()

    def _clear_tile_items(self) -> None:
        for item in self._tile_items.values():
            self._scene.removeItem(item)
        self._tile_items.clear()
        self._clear_raster_display_range_cache()

    def _display_range_cache_state(
        self,
    ) -> tuple[
        threading.RLock,
        OrderedDict[tuple[int, int], tuple[object, tuple[float, float] | None]],
    ]:
        lock = getattr(self, "_raster_display_range_lock", None)
        cache = getattr(self, "_raster_display_range_cache", None)
        if lock is None or cache is None:
            with _DISPLAY_RANGE_INIT_LOCK:
                lock = getattr(self, "_raster_display_range_lock", None)
                if lock is None:
                    lock = threading.RLock()
                    self._raster_display_range_lock = lock
                cache = getattr(self, "_raster_display_range_cache", None)
                if cache is None:
                    cache = OrderedDict()
                    self._raster_display_range_cache = cache
        return lock, cache

    def _clear_raster_display_range_cache(self) -> None:
        lock, cache = self._display_range_cache_state()
        with lock:
            cache.clear()

    def invalidate_display_range(
        self, backend: LargeImageBackend | None = None
    ) -> None:
        lock, cache = self._display_range_cache_state()
        with lock:
            if backend is None:
                cache.clear()
                return
            target_id = id(backend)
            for key in [k for k in cache if k[0] == target_id]:
                cache.pop(key, None)

    @staticmethod
    def _sample_backend_for_display_range(
        backend: LargeImageBackend,
    ) -> np.ndarray | None:
        # 1. Prefer raw non-uint8 thumbnail when the backend returns unnormalized pixels
        # (skip backends known to always normalize thumbnails to uint8 like tifffile).
        backend_name = str(getattr(backend, "name", "") or "").lower()
        thumb_fn = getattr(backend, "get_thumbnail", None)
        if backend_name != "tifffile" and callable(thumb_fn):
            try:
                thumb = thumb_fn(max_size=512)
            except Exception as exc:
                logger.debug(
                    "Failed reading backend thumbnail for display range: %s", exc
                )
                thumb = None
            if thumb is not None and not isinstance(thumb, QtGui.QImage):
                thumb_arr = np.asarray(thumb)
                if (
                    thumb_arr.size > 0
                    and thumb_arr.dtype != np.uint8
                    and thumb_arr.dtype != np.bool_
                ):
                    return thumb_arr

        # 2. Fall back to reading raw non-uint8 pixels from the coarsest pyramid level
        # (needed for backends like TiffFileBackend whose get_thumbnail normalizes to uint8).
        try:
            levels = max(1, int(backend.get_level_count()))
            coarse_level = levels - 1
            coarse_w, coarse_h = backend.get_level_shape(coarse_level)
        except Exception as exc:
            logger.debug("Failed reading coarse level shape for display range: %s", exc)
            return None
        if coarse_w <= 0 or coarse_h <= 0:
            return None
        if coarse_w * coarse_h <= 1024 * 1024:
            try:
                sample = backend.read_region(
                    0, 0, int(coarse_w), int(coarse_h), level=coarse_level
                )
            except Exception as exc:
                logger.debug(
                    "Failed reading coarse level region for display range: %s", exc
                )
                return None
            if isinstance(sample, QtGui.QImage):
                return None
            arr = np.asarray(sample)
            if arr.size > 0 and arr.dtype != np.uint8 and arr.dtype != np.bool_:
                return arr
            return None

        # Large single-level image: sample a 3x3 grid of small tiles evenly across the image.
        patch_w = min(128, int(coarse_w))
        patch_h = min(128, int(coarse_h))
        xs = (
            [0, max(0, (int(coarse_w) - patch_w) // 2), max(0, int(coarse_w) - patch_w)]
            if coarse_w > patch_w
            else [0]
        )
        ys = (
            [0, max(0, (int(coarse_h) - patch_h) // 2), max(0, int(coarse_h) - patch_h)]
            if coarse_h > patch_h
            else [0]
        )
        samples: list[np.ndarray] = []
        for sy in ys:
            for sx in xs:
                try:
                    patch = backend.read_region(
                        sx, sy, patch_w, patch_h, level=coarse_level
                    )
                except Exception as exc:
                    logger.debug(
                        "Failed sampling tile (%s, %s) for display range: %s",
                        sx,
                        sy,
                        exc,
                    )
                    continue
                if isinstance(patch, QtGui.QImage):
                    continue
                patch_arr = np.asarray(patch)
                if (
                    patch_arr.size > 0
                    and patch_arr.dtype != np.uint8
                    and patch_arr.dtype != np.bool_
                ):
                    samples.append(patch_arr.ravel())
        if not samples:
            return None
        return np.concatenate(samples)

    def _get_or_compute_display_range(
        self, backend: LargeImageBackend
    ) -> tuple[float, float] | None:
        page_getter = getattr(backend, "get_current_page", None)
        try:
            page_idx = int(page_getter() or 0) if callable(page_getter) else 0
        except Exception as exc:
            logger.debug(
                "Failed reading backend current page for display range: %s", exc
            )
            page_idx = 0
        cache_key = (id(backend), page_idx)
        lock, cache = self._display_range_cache_state()
        inflight: dict[tuple[int, int], threading.Event] = getattr(
            self, "_raster_display_range_inflight", None
        )
        if inflight is None:
            with lock:
                inflight = getattr(self, "_raster_display_range_inflight", None)
                if inflight is None:
                    inflight = {}
                    self._raster_display_range_inflight = inflight

        wait_event: threading.Event | None = None
        own_event: threading.Event | None = None
        with lock:
            cached = cache.get(cache_key)
            if cached is not None:
                ref, value = cached
                if ref is not None and ref() is backend:
                    cache.move_to_end(cache_key)
                    return value
                cache.pop(cache_key, None)
            existing_event = inflight.get(cache_key)
            if existing_event is not None:
                wait_event = existing_event
            else:
                own_event = threading.Event()
                inflight[cache_key] = own_event

        if wait_event is not None:
            wait_event.wait(timeout=5.0)
            with lock:
                cached = cache.get(cache_key)
                if cached is not None:
                    ref, value = cached
                    if ref is not None and ref() is backend:
                        cache.move_to_end(cache_key)
                        return value

        try:
            sample = self._sample_backend_for_display_range(backend)
            computed = (
                _compute_percentile_display_range(sample)
                if sample is not None
                else None
            )
            try:
                ref_obj: object | None = weakref.ref(backend)
            except TypeError:
                ref_obj = None
            if ref_obj is not None:
                with lock:
                    cache[cache_key] = (ref_obj, computed)
                    cache.move_to_end(cache_key)
                    while len(cache) > _MAX_DISPLAY_RANGE_CACHE_ENTRIES:
                        cache.popitem(last=False)
            return computed
        finally:
            if own_event is not None:
                with lock:
                    if inflight.get(cache_key) is own_event:
                        inflight.pop(cache_key, None)
                own_event.set()

    def _region_to_qimage(
        self, backend: LargeImageBackend, region: object
    ) -> QtGui.QImage:
        if isinstance(region, QtGui.QImage):
            return region
        arr = np.asarray(region)
        if arr.dtype == np.uint8 or arr.dtype == np.bool_:
            return array_to_qimage(arr)
        display_range = self._get_or_compute_display_range(backend)
        if display_range is None:
            return array_to_qimage(arr)
        vmin, vmax = display_range
        return _array_to_qimage_with_range(arr, vmin=vmin, vmax=vmax)

    def visible_tile_keys(self, level: int = 0) -> list[TileKey]:
        return self._visible_tile_keys_for_backend(self.backend, level=level)

    def _prefetch_tile_keys(
        self,
        visible_keys: Iterable[TileKey],
        *,
        backend: LargeImageBackend | None,
        level: int,
        limit: int = 12,
    ) -> list[TileKey]:
        if backend is None:
            return []
        try:
            level_size = backend.get_level_shape(level)
        except Exception as exc:
            logger.debug("Failed reading level %s shape for prefetch: %s", level, exc)
            return []
        return prefetch_tile_keys(
            visible_keys,
            level_size=level_size,
            tile_size=self.tile_size,
            limit=limit,
        )

    def _build_tile_render_plan(
        self,
        *,
        backend: LargeImageBackend | None,
        level: int,
        current_items: dict[TileKey, QtWidgets.QGraphicsPixmapItem],
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
    ) -> TileRenderPlan[TileKey]:
        visible_keys = tuple(
            self._visible_tile_keys_for_backend(
                backend,
                level=level,
                tx=float(tx),
                ty=float(ty),
                sx=float(sx),
                sy=float(sy),
                rotation_deg=float(rotation_deg),
            )
        )
        visible_key_set = set(visible_keys)
        stale_keys = tuple(
            key for key in list(current_items) if key not in visible_key_set
        )
        prefetch_keys = tuple(
            self._prefetch_tile_keys(visible_keys, backend=backend, level=level)
        )
        return TileRenderPlan(
            visible_keys=visible_keys,
            prefetch_keys=prefetch_keys,
            stale_keys=stale_keys,
        )

    def _remove_stale_tile_items(
        self,
        items: dict[TileKey, QtWidgets.QGraphicsPixmapItem],
        stale_keys: Iterable[TileKey],
    ) -> None:
        for key in stale_keys:
            item = items.pop(key, None)
            if item is not None:
                self._scene.removeItem(item)

    def _scene_scale_for_backend(
        self, backend: LargeImageBackend
    ) -> tuple[float, float]:
        full_w, full_h = self._content_size
        level_w, level_h = backend.get_level_shape(0)
        scale_x = float(full_w) / max(1, int(level_w))
        scale_y = float(full_h) / max(1, int(level_h))
        return scale_x, scale_y

    def _tile_scene_metrics(
        self,
        backend: LargeImageBackend,
        key: TileKey,
        *,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
    ) -> tuple[QtCore.QPointF, QtGui.QTransform]:
        return tile_scene_metrics(
            content_size=self._content_size,
            level_size=backend.get_level_shape(key.level),
            tile_size=self.tile_size,
            key=key,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )

    def _update_existing_tile_items(
        self,
        *,
        backend: LargeImageBackend,
        item_map: dict[TileKey, QtWidgets.QGraphicsPixmapItem],
        z_value_for_key,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
        item_opacity: float | None = None,
    ) -> None:
        for key, item in list(item_map.items()):
            position, transform = self._tile_scene_metrics(
                backend,
                key,
                tx=tx,
                ty=ty,
                sx=sx,
                sy=sy,
                rotation_deg=rotation_deg,
            )
            item.setPos(position)
            item.setTransform(transform)
            item.setZValue(float(z_value_for_key(key)))
            if item_opacity is not None:
                item.setOpacity(max(0.0, min(1.0, float(item_opacity))))

    def _apply_tile_images(
        self,
        *,
        backend: LargeImageBackend,
        tile_images: dict[TileKey, QtGui.QImage],
        visible_keys: Iterable[TileKey],
        item_map: dict[TileKey, QtWidgets.QGraphicsPixmapItem],
        z_value_for_key,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
        item_opacity: float | None = None,
    ) -> None:
        for key in visible_keys:
            if key in item_map:
                continue
            cached = tile_images.get(key)
            if cached is None or (
                callable(getattr(cached, "isNull", None)) and cached.isNull()
            ):
                continue
            item = QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap.fromImage(cached))
            position, transform = self._tile_scene_metrics(
                backend,
                key,
                tx=tx,
                ty=ty,
                sx=sx,
                sy=sy,
                rotation_deg=rotation_deg,
            )
            item.setPos(position)
            item.setTransform(transform)
            item.setZValue(float(z_value_for_key(key)))
            if item_opacity is not None:
                item.setOpacity(max(0.0, min(1.0, float(item_opacity))))
            self._scene.addItem(item)
            item_map[key] = item

    def _visible_tile_keys_for_backend(
        self,
        backend: LargeImageBackend | None,
        *,
        level: int = 0,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
    ) -> list[TileKey]:
        if backend is None:
            return []
        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        return visible_tile_keys_for_rect(
            scene_rect=rect,
            content_size=self._content_size,
            level_size=backend.get_level_shape(level),
            tile_size=self.tile_size,
            level=level,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )

    def current_scale(self) -> float:
        transform = self.transform()
        scale = math.hypot(float(transform.m11()), float(transform.m12()))
        if not math.isfinite(scale) or scale <= 0.0:
            return 1.0
        return scale

    @staticmethod
    def _raster_overlay_tile_z(z_index: float, level: int) -> float:
        z_val = float(z_index) if math.isfinite(float(z_index)) else 10.0
        clamped = max(-5.0, min(74.0, z_val))
        return clamped + (float(level) * -1e-3)

    def _effective_scale_for_backend(
        self,
        backend: LargeImageBackend,
        *,
        sx: float = 1.0,
        sy: float = 1.0,
    ) -> float:
        base_scale = max(1e-6, float(self.current_scale()))
        scale_x = abs(float(sx))
        scale_y = abs(float(sy))
        full_w, full_h = self._content_size
        if full_w > 0 and full_h > 0:
            try:
                level0_w, level0_h = backend.get_level_shape(0)
            except Exception as exc:
                logger.debug(
                    "Failed reading level 0 shape for effective scale: %s", exc
                )
                level0_w, level0_h = full_w, full_h
            if level0_w > 0 and level0_h > 0:
                res_ratio = max(
                    (float(full_w) / float(level0_w)) * scale_x,
                    (float(full_h) / float(level0_h)) * scale_y,
                )
                return base_scale * max(1e-6, res_ratio)
        return base_scale * max(1e-6, max(scale_x, scale_y))

    @staticmethod
    def _level_downsamples_for_backend(
        backend: LargeImageBackend, levels: int
    ) -> list[float] | None:
        try:
            level0_w, level0_h = backend.get_level_shape(0)
        except Exception as exc:
            logger.debug(
                "Failed reading level 0 shape for pyramid downsamples: %s", exc
            )
            return None
        base_w = max(1.0, float(level0_w))
        base_h = max(1.0, float(level0_h))
        downsample_getter = getattr(backend, "get_level_downsample", None)
        downsamples: list[float] = []
        for lvl in range(levels):
            ds: float | None = None
            try:
                lvl_w, lvl_h = backend.get_level_shape(lvl)
                if lvl_w > 0 and lvl_h > 0:
                    ds = max(base_w / float(lvl_w), base_h / float(lvl_h))
            except Exception as exc:
                logger.debug(
                    "Failed reading level %s shape for pyramid downsample: %s",
                    lvl,
                    exc,
                )
            if ds is None and callable(downsample_getter):
                try:
                    raw_ds = float(downsample_getter(lvl))
                    if math.isfinite(raw_ds) and raw_ds > 0.0:
                        ds = raw_ds
                except Exception as exc:
                    logger.debug(
                        "Failed reading level %s downsample from backend: %s",
                        lvl,
                        exc,
                    )
            if ds is None or not math.isfinite(ds) or ds <= 0.0:
                ds = float(2**lvl)
            downsamples.append(ds)
        return downsamples

    def _select_level(self) -> int:
        return self._select_level_for_backend(self.backend)

    def _select_level_for_backend(
        self,
        backend: LargeImageBackend | None,
        *,
        sx: float = 1.0,
        sy: float = 1.0,
    ) -> int:
        if backend is None:
            return 0
        levels = max(1, int(backend.get_level_count()))
        if levels <= 1:
            return 0
        scale = self._effective_scale_for_backend(backend, sx=sx, sy=sy)
        downsamples = self._level_downsamples_for_backend(backend, levels)
        return select_pyramid_level(
            level_count=levels,
            effective_scale=scale,
            level_downsamples=downsamples,
        )

    def _prioritize_visible_keys(
        self,
        keys: list[TileKey],
        *,
        backend: LargeImageBackend | None,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
    ) -> tuple[TileKey, ...]:
        if not keys or backend is None:
            return tuple(keys)
        center = self.mapToScene(self.viewport().rect().center())
        try:
            level_size = backend.get_level_shape(int(keys[0].level))
        except Exception as exc:
            logger.debug(
                "Failed reading level shape while prioritizing visible tiles: %s", exc
            )
            return tuple(keys)
        return prioritize_tile_keys(
            keys,
            center=center,
            content_size=self._content_size,
            level_size=level_size,
            tile_size=self.tile_size,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )

    def _poll_pending_tile_results(self) -> None:
        updated = False
        raster_ready = self._tile_scheduler.take_completed()
        if raster_ready and self.backend is not None and self._base_raster_visible:
            visible = tuple(
                key for key in self._current_visible_raster_keys if key in raster_ready
            )
            if visible:
                self._apply_tile_images(
                    backend=self.backend,
                    tile_images={key: raster_ready[key] for key in visible},
                    visible_keys=visible,
                    item_map=self._tile_items,
                    z_value_for_key=lambda key: -10.0 - (float(key.level) * 1e-3),
                    rotation_deg=0.0,
                )
                updated = True
        for runtime in self._raster_overlay_layers.values():
            scheduler = runtime.tile_scheduler
            if scheduler is None:
                continue
            overlay_ready = scheduler.take_completed()
            if not overlay_ready or not runtime.visible:
                continue
            visible = tuple(
                key for key in runtime.current_visible_keys if key in overlay_ready
            )
            if not visible:
                continue
            self._apply_tile_images(
                backend=runtime.backend,
                tile_images={key: overlay_ready[key] for key in visible},
                visible_keys=visible,
                item_map=runtime.tile_items,
                z_value_for_key=lambda key,
                z=runtime.z_index: self._raster_overlay_tile_z(z, key.level),
                tx=float(runtime.tx),
                ty=float(runtime.ty),
                sx=float(runtime.sx),
                sy=float(runtime.sy),
                rotation_deg=float(runtime.rotation_deg),
                item_opacity=runtime.opacity,
            )
            updated = True
        label_ready = self._label_tile_scheduler.take_completed()
        if (
            label_ready
            and self._label_backend is not None
            and self._label_overlay_visible
        ):
            visible = tuple(
                key for key in self._current_visible_label_keys if key in label_ready
            )
            if visible:
                self._apply_tile_images(
                    backend=self._label_backend,
                    tile_images={key: label_ready[key] for key in visible},
                    visible_keys=visible,
                    item_map=self._label_tile_items,
                    z_value_for_key=lambda key: 80.0 - (float(key.level) * 1e-3),
                    tx=float(self._label_transform["tx"]),
                    ty=float(self._label_transform["ty"]),
                    sx=float(self._label_transform["sx"]),
                    sy=float(self._label_transform["sy"]),
                    rotation_deg=float(
                        self._label_transform.get("rotation_deg", 0.0) or 0.0
                    ),
                )
                updated = True
        if updated:
            self.viewport().update()
            self._notify_host_large_image_document_changed()
        has_work = (
            self._tile_scheduler.has_undrained_work()
            or self._label_tile_scheduler.has_undrained_work()
            or any(
                runtime.tile_scheduler.has_undrained_work()
                for runtime in self._raster_overlay_layers.values()
                if runtime.tile_scheduler is not None
            )
        )
        if not has_work:
            self._tile_result_timer.stop()
        self._refresh_status_overlay()

    def _refresh_tile_layer(
        self,
        *,
        backend: LargeImageBackend,
        level: int,
        item_map: dict[TileKey, QtWidgets.QGraphicsPixmapItem],
        tile_cache: TileCache,
        scheduler: TileRequestScheduler,
        z_value_for_key,
        tx: float = 0.0,
        ty: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        rotation_deg: float = 0.0,
        item_opacity: float | None = None,
        prime_count: int = 2,
    ) -> tuple[TileKey, ...]:
        plan = self._build_tile_render_plan(
            backend=backend,
            level=level,
            current_items=item_map,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )
        ordered_visible = self._prioritize_visible_keys(
            list(plan.visible_keys),
            backend=backend,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )
        self._remove_stale_tile_items(item_map, plan.stale_keys)
        unmounted_visible = [key for key in ordered_visible if key not in item_map]
        tile_images = scheduler.schedule(
            ordered_visible,
            prefetch_keys=plan.prefetch_keys,
            prime_keys=unmounted_visible[: max(0, int(prime_count))],
            skip_load_keys=item_map.keys(),
        )
        for key in unmounted_visible:
            if key not in tile_images:
                cached = tile_cache.get(key)
                if cached is not None:
                    tile_images[key] = cached
        self._apply_tile_images(
            backend=backend,
            tile_images=tile_images,
            visible_keys=ordered_visible,
            item_map=item_map,
            z_value_for_key=z_value_for_key,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
            item_opacity=item_opacity,
        )
        if scheduler.has_undrained_work():
            self._tile_result_timer.start()
        return ordered_visible

    def _refresh_visible_tiles_now(self) -> None:
        if self.backend is None:
            self._last_visible_tile_count = 0
            self._current_visible_raster_keys = ()
            self._refresh_status_overlay()
            return
        if not self._base_raster_visible:
            self._last_visible_tile_count = 0
            self._current_visible_raster_keys = ()
            self._remove_stale_tile_items(
                self._tile_items, list(self._tile_items.keys())
            )
            self._refresh_visible_raster_overlay_tiles()
            self._refresh_visible_label_tiles()
            self._refresh_status_overlay()
            return
        # Show the preview thumbnail when zoomed out on single-level base images,
        # while still refreshing overlays (which have no thumbnail fallback).
        if self.current_scale() < 0.2 and self.backend.get_level_count() <= 1:
            self._remove_stale_tile_items(
                self._tile_items, list(self._tile_items.keys())
            )
            self._last_raster_level = 0
            self._last_visible_tile_count = 0
            self._current_visible_raster_keys = ()
            self._refresh_visible_raster_overlay_tiles()
            self._refresh_visible_label_tiles()
            self._refresh_status_overlay()
            return
        level = self._select_level()
        ordered_visible = self._refresh_tile_layer(
            backend=self.backend,
            level=level,
            item_map=self._tile_items,
            tile_cache=self.tile_cache,
            scheduler=self._tile_scheduler,
            z_value_for_key=lambda key: -10.0 - (float(key.level) * 1e-3),
            prime_count=4,
        )
        self._last_raster_level = int(level)
        self._last_visible_tile_count = len(ordered_visible)
        self._current_visible_raster_keys = ordered_visible
        self._refresh_visible_raster_overlay_tiles()
        self._refresh_visible_label_tiles()
        self._refresh_status_overlay()

    def refresh_visible_tiles(self) -> None:
        self._refresh_visible_tiles_now()

    def _refresh_visible_raster_overlay_tiles(self) -> None:
        for runtime in self._raster_overlay_layers.values():
            if not runtime.visible:
                self._remove_stale_tile_items(
                    runtime.tile_items,
                    list(runtime.tile_items.keys()),
                )
                runtime.last_level = 0
                runtime.last_visible_tile_count = 0
                runtime.current_visible_keys = ()
                continue
            backend = runtime.backend
            scheduler = runtime.tile_scheduler
            if backend is None or scheduler is None:
                continue
            if not self._content_size[0] or not self._content_size[1]:
                continue
            # Unlike the base raster, overlays do not have a thumbnail pixmap
            # fallback. Keep scheduling visible tiles at low zoom so a checked
            # overlay still appears when zoomed out or when the base TIFF is hidden.
            level = self._select_level_for_backend(
                backend, sx=float(runtime.sx), sy=float(runtime.sy)
            )
            ordered_visible = self._refresh_tile_layer(
                backend=backend,
                level=level,
                item_map=runtime.tile_items,
                tile_cache=runtime.tile_cache,
                scheduler=scheduler,
                z_value_for_key=lambda key,
                z=runtime.z_index: self._raster_overlay_tile_z(z, key.level),
                tx=float(runtime.tx),
                ty=float(runtime.ty),
                sx=float(runtime.sx),
                sy=float(runtime.sy),
                rotation_deg=float(runtime.rotation_deg),
                item_opacity=runtime.opacity,
                prime_count=2,
            )
            runtime.last_level = int(level)
            runtime.last_visible_tile_count = len(ordered_visible)
            runtime.current_visible_keys = ordered_visible

    def _refresh_visible_label_tiles(self) -> None:
        backend = self._label_backend
        if backend is None or not self._label_overlay_visible:
            self._clear_label_tile_items()
            self._last_label_level = 0
            self._last_label_visible_tile_count = 0
            self._current_visible_label_keys = ()
            self._refresh_status_overlay()
            return
        if not self._content_size[0] or not self._content_size[1]:
            return
        sx = float(self._label_transform["sx"])
        sy = float(self._label_transform["sy"])
        tx = float(self._label_transform["tx"])
        ty = float(self._label_transform["ty"])
        effective_scale = self._effective_scale_for_backend(backend, sx=sx, sy=sy)
        try:
            level0_w, level0_h = backend.get_level_shape(0)
        except Exception as exc:
            logger.debug("Failed reading label backend level 0 shape: %s", exc)
            level0_w, level0_h = self._content_size
        is_large_single_level = backend.get_level_count() <= 1 and (
            level0_w > self.tile_size * 4 or level0_h > self.tile_size * 4
        )
        if effective_scale < 0.2 and is_large_single_level:
            self._clear_label_tile_items()
            self._last_label_level = 0
            self._last_label_visible_tile_count = 0
            self._current_visible_label_keys = ()
            self._refresh_status_overlay()
            return
        level = self._select_level_for_backend(backend, sx=sx, sy=sy)
        ordered_visible = self._refresh_tile_layer(
            backend=backend,
            level=level,
            item_map=self._label_tile_items,
            tile_cache=self._label_tile_cache,
            scheduler=self._label_tile_scheduler,
            z_value_for_key=lambda key: 80.0 - (float(key.level) * 1e-3),
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=float(self._label_transform.get("rotation_deg", 0.0) or 0.0),
            prime_count=2,
        )
        self._last_label_level = int(level)
        self._last_label_visible_tile_count = len(ordered_visible)
        self._current_visible_label_keys = ordered_visible
        self._refresh_status_overlay()

    def _load_raster_tile(
        self, key: TileKey, *, backend: LargeImageBackend | None = None
    ) -> QtGui.QImage:
        target = backend if backend is not None else self.backend
        if target is None:
            return QtGui.QImage()
        x = key.tx * self.tile_size
        y = key.ty * self.tile_size
        region = target.read_region(
            x, y, self.tile_size, self.tile_size, level=key.level
        )
        return self._region_to_qimage(target, region)

    def _load_raster_overlay_tile(
        self,
        layer_id: str,
        key: TileKey,
        *,
        backend: LargeImageBackend | None = None,
    ) -> QtGui.QImage:
        target = backend
        if target is None:
            runtime = self._raster_overlay_layers.get(str(layer_id or ""))
            if runtime is None:
                return QtGui.QImage()
            target = runtime.backend
        x = key.tx * self.tile_size
        y = key.ty * self.tile_size
        region = target.read_region(
            x, y, self.tile_size, self.tile_size, level=key.level
        )
        return self._region_to_qimage(target, region)

    def _load_label_tile(
        self,
        key: TileKey,
        *,
        backend: LargeImageBackend | None = None,
        opacity: float | None = None,
        selected_label: int | None = None,
        use_snapshot: bool = False,
    ) -> QtGui.QImage:
        target = backend if backend is not None else self._label_backend
        if target is None:
            return QtGui.QImage()
        x = key.tx * self.tile_size
        y = key.ty * self.tile_size
        region = target.read_region(
            x, y, self.tile_size, self.tile_size, level=key.level
        )
        eff_opacity = (
            float(opacity)
            if use_snapshot and opacity is not None
            else float(self._label_overlay_opacity)
        )
        eff_selected = selected_label if use_snapshot else self._selected_label_value
        rgba = colorize_label_image(
            np.asarray(region),
            opacity=eff_opacity,
            selected_label=eff_selected,
        )
        return array_to_qimage(rgba)

    def tile_scheduler_stats(self) -> dict[str, dict[str, int]]:
        raster = self._tile_scheduler.stats()
        label = self._label_tile_scheduler.stats()
        overlay_outstanding = 0
        overlay_hits = 0
        overlay_misses = 0
        for runtime in self._raster_overlay_layers.values():
            scheduler = runtime.tile_scheduler
            if scheduler is None:
                continue
            stats = scheduler.stats()
            overlay_outstanding += int(stats.outstanding_requests)
            overlay_hits += int(stats.cache_hits)
            overlay_misses += int(stats.cache_misses)
        return {
            "raster": dict(raster.__dict__),
            "label": dict(label.__dict__),
            "raster_overlays": {
                "outstanding_requests": int(overlay_outstanding),
                "cache_hits": int(overlay_hits),
                "cache_misses": int(overlay_misses),
            },
        }

    def _cached_host_large_image_document(self):
        host = self._host_window
        if host is None:
            return None
        cached_doc = getattr(host, "large_image_document", None)
        if cached_doc is not None:
            return cached_doc
        return None

    def debug_status_text(self) -> str:
        document = self._cached_host_large_image_document()
        if document is None:
            host = self._host_window
            getter = (
                getattr(host, "currentLargeImageDocument", None)
                if host is not None
                else None
            )
            if callable(getter):
                try:
                    document = getter()
                except Exception as exc:
                    logger.debug(
                        "Failed fetching large-image document for debug status: %s",
                        exc,
                    )
                    document = None
        backend_name = "unknown"
        cache_name = "source"
        page_text = "1/1"
        surface_text = self._status_overlay_surface_text(document=document)
        if document is not None:
            backend_name = str(document.backend_name or backend_name)
            page_text = "%d/%d" % (
                int(getattr(document, "current_page", 0) or 0) + 1,
                max(1, int(getattr(document, "page_count", 1) or 1)),
            )
            cache_metadata = dict(getattr(document, "cache_metadata", {}) or {})
            cache_path = str(
                cache_metadata.get("optimized_cache_path", "") or ""
            ).strip()
            if cache_path:
                cache_name = Path(cache_path).name
        elif self.backend is not None:
            backend_name = str(
                getattr(self.backend, "name", backend_name) or backend_name
            )
            if hasattr(self.backend, "get_current_page") and hasattr(
                self.backend, "get_page_count"
            ):
                try:
                    page_text = "%d/%d" % (
                        int(self.backend.get_current_page() or 0) + 1,
                        max(1, int(self.backend.get_page_count() or 1)),
                    )
                except Exception as exc:
                    logger.debug(
                        "Failed reading backend page text for debug status: %s", exc
                    )
                    page_text = "1/1"
        stats = self.tile_scheduler_stats()
        raster_stats = dict(stats.get("raster", {}) or {})
        label_stats = dict(stats.get("label", {}) or {})
        overlay_stats = dict(stats.get("raster_overlays", {}) or {})
        return "\n".join(
            [
                surface_text,
                "backend=%s page=%s level=%d zoom=%d%%"
                % (
                    backend_name,
                    page_text,
                    int(self._last_raster_level),
                    int(round(self.current_scale() * 100.0)),
                ),
                "tiles=%d label_tiles=%d pending=%d hits=%d misses=%d"
                % (
                    int(self._last_visible_tile_count),
                    int(self._last_label_visible_tile_count),
                    int(raster_stats.get("outstanding_requests", 0))
                    + int(label_stats.get("outstanding_requests", 0)),
                    int(raster_stats.get("cache_hits", 0))
                    + int(label_stats.get("cache_hits", 0)),
                    int(raster_stats.get("cache_misses", 0))
                    + int(label_stats.get("cache_misses", 0)),
                ),
                "raster_overlay_layers=%d overlay_pending=%d overlay_hits=%d overlay_misses=%d"
                % (
                    len(self._raster_overlay_layers),
                    int(overlay_stats.get("outstanding_requests", 0)),
                    int(overlay_stats.get("cache_hits", 0)),
                    int(overlay_stats.get("cache_misses", 0)),
                ),
                "cache=%s" % cache_name,
            ]
        )

    def _status_overlay_surface_text(self, *, document=None) -> str:
        if document is None:
            document = self._cached_host_large_image_document()
        surface = str(getattr(document, "surface", "tiled") or "tiled")
        draw_mode = str(
            getattr(document, "draw_mode", self.createMode or "polygon") or "polygon"
        )
        if surface == "canvas":
            return "Canvas Preview | %s" % large_image_draw_mode_label(draw_mode)
        if bool(getattr(document, "editing", self.editing())):
            return "Tiled Viewer | Editing"
        return "Tiled Viewer | %s" % large_image_draw_mode_label(draw_mode)

    def _position_status_overlay(self) -> None:
        overlay = getattr(self, "_status_overlay", None)
        if overlay is None:
            return
        margin = 12
        viewport = self.viewport().rect()
        max_w = max(120, int(viewport.width()) - (2 * margin))
        if overlay.maximumWidth() != max_w:
            overlay.setMaximumWidth(max_w)
        overlay.adjustSize()
        size = overlay.sizeHint()
        target_pos = QtCore.QPoint(
            max(margin, viewport.left() + margin),
            max(margin, viewport.top() + margin),
        )
        geom_changed = overlay.size() != size or overlay.pos() != target_pos
        if overlay.size() != size:
            overlay.resize(size)
        if overlay.pos() != target_pos:
            overlay.move(target_pos)
        if geom_changed and self.hasBehaviorOverlay():
            self._request_behavior_overlay_repaint()

    def _refresh_status_overlay(self) -> None:
        overlay = getattr(self, "_status_overlay", None)
        if overlay is None:
            return
        if self.backend is None or not any(self._content_size):
            overlay.set_status(surface_text="", details_text="", visible=False)
            return
        stats = self.tile_scheduler_stats()
        raster_stats = dict(stats.get("raster", {}) or {})
        label_stats = dict(stats.get("label", {}) or {})
        details = [
            "backend=%s page=%s level=%d zoom=%d%%"
            % (
                str(getattr(self.backend, "name", "unknown") or "unknown"),
                "%d/%d"
                % (
                    int(getattr(self.backend, "get_current_page", lambda: 0)() or 0)
                    + 1,
                    max(
                        1,
                        int(getattr(self.backend, "get_page_count", lambda: 1)() or 1),
                    ),
                ),
                int(self._last_raster_level),
                int(round(self.current_scale() * 100.0)),
            ),
            "visible tiles=%d label tiles=%d"
            % (
                int(self._last_visible_tile_count),
                int(self._last_label_visible_tile_count),
            ),
            "requests=%d hits=%d misses=%d"
            % (
                int(raster_stats.get("outstanding_requests", 0))
                + int(label_stats.get("outstanding_requests", 0)),
                int(raster_stats.get("cache_hits", 0))
                + int(label_stats.get("cache_hits", 0)),
                int(raster_stats.get("cache_misses", 0))
                + int(label_stats.get("cache_misses", 0)),
            ),
        ]
        document = self._cached_host_large_image_document()
        if document is not None:
            cache_metadata = dict(getattr(document, "cache_metadata", {}) or {})
            cache_path = str(
                cache_metadata.get("optimized_cache_path", "") or ""
            ).strip()
            details.append(
                "cache=%s" % (Path(cache_path).name if cache_path else "source image")
            )
        changed = overlay.set_status(
            surface_text=self._status_overlay_surface_text(document=document),
            details_text="\n".join(details),
            visible=True,
        )
        if changed:
            self._position_status_overlay()

    def set_zoom_percent(self, percent: int) -> None:
        if not self._content_size[0] or not self._content_size[1]:
            return
        try:
            pct = float(percent)
        except (TypeError, ValueError):
            return
        if not math.isfinite(pct):
            return
        self._fit_mode = "manual"
        self.resetTransform()
        factor = max(0.01, pct / 100.0)
        self.scale(factor, factor)
        self._refresh_overlay_render_metrics()
        self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()

    def fit_to_window(self) -> None:
        self._fit_mode = "fit_window"
        rect = self.sceneRect()
        if (
            rect.isEmpty()
            or not math.isfinite(rect.width())
            or not math.isfinite(rect.height())
            or self.viewport().width() <= 0
            or self.viewport().height() <= 0
        ):
            return
        self.fitInView(rect, QtCore.Qt.KeepAspectRatio)
        self._refresh_overlay_render_metrics()
        self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()

    def fit_to_width(self) -> None:
        self._fit_mode = "fit_width"
        rect = self.sceneRect()
        if (
            rect.isEmpty()
            or not math.isfinite(rect.width())
            or rect.width() <= 0.0
            or self.viewport().width() <= 0
        ):
            return
        self.resetTransform()
        viewport_width = float(self.viewport().width())
        factor = viewport_width / float(rect.width())
        if not math.isfinite(factor) or factor <= 0.0:
            return
        self.scale(factor, factor)
        self._refresh_overlay_render_metrics()
        self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()

    def fit_to_selection(self, shapes=None) -> bool:
        target_shapes = list(
            shapes if shapes is not None else (self.selectedShapes or [])
        )
        if not target_shapes:
            return False
        bbox = shapes_bounding_box(target_shapes)
        if bbox is None:
            return False
        min_x, min_y, max_x, max_y = bbox
        width = max(16.0, float(max_x - min_x))
        height = max(16.0, float(max_y - min_y))
        pad_x = width * 0.125
        pad_y = height * 0.125
        target_rect = QtCore.QRectF(
            min_x - pad_x,
            min_y - pad_y,
            width + 2.0 * pad_x,
            height + 2.0 * pad_y,
        )
        self._fit_mode = "manual"
        self.fitInView(target_rect, QtCore.Qt.KeepAspectRatio)
        self._refresh_overlay_render_metrics()
        self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()
        return True


__all__ = [
    "TiledViewportTilesMixin",
]
