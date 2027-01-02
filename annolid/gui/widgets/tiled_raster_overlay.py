"""Raster and label overlay layer management and transform-handle interaction for TiledImageView."""

from __future__ import annotations

import math

import numpy as np
from qtpy import QtCore, QtGui

from annolid.gui.label_image_overlay import label_entry_text
from annolid.gui.tile_scheduler import TileRequestScheduler
from annolid.gui.widgets.tiled_graphics_items import _RasterOverlayRuntime
from annolid.gui.widgets.tiled_overlay_geometry import (
    RASTER_OVERLAY_ARROW_HANDLES,
    TileCache,
    compute_raster_overlay_arrow_drag_transform,
    compute_raster_overlay_handles,
    label_scene_to_level0,
    normalize_angle_deg,
    opt_float,
    opt_int,
    overlay_affine_matrix,
    overlay_scene_from_local,
    raster_overlay_axis_scene_vectors,
    raster_overlay_scene_bounds,
    raster_overlay_scene_center,
    raster_overlay_scene_corners,
    rotation_angle_deg,
)
from annolid.io.large_image import LargeImageBackend
from annolid.utils.logger import logger

_CURSOR_MOVE = QtCore.Qt.ClosedHandCursor


class TiledRasterOverlayMixin:
    """Raster image overlays, label image overlays, and interactive alignment handles."""

    def _rebuild_label_scheduler(self, *, reuse_cache: bool = False) -> None:
        try:
            self._label_tile_scheduler.shutdown()
        except Exception as exc:
            logger.debug("Failed shutting down label tile scheduler: %s", exc)
        bound_backend = self._label_backend
        bound_opacity = float(self._label_overlay_opacity)
        bound_selected = self._selected_label_value
        if reuse_cache and getattr(self, "_label_tile_cache", None) is not None:
            self._label_tile_cache.clear()
        else:
            self._label_tile_cache = TileCache()
        self._label_tile_scheduler = TileRequestScheduler(
            cache_get=self._label_tile_cache.get,
            cache_put=self._label_tile_cache.put,
            load_tile=lambda key,
            _backend=bound_backend,
            _opacity=bound_opacity,
            _selected=bound_selected: self._load_label_tile(
                key,
                backend=_backend,
                opacity=_opacity,
                selected_label=_selected,
                use_snapshot=True,
            ),
            async_load=True,
        )

    def set_label_layer(
        self,
        backend: LargeImageBackend,
        *,
        opacity: float = 0.45,
        mapping: dict[int, dict] | None = None,
        source_path: str | None = None,
        mapping_path: str | None = None,
        visible: bool = True,
        page_index: int | None = None,
        transform: dict | None = None,
    ) -> None:
        self._label_backend = backend
        raw_opacity = float(opacity) if math.isfinite(float(opacity)) else 0.45
        self._label_overlay_opacity = max(0.0, min(1.0, raw_opacity))
        self._label_mapping = dict(mapping or {})
        self._label_source_path = str(source_path or "")
        self._label_mapping_path = str(mapping_path or "")
        self._label_overlay_visible = bool(visible)
        self._label_page_index = max(0, int(page_index or 0))
        if isinstance(transform, dict):
            self._label_transform = {
                "tx": opt_float(transform, "tx", 0.0),
                "ty": opt_float(transform, "ty", 0.0),
                "sx": max(1e-6, opt_float(transform, "sx", 1.0)),
                "sy": max(1e-6, opt_float(transform, "sy", 1.0)),
                "rotation_deg": opt_float(transform, "rotation_deg", 0.0),
            }
        else:
            self._label_transform = {
                "tx": 0.0,
                "ty": 0.0,
                "sx": 1.0,
                "sy": 1.0,
                "rotation_deg": 0.0,
            }
        self._rebuild_label_scheduler()
        self._clear_label_value_cache()
        self._clear_label_tile_items()
        self._refresh_visible_label_tiles()
        self._notify_host_large_image_document_changed()

    def clear_label_layer(self) -> None:
        self._label_backend = None
        self._label_mapping = {}
        self._label_overlay_visible = True
        self._selected_label_value = None
        self._label_source_path = None
        self._label_mapping_path = None
        self._label_page_index = 0
        self._label_transform = {
            "tx": 0.0,
            "ty": 0.0,
            "sx": 1.0,
            "sy": 1.0,
            "rotation_deg": 0.0,
        }
        self._rebuild_label_scheduler()
        self._clear_label_value_cache()
        self._last_hovered_label_value = None
        self._last_label_level = 0
        self._last_label_visible_tile_count = 0
        self._clear_label_tile_items()
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()

    def label_layer_backend(self) -> LargeImageBackend | None:
        return self._label_backend

    def set_label_mapping(
        self, mapping: dict[int, dict] | None, *, mapping_path: str | None = None
    ) -> None:
        self._label_mapping = dict(mapping or {})
        self._label_mapping_path = str(mapping_path or "")
        self._notify_host_large_image_document_changed()

    def set_label_layer_opacity(self, opacity: float) -> None:
        raw = float(opacity)
        if not math.isfinite(raw):
            return
        normalized = max(0.0, min(1.0, raw))
        if abs(normalized - self._label_overlay_opacity) < 1e-6:
            return
        self._label_overlay_opacity = normalized
        self._rebuild_label_scheduler(reuse_cache=True)
        self._clear_label_tile_items()
        self._refresh_visible_label_tiles()
        self._notify_host_large_image_document_changed()

    def set_label_layer_visible(self, visible: bool) -> None:
        visible_flag = bool(visible)
        if visible_flag == self._label_overlay_visible:
            return
        self._label_overlay_visible = visible_flag
        if not visible_flag:
            self._label_tile_scheduler.reset()
            self._clear_label_tile_items()
        self._refresh_visible_label_tiles()
        self._notify_host_large_image_document_changed()

    def label_layer_visible(self) -> bool:
        return bool(self._label_overlay_visible)

    def _clear_label_tile_items(self) -> None:
        for item in self._label_tile_items.values():
            self._scene.removeItem(item)
        self._label_tile_items.clear()

    def _clear_label_value_cache(self) -> None:
        self._label_value_tile_cache.clear()

    def set_raster_overlay_layers(self, layers: list[dict]) -> None:
        self.clear_raster_overlay_layers(notify=False)
        ordered_layers = sorted(
            list(layers or []),
            key=lambda layer: opt_float(layer or {}, "z_index", 0.0),
        )
        for layer in ordered_layers:
            layer_id = str(layer.get("id") or "").strip()
            backend = layer.get("backend")
            if not layer_id or backend is None:
                continue
            existing = self._raster_overlay_layers.pop(layer_id, None)
            if existing is not None and existing.tile_scheduler is not None:
                try:
                    existing.tile_scheduler.shutdown()
                except Exception as exc:
                    logger.debug(
                        "Failed shutting down replaced raster overlay scheduler %s: %s",
                        layer_id,
                        exc,
                    )
            runtime = _RasterOverlayRuntime(
                layer_id=layer_id,
                name=str(layer.get("name") or layer_id),
                backend=backend,
                source_path=str(layer.get("source_path") or ""),
                visible=bool(layer.get("visible", True)),
                opacity=max(0.0, min(1.0, opt_float(layer, "opacity", 1.0))),
                z_index=opt_float(layer, "z_index", 10.0),
                page_index=max(0, opt_int(layer, "page_index", 0)),
                page_locked=bool(layer.get("page_locked", False)),
                tx=opt_float(layer, "tx", 0.0),
                ty=opt_float(layer, "ty", 0.0),
                sx=max(1e-6, opt_float(layer, "sx", 1.0)),
                sy=max(1e-6, opt_float(layer, "sy", 1.0)),
                rotation_deg=opt_float(layer, "rotation_deg", 0.0),
            )
            runtime.tile_scheduler = TileRequestScheduler(
                cache_get=runtime.tile_cache.get,
                cache_put=runtime.tile_cache.put,
                load_tile=lambda key,
                _layer_id=layer_id,
                _backend=backend: self._load_raster_overlay_tile(
                    _layer_id, key, backend=_backend
                ),
                async_load=True,
            )
            self._raster_overlay_layers[layer_id] = runtime
        self._refresh_visible_raster_overlay_tiles()
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()

    def clear_raster_overlay_layers(self, *, notify: bool = True) -> None:
        self._end_raster_overlay_arrow_drag()
        self._end_raster_overlay_drag()
        for runtime in list(self._raster_overlay_layers.values()):
            scheduler = runtime.tile_scheduler
            if scheduler is not None:
                try:
                    scheduler.shutdown()
                except Exception as exc:
                    logger.debug(
                        "Failed shutting down raster overlay tile scheduler: %s", exc
                    )
            self.invalidate_display_range(runtime.backend)
            for item in list(runtime.tile_items.values()):
                self._scene.removeItem(item)
            runtime.tile_items.clear()
        self._raster_overlay_layers.clear()
        if notify:
            self._refresh_visible_raster_overlay_tiles()
            self._refresh_status_overlay()
            self._notify_host_large_image_document_changed()

    def set_raster_overlay_layer_visible(self, layer_id: str, visible: bool) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        visible_flag = bool(visible)
        if visible_flag == bool(runtime.visible):
            return False
        runtime.visible = visible_flag
        if not visible_flag:
            if self._raster_overlay_drag_layer_id == runtime.layer_id:
                self._end_raster_overlay_drag()
            if self._raster_overlay_arrow_layer_id == runtime.layer_id:
                self._end_raster_overlay_arrow_drag()
            if runtime.tile_scheduler is not None:
                runtime.tile_scheduler.reset()
            self._remove_stale_tile_items(
                runtime.tile_items,
                list(runtime.tile_items.keys()),
            )
            runtime.current_visible_keys = ()
            runtime.last_visible_tile_count = 0
        self._refresh_visible_raster_overlay_tiles()
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()
        return True

    def set_base_raster_visible(self, visible: bool) -> bool:
        visible_flag = bool(visible)
        if visible_flag == bool(self._base_raster_visible):
            return False
        self._base_raster_visible = visible_flag
        self._pixmap_item.setVisible(visible_flag)
        if not visible_flag:
            self._tile_scheduler.reset()
            self._remove_stale_tile_items(
                self._tile_items, list(self._tile_items.keys())
            )
            self._current_visible_raster_keys = ()
            self._last_visible_tile_count = 0
        self._refresh_visible_tiles_now()
        self._notify_host_large_image_document_changed()
        return True

    def base_raster_visible(self) -> bool:
        return bool(self._base_raster_visible)

    def set_raster_overlay_layer_opacity(self, layer_id: str, opacity: float) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        raw = float(opacity)
        if not math.isfinite(raw):
            return False
        normalized = max(0.0, min(1.0, raw))
        if abs(float(runtime.opacity) - normalized) < 1e-6:
            return False
        runtime.opacity = float(normalized)
        for item in list(runtime.tile_items.values()):
            try:
                item.setOpacity(runtime.opacity)
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed updating raster overlay tile opacity for %s: %s",
                    layer_id,
                    exc,
                )
        self.viewport().update()
        self._notify_host_large_image_document_changed()
        return True

    def set_raster_overlay_layer_name(self, layer_id: str, name: str) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        normalized = str(name or "").strip()
        if not normalized:
            return False
        if str(runtime.name) == normalized:
            return False
        runtime.name = normalized
        self._notify_host_large_image_document_changed()
        return True

    def set_raster_overlay_layer_z_index(self, layer_id: str, z_index: float) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        normalized = float(z_index)
        if not math.isfinite(normalized):
            return False
        if abs(float(runtime.z_index) - normalized) < 1e-9:
            return False
        runtime.z_index = normalized
        for key, item in list(runtime.tile_items.items()):
            try:
                item.setZValue(self._raster_overlay_tile_z(normalized, key.level))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed updating raster overlay tile z-value for %s: %s",
                    layer_id,
                    exc,
                )
                continue
        self.viewport().update()
        self._notify_host_large_image_document_changed()
        return True

    def set_raster_overlay_layer_transform(
        self,
        layer_id: str,
        *,
        tx: float | None = None,
        ty: float | None = None,
        sx: float | None = None,
        sy: float | None = None,
        rotation_deg: float | None = None,
    ) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        next_tx = float(runtime.tx if tx is None else tx)
        next_ty = float(runtime.ty if ty is None else ty)
        raw_sx = float(runtime.sx if sx is None else sx)
        raw_sy = float(runtime.sy if sy is None else sy)
        next_rotation = float(
            runtime.rotation_deg if rotation_deg is None else rotation_deg
        )
        if not all(
            math.isfinite(v) for v in (next_tx, next_ty, raw_sx, raw_sy, next_rotation)
        ):
            return False
        next_sx = max(1e-6, raw_sx)
        next_sy = max(1e-6, raw_sy)
        if (
            abs(float(runtime.tx) - next_tx) < 1e-9
            and abs(float(runtime.ty) - next_ty) < 1e-9
            and abs(float(runtime.sx) - next_sx) < 1e-9
            and abs(float(runtime.sy) - next_sy) < 1e-9
            and abs(float(runtime.rotation_deg) - next_rotation) < 1e-9
        ):
            return False
        runtime.tx = next_tx
        runtime.ty = next_ty
        runtime.sx = next_sx
        runtime.sy = next_sy
        runtime.rotation_deg = next_rotation
        self._update_existing_tile_items(
            backend=runtime.backend,
            item_map=runtime.tile_items,
            z_value_for_key=lambda key, z=runtime.z_index: self._raster_overlay_tile_z(
                z, key.level
            ),
            tx=float(runtime.tx),
            ty=float(runtime.ty),
            sx=float(runtime.sx),
            sy=float(runtime.sy),
            rotation_deg=float(runtime.rotation_deg),
            item_opacity=runtime.opacity,
        )
        self.viewport().update()
        self._queue_visible_tiles_refresh()
        self._notify_host_large_image_document_changed()
        return True

    def remove_raster_overlay_layer(self, layer_id: str) -> bool:
        runtime = self._raster_overlay_layers.pop(str(layer_id or ""), None)
        if runtime is None:
            return False
        if self._raster_overlay_drag_layer_id == runtime.layer_id:
            self._end_raster_overlay_drag()
        if self._raster_overlay_arrow_layer_id == runtime.layer_id:
            self._end_raster_overlay_arrow_drag()
        scheduler = runtime.tile_scheduler
        if scheduler is not None:
            try:
                scheduler.shutdown()
            except Exception as exc:
                logger.debug(
                    "Failed shutting down removed raster overlay tile scheduler: %s",
                    exc,
                )
        self.invalidate_display_range(runtime.backend)
        self._remove_stale_tile_items(
            runtime.tile_items,
            list(runtime.tile_items.keys()),
        )
        runtime.tile_items.clear()
        runtime.current_visible_keys = ()
        runtime.last_visible_tile_count = 0
        self._refresh_visible_raster_overlay_tiles()
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()
        return True

    def raster_overlay_layers_state(self) -> list[dict]:
        state = []
        ordered_runtimes = sorted(
            self._raster_overlay_layers.values(),
            key=lambda runtime: float(runtime.z_index),
        )
        for runtime in ordered_runtimes:
            state.append(
                {
                    "id": str(runtime.layer_id),
                    "name": str(runtime.name),
                    "source_path": str(runtime.source_path),
                    "visible": bool(runtime.visible),
                    "opacity": float(runtime.opacity),
                    "z_index": float(runtime.z_index),
                    "page_index": int(runtime.page_index),
                    "page_locked": bool(runtime.page_locked),
                    "tx": float(runtime.tx),
                    "ty": float(runtime.ty),
                    "sx": float(runtime.sx),
                    "sy": float(runtime.sy),
                    "rotation_deg": float(runtime.rotation_deg),
                }
            )
        return state

    def _reset_raster_overlay_runtime_tiles(
        self, runtime: _RasterOverlayRuntime
    ) -> None:
        self._remove_stale_tile_items(
            runtime.tile_items, list(runtime.tile_items.keys())
        )
        runtime.tile_cache.clear()
        if runtime.tile_scheduler is not None:
            runtime.tile_scheduler.reset()
        runtime.current_visible_keys = ()
        runtime.last_visible_tile_count = 0

    def set_raster_overlay_layer_page(
        self,
        layer_id: str,
        page_index: int,
        *,
        lock_page: bool | None = None,
    ) -> bool:
        runtime = self._raster_overlay_layers.get(str(layer_id or ""))
        if runtime is None:
            return False
        backend = runtime.backend
        try:
            page_count = max(
                1, int(getattr(backend, "get_page_count", lambda: 1)() or 1)
            )
        except Exception as exc:
            logger.debug(
                "Failed reading page count for raster overlay %s: %s", layer_id, exc
            )
            page_count = 1
        normalized = max(0, min(int(page_index), page_count - 1))
        if int(runtime.page_index) == normalized:
            if lock_page is not None:
                runtime.page_locked = bool(lock_page)
            return False
        # Cancel pending async reads BEFORE mutating backend page index to prevent cross-page mixing.
        self._reset_raster_overlay_runtime_tiles(runtime)
        try:
            backend.set_page(normalized)
        except Exception as exc:
            logger.debug(
                "Failed setting page %s for raster overlay %s: %s",
                normalized,
                layer_id,
                exc,
            )
            return False
        runtime.page_index = normalized
        if lock_page is not None:
            runtime.page_locked = bool(lock_page)
        self._refresh_visible_raster_overlay_tiles()
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()
        return True

    def sync_raster_overlay_pages(
        self,
        *,
        base_page: int,
        base_page_count: int,
    ) -> None:
        changed = False
        target_page = int(base_page)
        for runtime in self._raster_overlay_layers.values():
            if bool(runtime.page_locked):
                continue
            backend = runtime.backend
            try:
                overlay_page_count = int(
                    getattr(backend, "get_page_count", lambda: 1)() or 1
                )
            except Exception as exc:
                logger.debug(
                    "Failed reading overlay page count during sync for %s: %s",
                    runtime.layer_id,
                    exc,
                )
                overlay_page_count = 1
            if overlay_page_count != int(base_page_count) or overlay_page_count <= 1:
                continue
            if int(runtime.page_index) == target_page:
                continue
            self._reset_raster_overlay_runtime_tiles(runtime)
            try:
                backend.set_page(target_page)
            except Exception as exc:
                logger.debug(
                    "Failed syncing overlay %s to page %s: %s",
                    runtime.layer_id,
                    target_page,
                    exc,
                )
                continue
            runtime.page_index = target_page
            changed = True
        if changed:
            self._refresh_visible_raster_overlay_tiles()
            self._refresh_status_overlay()
            self._notify_host_large_image_document_changed()

    def set_selected_label_value(self, label_value: int | None) -> None:
        normalized = None
        if label_value is not None:
            value = int(label_value)
            normalized = value if value > 0 else None
        if normalized == self._selected_label_value:
            return
        self._selected_label_value = normalized
        self._rebuild_label_scheduler(reuse_cache=True)
        self._clear_label_tile_items()
        self._refresh_visible_label_tiles()
        self._notify_host_large_image_document_changed()

    def selected_label_value(self) -> int | None:
        return self._selected_label_value

    def label_overlay_state(self) -> dict:
        return {
            "source_path": str(self._label_source_path or ""),
            "mapping_path": str(self._label_mapping_path or ""),
            "opacity": float(self._label_overlay_opacity),
            "visible": bool(self._label_overlay_visible),
            "selected_label": self._selected_label_value,
            "page_index": int(self._label_page_index),
            "transform": dict(self._label_transform),
        }

    def _selected_raster_overlay_layer_id(self) -> str | None:
        host = getattr(self, "_host_window", None)
        getter = getattr(host, "selectedRasterOverlayLayerId", None)
        if callable(getter):
            try:
                layer_id = str(getter() or "")
            except Exception as exc:
                logger.debug(
                    "Failed reading selected raster overlay layer id from host: %s",
                    exc,
                )
                layer_id = ""
            if layer_id:
                return layer_id
        return None

    def _raster_overlay_runtime(self, layer_id: str):
        return self._raster_overlay_layers.get(str(layer_id or ""))

    def set_raster_overlay_arrow_mode(self, enabled: bool) -> None:
        enabled_flag = bool(enabled)
        if enabled_flag == bool(self._raster_overlay_arrow_mode):
            return
        self._raster_overlay_arrow_mode = enabled_flag
        if not enabled_flag:
            self._end_raster_overlay_arrow_drag()
        self.viewport().update()

    def _selected_raster_overlay_runtime(
        self,
    ) -> tuple[str, _RasterOverlayRuntime] | None:
        layer_id = self._selected_raster_overlay_layer_id()
        if not layer_id:
            return None
        runtime = self._raster_overlay_runtime(layer_id)
        if runtime is None:
            return None
        return str(layer_id), runtime

    def _raster_overlay_scene_bounds(
        self, runtime: _RasterOverlayRuntime
    ) -> QtCore.QRectF:
        return raster_overlay_scene_bounds(
            content_size=self._content_size,
            tx=float(runtime.tx),
            ty=float(runtime.ty),
            sx=float(runtime.sx),
            sy=float(runtime.sy),
        )

    def _raster_overlay_scene_center(
        self, runtime: _RasterOverlayRuntime
    ) -> QtCore.QPointF:
        return raster_overlay_scene_center(
            content_size=self._content_size,
            tx=float(runtime.tx),
            ty=float(runtime.ty),
            sx=float(runtime.sx),
            sy=float(runtime.sy),
        )

    @staticmethod
    def _overlay_affine_matrix(
        *, sx: float, sy: float, rotation_deg: float
    ) -> tuple[float, float, float, float]:
        return overlay_affine_matrix(sx=sx, sy=sy, rotation_deg=rotation_deg)

    def _overlay_scene_from_local(
        self,
        *,
        local_x: float,
        local_y: float,
        tx: float,
        ty: float,
        sx: float,
        sy: float,
        rotation_deg: float,
    ) -> QtCore.QPointF:
        return overlay_scene_from_local(
            content_size=self._content_size,
            local_x=local_x,
            local_y=local_y,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )

    def _raster_overlay_scene_corners(
        self, runtime: _RasterOverlayRuntime
    ) -> dict[str, QtCore.QPointF]:
        return raster_overlay_scene_corners(
            content_size=self._content_size,
            tx=float(runtime.tx),
            ty=float(runtime.ty),
            sx=float(runtime.sx),
            sy=float(runtime.sy),
            rotation_deg=float(runtime.rotation_deg),
        )

    def _raster_overlay_axis_scene_vectors(
        self, runtime: _RasterOverlayRuntime
    ) -> tuple[QtCore.QPointF, QtCore.QPointF]:
        return raster_overlay_axis_scene_vectors(
            sx=float(runtime.sx),
            sy=float(runtime.sy),
            rotation_deg=float(runtime.rotation_deg),
        )

    def _raster_overlay_arrow_handles(
        self, runtime: _RasterOverlayRuntime
    ) -> dict[str, dict]:
        return compute_raster_overlay_handles(
            corners=self._raster_overlay_scene_corners(runtime),
            center=self._raster_overlay_scene_center(runtime),
            view_scale=float(self.current_scale() or 1.0),
        )

    def _rotation_angle_deg(
        self, *, center: QtCore.QPointF, target: QtCore.QPointF
    ) -> float:
        return rotation_angle_deg(center=center, target=target)

    @staticmethod
    def _normalize_angle_deg(value: float) -> float:
        return normalize_angle_deg(value)

    def _hit_raster_overlay_arrow_handle(self, scene_pos: QtCore.QPointF) -> str | None:
        selected = self._selected_raster_overlay_runtime()
        if selected is None:
            return None
        _layer_id, runtime = selected
        if not bool(getattr(runtime, "visible", True)):
            return None
        handles = self._raster_overlay_arrow_handles(runtime)
        for handle, payload in handles.items():
            hit_rect = payload.get("hit")
            if isinstance(hit_rect, QtCore.QRectF) and hit_rect.contains(scene_pos):
                return str(handle)
        return None

    def _start_raster_overlay_arrow_drag(
        self, handle: str, scene_pos: QtCore.QPointF
    ) -> bool:
        selected = self._selected_raster_overlay_runtime()
        if selected is None:
            return False
        layer_id, runtime = selected
        if not bool(getattr(runtime, "visible", True)):
            return False
        handle_name = str(handle or "").strip().lower()
        if handle_name not in RASTER_OVERLAY_ARROW_HANDLES:
            return False
        self._raster_overlay_arrow_dragging = True
        self._raster_overlay_arrow_handle = handle_name
        self._raster_overlay_arrow_layer_id = str(layer_id)
        self._raster_overlay_arrow_start_pos = QtCore.QPointF(scene_pos)
        self._raster_overlay_arrow_start_tx = float(runtime.tx)
        self._raster_overlay_arrow_start_ty = float(runtime.ty)
        self._raster_overlay_arrow_start_sx = max(1e-6, float(runtime.sx))
        self._raster_overlay_arrow_start_sy = max(1e-6, float(runtime.sy))
        self._raster_overlay_arrow_start_rotation = float(runtime.rotation_deg)
        self._raster_overlay_arrow_start_angle_deg = None
        if handle_name == "rotate":
            center = self._raster_overlay_scene_center(runtime)
            self._raster_overlay_arrow_start_angle_deg = self._rotation_angle_deg(
                center=center, target=scene_pos
            )
        cursor = QtCore.Qt.SizeVerCursor
        if handle_name in {"left", "right"}:
            cursor = QtCore.Qt.SizeHorCursor
        elif handle_name in {"nw", "se"}:
            cursor = QtCore.Qt.SizeFDiagCursor
        elif handle_name in {"ne", "sw"}:
            cursor = QtCore.Qt.SizeBDiagCursor
        elif handle_name == "rotate":
            cursor = QtCore.Qt.ClosedHandCursor
        self.overrideCursor(cursor)
        if handle_name == "rotate":
            self._set_hover_feedback(self.tr("Drag handle to rotate raster overlay"))
        else:
            self._set_hover_feedback(self.tr("Drag arrow to resize raster overlay"))
        return True

    def _apply_raster_overlay_arrow_drag(self, scene_pos: QtCore.QPointF) -> bool:
        layer_id = str(self._raster_overlay_arrow_layer_id or "")
        handle = str(self._raster_overlay_arrow_handle or "")
        if (
            not self._raster_overlay_arrow_dragging
            or not layer_id
            or handle not in RASTER_OVERLAY_ARROW_HANDLES
        ):
            return False
        host = getattr(self, "_host_window", None)
        setter = getattr(host, "setRasterImageLayerTransform", None)
        if not callable(setter):
            return False
        start_pos = self._raster_overlay_arrow_start_pos
        if start_pos is None:
            return False
        computed = compute_raster_overlay_arrow_drag_transform(
            handle=handle,
            content_size=self._content_size,
            start_pos=start_pos,
            scene_pos=scene_pos,
            start_tx=float(self._raster_overlay_arrow_start_tx),
            start_ty=float(self._raster_overlay_arrow_start_ty),
            start_sx=float(self._raster_overlay_arrow_start_sx),
            start_sy=float(self._raster_overlay_arrow_start_sy),
            start_rotation_deg=float(self._raster_overlay_arrow_start_rotation),
            start_angle_deg=self._raster_overlay_arrow_start_angle_deg,
        )
        if computed is None:
            return False
        (
            next_tx,
            next_ty,
            next_sx,
            next_sy,
            next_rotation,
            next_start_angle,
        ) = computed
        if next_start_angle is not None:
            self._raster_overlay_arrow_start_angle_deg = float(next_start_angle)
        try:
            changed = bool(
                setter(
                    layer_id,
                    tx=float(next_tx),
                    ty=float(next_ty),
                    sx=float(next_sx),
                    sy=float(next_sy),
                    rotation_deg=float(next_rotation),
                )
            )
        except Exception as exc:
            logger.debug(
                "Failed applying raster overlay arrow transform for %s: %s",
                layer_id,
                exc,
            )
            changed = False
        if changed:
            self.viewport().update()
        return changed

    def _end_raster_overlay_arrow_drag(self) -> None:
        if not self._raster_overlay_arrow_dragging:
            return
        self._raster_overlay_arrow_dragging = False
        self._raster_overlay_arrow_handle = None
        self._raster_overlay_arrow_layer_id = None
        self._raster_overlay_arrow_start_pos = None
        self._raster_overlay_arrow_start_tx = 0.0
        self._raster_overlay_arrow_start_ty = 0.0
        self._raster_overlay_arrow_start_sx = 1.0
        self._raster_overlay_arrow_start_sy = 1.0
        self._raster_overlay_arrow_start_rotation = 0.0
        self._raster_overlay_arrow_start_angle_deg = None
        self.restoreCursor()
        self._notify_host_large_image_document_changed()
        self.viewport().update()

    def _start_raster_overlay_drag(
        self, layer_id: str, scene_pos: QtCore.QPointF
    ) -> bool:
        runtime = self._raster_overlay_runtime(layer_id)
        if runtime is None or not bool(getattr(runtime, "visible", True)):
            return False
        host = getattr(self, "_host_window", None)
        ensure_context = getattr(host, "_ensure_raster_alignment_context", None)
        if callable(ensure_context):
            try:
                ensure_context(layer_id)
            except Exception as exc:
                logger.debug(
                    "Failed preparing raster alignment context for %s: %s",
                    layer_id,
                    exc,
                )
        self._dragging_raster_overlay = True
        self._raster_overlay_drag_layer_id = str(layer_id or "")
        self._raster_overlay_drag_start_pos = QtCore.QPointF(scene_pos)
        self._raster_overlay_drag_start_tx = float(runtime.tx)
        self._raster_overlay_drag_start_ty = float(runtime.ty)
        self._active_shape = None
        self._active_vertex_index = None
        self._active_edge_index = None
        self._dragging_shape = False
        self._dragging_shared_boundary = False
        self.overrideCursor(_CURSOR_MOVE)
        self._set_hover_feedback(self.tr("Drag to align raster overlay"))
        return True

    def _apply_raster_overlay_drag(self, scene_pos: QtCore.QPointF) -> bool:
        layer_id = str(self._raster_overlay_drag_layer_id or "")
        runtime = self._raster_overlay_runtime(layer_id)
        if (
            not layer_id
            or runtime is None
            or self._raster_overlay_drag_start_pos is None
        ):
            return False
        delta_x = float(scene_pos.x()) - float(self._raster_overlay_drag_start_pos.x())
        delta_y = float(scene_pos.y()) - float(self._raster_overlay_drag_start_pos.y())
        next_tx = float(self._raster_overlay_drag_start_tx) + delta_x
        next_ty = float(self._raster_overlay_drag_start_ty) + delta_y
        host = getattr(self, "_host_window", None)
        setter = getattr(host, "setRasterImageLayerTransform", None)
        if not callable(setter):
            return False
        try:
            moved = bool(
                setter(
                    layer_id,
                    tx=next_tx,
                    ty=next_ty,
                    sx=float(runtime.sx),
                    sy=float(runtime.sy),
                )
            )
        except Exception as exc:
            logger.debug(
                "Failed applying raster overlay drag transform for %s: %s",
                layer_id,
                exc,
            )
            moved = False
        if not moved:
            return False
        return True

    def _end_raster_overlay_drag(self) -> None:
        if not self._dragging_raster_overlay:
            return
        self._dragging_raster_overlay = False
        self._raster_overlay_drag_layer_id = None
        self._raster_overlay_drag_start_pos = None
        self._raster_overlay_drag_start_tx = 0.0
        self._raster_overlay_drag_start_ty = 0.0
        self.restoreCursor()
        self._notify_host_large_image_document_changed()

    def _handle_raster_overlay_arrow_hover(self, scene_pos: QtCore.QPointF) -> bool:
        if not bool(self._raster_overlay_arrow_mode):
            return False
        handle = self._hit_raster_overlay_arrow_handle(scene_pos)
        if handle in {"left", "right"}:
            self.overrideCursor(QtCore.Qt.SizeHorCursor)
            self._set_hover_feedback(
                self.tr("Drag arrow to resize left/right"),
                status=self._scene_xy_text(scene_pos),
            )
            return True
        if handle in {"nw", "se"}:
            self.overrideCursor(QtCore.Qt.SizeFDiagCursor)
            self._set_hover_feedback(
                self.tr("Drag corner to resize proportionally"),
                status=self._scene_xy_text(scene_pos),
            )
            return True
        if handle in {"ne", "sw"}:
            self.overrideCursor(QtCore.Qt.SizeBDiagCursor)
            self._set_hover_feedback(
                self.tr("Drag corner to resize proportionally"),
                status=self._scene_xy_text(scene_pos),
            )
            return True
        if handle in {"top", "bottom"}:
            self.overrideCursor(QtCore.Qt.SizeVerCursor)
            self._set_hover_feedback(
                self.tr("Drag arrow to resize top/bottom"),
                status=self._scene_xy_text(scene_pos),
            )
            return True
        if handle == "rotate":
            self.overrideCursor(QtCore.Qt.OpenHandCursor)
            self._set_hover_feedback(
                self.tr("Drag handle to rotate raster overlay"),
                status=self._scene_xy_text(scene_pos),
            )
            return True
        return False

    def _label_scene_to_level0(
        self, scene_pos: QtCore.QPointF
    ) -> tuple[int, int] | None:
        backend = self._label_backend
        if backend is None:
            return None
        return label_scene_to_level0(
            scene_pos,
            content_size=self._content_size,
            level0_size=backend.get_level_shape(0),
            transform=self._label_transform,
        )

    def label_value_at(self, scene_pos: QtCore.QPointF) -> int | None:
        backend = self._label_backend
        if backend is None:
            return None
        coords = self._label_scene_to_level0(scene_pos)
        if coords is None:
            return None
        x, y = coords
        tile_x = x // self.tile_size
        tile_y = y // self.tile_size
        page_getter = getattr(backend, "get_current_page", None)
        try:
            page_idx = int(page_getter() or 0) if callable(page_getter) else 0
        except Exception:
            page_idx = int(self._label_page_index or 0)
        key = (id(backend), page_idx, tile_x, tile_y)
        cached = self._label_value_tile_cache.get(key)
        if cached is not None:
            self._label_value_tile_cache.move_to_end(key)
        else:
            try:
                region = backend.read_region(
                    tile_x * self.tile_size,
                    tile_y * self.tile_size,
                    self.tile_size,
                    self.tile_size,
                    level=0,
                )
            except Exception as exc:
                logger.debug(
                    "Failed reading label tile (%s, %s): %s", tile_x, tile_y, exc
                )
                return None
            cached = np.asarray(region)
            self._label_value_tile_cache[key] = cached
            self._label_value_tile_cache.move_to_end(key)
            while len(self._label_value_tile_cache) > 64:
                self._label_value_tile_cache.popitem(last=False)
        local_y = y - (tile_y * self.tile_size)
        local_x = x - (tile_x * self.tile_size)
        while cached.ndim > 2 and cached.shape[-1] == 1:
            cached = cached[..., 0]
        while cached.ndim > 2 and cached.shape[0] == 1:
            cached = cached[0]
        if cached.ndim != 2:
            return None
        if (
            local_y < 0
            or local_y >= cached.shape[0]
            or local_x < 0
            or local_x >= cached.shape[1]
        ):
            return None
        try:
            return int(cached[local_y, local_x])
        except (IndexError, TypeError, ValueError) as exc:
            logger.debug("Failed reading label value at (%s, %s): %s", x, y, exc)
            return None

    def _update_label_hover_status(self, scene_pos: QtCore.QPointF) -> None:
        backend = self._label_backend
        host = getattr(self, "_host_window", None)
        if backend is None or host is None or not bool(self._label_overlay_visible):
            self._last_hovered_label_value = None
            return
        label_value = self.label_value_at(scene_pos)
        if label_value == self._last_hovered_label_value:
            return
        self._last_hovered_label_value = label_value
        if label_value is None:
            return
        if hasattr(host, "describeLabelImageOverlayValue"):
            try:
                text = host.describeLabelImageOverlayValue(label_value)
            except Exception as exc:
                logger.debug(
                    "Failed describing label overlay value %s via host: %s",
                    label_value,
                    exc,
                )
                text = label_entry_text(label_value, self._label_mapping)
        else:
            text = label_entry_text(label_value, self._label_mapping)
        post_status = getattr(host, "_post_window_status", None)
        if callable(post_status):
            post_status(str(text), 1500)

    def _draw_raster_overlay_arrow_handles(
        self, painter, runtime
    ) -> None:  # pragma: no cover - paint path
        corners = self._raster_overlay_scene_corners(runtime)
        nw = corners["nw"]
        ne = corners["ne"]
        se = corners["se"]
        sw = corners["sw"]
        handles = self._raster_overlay_arrow_handles(runtime)
        pen = QtGui.QPen(QtGui.QColor("#2aa3ff"))
        pen.setWidthF(1.5)
        pen.setCosmetic(True)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(pen)
        painter.setBrush(QtGui.QBrush(QtGui.QColor(42, 163, 255, 80)))
        outline = QtGui.QPolygonF([nw, ne, se, sw])
        painter.drawPolygon(outline)
        top_center = handles.get("top", {}).get("center")
        rotate_center = handles.get("rotate", {}).get("center")
        if isinstance(top_center, QtCore.QPointF) and isinstance(
            rotate_center, QtCore.QPointF
        ):
            painter.drawLine(top_center, rotate_center)
        for handle_name, payload in handles.items():
            center = payload.get("center")
            if not isinstance(center, QtCore.QPointF):
                continue
            scale = max(1e-6, float(self.current_scale() or 1.0))
            arrow_size = 9.0 * (1.0 / scale)
            path = QtGui.QPainterPath()
            if handle_name in {"left", "right", "top", "bottom"}:
                nx, ny = payload.get("normal", (0.0, -1.0))
                norm = max(1e-9, math.hypot(float(nx), float(ny)))
                ux = float(nx) / norm
                uy = float(ny) / norm
                px = -uy
                py = ux
                tip_x = center.x() + (ux * arrow_size)
                tip_y = center.y() + (uy * arrow_size)
                base_x = center.x() - (ux * arrow_size)
                base_y = center.y() - (uy * arrow_size)
                half_w = arrow_size * 0.75
                path.moveTo(tip_x, tip_y)
                path.lineTo(base_x + (px * half_w), base_y + (py * half_w))
                path.lineTo(base_x - (px * half_w), base_y - (py * half_w))
            elif handle_name == "rotate":
                painter.setBrush(QtGui.QBrush(QtGui.QColor("#0f87e8")))
                painter.drawEllipse(center, arrow_size * 0.7, arrow_size * 0.7)
                continue
            else:
                d = arrow_size * 0.85
                path.moveTo(center.x(), center.y() - d)
                path.lineTo(center.x() + d, center.y())
                path.lineTo(center.x(), center.y() + d)
                path.lineTo(center.x() - d, center.y())
            path.closeSubpath()
            painter.setBrush(QtGui.QBrush(QtGui.QColor("#2aa3ff")))
            painter.drawPath(path)
        painter.restore()


__all__ = [
    "TiledRasterOverlayMixin",
]
