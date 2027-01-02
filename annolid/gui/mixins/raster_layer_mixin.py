from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

from qtpy import QtWidgets

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.raster_layer_controller import RasterLayerController
from annolid.gui.status import post_window_status
from annolid.gui.viewer_layers import AffineTransform, RasterImageLayer
from annolid.utils.coerce import safe_float, safe_int
from annolid.utils.logger import logger


def _raster_layer_controller_for(window: object) -> RasterLayerController:
    return resolve_window_controller(
        window,
        mixin_cls=RasterLayerMixin,
        prop_name="raster_layer_controller",
        cache_attr="_raster_layer_controller",
        factory=RasterLayerController,
    )


def _opt_float(mapping: dict | None, key: str, default: float) -> float:
    val = safe_float((mapping or {}).get(key), default=default)
    if val is None or not math.isfinite(val):
        return float(default)
    return float(val)


def _opt_int(mapping: dict | None, key: str, default: int) -> int:
    val = safe_int((mapping or {}).get(key), default=default)
    return int(default) if val is None else int(val)


def _find_raster_layer_record(records: list[dict], layer_id: str) -> dict | None:
    target = str(layer_id or "")
    for record in records:
        if str((record or {}).get("id") or "") == target:
            return record
    return None


def _normalized_path_key(raw_path: str | Path) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


class RasterLayerMixin:
    @property
    def raster_layer_controller(self) -> RasterLayerController:
        return _raster_layer_controller_for(self)

    def _mark_raster_layers_dirty(self) -> None:
        if hasattr(self, "setDirty"):
            try:
                self.setDirty()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed marking window dirty after raster layer change: %s", exc
                )

    def _base_raster_layer_z_index(self) -> float:
        raster = getattr(self, "currentRasterImageLayer", lambda: None)()
        try:
            raw_z = getattr(raster, "z_index", None)
            return -100.0 if raw_z is None else float(raw_z)
        except Exception:
            return -100.0

    def _reference_raster_layer_id(self, layer_id: str) -> str:
        target = str(layer_id or "").strip()
        if not target:
            return "raster_image"
        layers = sorted(
            list(getattr(self, "viewerLayerModels", lambda: [])() or []),
            key=lambda layer: float(getattr(layer, "z_index", 0.0) or 0.0),
        )
        current_index = next(
            (
                idx
                for idx, layer in enumerate(layers)
                if isinstance(layer, RasterImageLayer) and str(layer.id or "") == target
            ),
            -1,
        )
        if current_index < 0:
            return "raster_image"
        for index in range(current_index - 1, -1, -1):
            layer = layers[index]
            if isinstance(layer, RasterImageLayer):
                return str(layer.id or "raster_image")
        return "raster_image"

    def _ensure_raster_alignment_context(self, layer_id: str) -> None:
        target = str(layer_id or "").strip()
        if not target:
            return
        if hasattr(self, "setRasterImageLayerVisible"):
            try:
                self.setRasterImageLayerVisible(target, True)
            except Exception as exc:
                logger.debug(
                    "Failed making target raster layer %s visible: %s", target, exc
                )
        reference_layer_id = self._reference_raster_layer_id(target)
        if reference_layer_id == "raster_image":
            try:
                self.setBaseRasterImageVisible(True)
            except Exception as exc:
                logger.debug(
                    "Failed making base raster image visible for alignment: %s", exc
                )
            return
        if hasattr(self, "setRasterImageLayerVisible"):
            try:
                self.setRasterImageLayerVisible(reference_layer_id, True)
            except Exception as exc:
                logger.debug(
                    "Failed making reference raster layer %s visible: %s",
                    reference_layer_id,
                    exc,
                )

    def setBaseRasterImageVisible(self, visible: bool) -> bool:
        if str(getattr(self, "_active_image_view", "tiled") or "tiled") != "tiled":
            return False
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(large_view, "set_base_raster_visible"):
            return False
        changed = bool(large_view.set_base_raster_visible(bool(visible)))
        if not changed:
            return False
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["base_raster_visible"] = bool(visible)
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def _restoreBaseRasterImageVisibilityFromState(self) -> None:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(large_view, "set_base_raster_visible"):
            return
        data = getattr(self, "otherData", None)
        if not isinstance(data, dict):
            return
        visible = bool(data.get("base_raster_visible", True))
        try:
            large_view.set_base_raster_visible(visible)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "Failed restoring base raster visibility (%s): %s", visible, exc
            )

    def addRasterImageLayersFromPaths(self, paths: list[str]) -> int:
        normalized_paths = []
        for raw in list(paths or []):
            text = str(raw or "").strip()
            if not text:
                continue
            path = Path(text).expanduser()
            if not path.exists():
                continue
            try:
                resolved = str(path.resolve())
            except Exception:
                resolved = str(path)
            if resolved:
                normalized_paths.append(resolved)
        if not normalized_paths:
            return 0
        records = list(self._raster_layer_records())
        existing_sources = {
            _normalized_path_key((record or {}).get("source_path") or "")
            for record in records
        }
        next_z = (
            max([9.0] + [_opt_float(record, "z_index", 9.0) for record in records])
            + 1.0
        )
        added_ids: list[str] = []
        for source_path in normalized_paths:
            if source_path in existing_sources:
                continue
            existing_sources.add(source_path)
            layer_name = Path(source_path).name
            new_id = f"raster_overlay_{uuid4().hex[:10]}"
            records.append(
                {
                    "id": new_id,
                    "name": layer_name,
                    "source_path": source_path,
                    "visible": True,
                    "opacity": 1.0,
                    "page_index": 0,
                    "z_index": float(next_z),
                    "tx": 0.0,
                    "ty": 0.0,
                    "sx": 1.0,
                    "sy": 1.0,
                    "rotation_deg": 0.0,
                }
            )
            next_z += 1.0
            added_ids.append(new_id)
        if not added_ids:
            return 0
        self._set_raster_layer_records(records)
        self._restoreRasterImageLayersFromState()
        large_view = getattr(self, "large_image_view", None)
        mounted_ids = (
            {
                str(item.get("id") or "")
                for item in list(large_view.raster_overlay_layers_state() or [])
                if isinstance(item, dict)
            }
            if large_view is not None
            and hasattr(large_view, "raster_overlay_layers_state")
            and str(getattr(self, "_active_image_view", "") or "") == "tiled"
            else set(added_ids)
        )
        loaded_count = sum(1 for lid in added_ids if lid in mounted_ids)
        if loaded_count > 0:
            self._mark_raster_layers_dirty()
        return int(loaded_count)

    def rasterOverlayLayers(self) -> list[RasterImageLayer]:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(large_view, "raster_overlay_layers_state"):
            return []
        try:
            state_layers = list(large_view.raster_overlay_layers_state() or [])
        except Exception:
            state_layers = []
        layers: list[RasterImageLayer] = []
        ordered_layers = sorted(
            state_layers,
            key=lambda item: _opt_float(item, "z_index", 0.0),
        )
        for index, record in enumerate(ordered_layers):
            layer_id = str(record.get("id") or "")
            if not layer_id:
                continue
            name = str(
                record.get("name")
                or Path(str(record.get("source_path") or "")).name
                or layer_id
            )
            layers.append(
                RasterImageLayer(
                    id=layer_id,
                    name=name,
                    visible=bool(record.get("visible", True)),
                    opacity=max(0.0, min(1.0, _opt_float(record, "opacity", 1.0))),
                    locked=False,
                    z_index=_opt_float(record, "z_index", float(10 + index)),
                    transform=AffineTransform(
                        tx=_opt_float(record, "tx", 0.0),
                        ty=_opt_float(record, "ty", 0.0),
                        sx=max(1e-6, _opt_float(record, "sx", 1.0)),
                        sy=max(1e-6, _opt_float(record, "sy", 1.0)),
                        rotation_deg=_opt_float(record, "rotation_deg", 0.0),
                    ),
                    backend_page_index=_opt_int(record, "page_index", 0),
                    channel=None,
                )
            )
        return layers

    def importRasterImageLayers(self, _value: bool = False) -> None:
        image_path = str(getattr(self, "imagePath", "") or "")
        large_view = getattr(self, "large_image_view", None)
        if (
            not image_path
            or large_view is None
            or getattr(self, "_active_image_view", "") != "tiled"
        ):
            self.errorMessage(
                self.tr("TIFF Layers"),
                self.tr(
                    "Open a large TIFF image before importing additional TIFF layers."
                ),
            )
            return
        start_dir = str(Path(image_path).parent)
        filenames, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            self.tr("Import TIFF Layers"),
            start_dir,
            self.tr("TIFF files (*.tif *.tiff *.ome.tif *.ome.tiff);;All files (*)"),
        )
        if not filenames:
            return
        added = self.addRasterImageLayersFromPaths(list(filenames or []))
        if added <= 0:
            return
        post_window_status(self, self.tr("Loaded %d TIFF layer(s)") % int(added))

    def setRasterImageLayerVisible(self, layer_id: str, visible: bool) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(
            large_view, "set_raster_overlay_layer_visible"
        ):
            return False
        changed = bool(
            large_view.set_raster_overlay_layer_visible(layer_id, bool(visible))
        )
        if not changed:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is not None:
            target_record["visible"] = bool(visible)
            self._set_raster_layer_records(records)
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def setRasterImageLayerOpacity(self, layer_id: str, opacity: float) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        self._ensure_raster_alignment_context(layer_id)
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(
            large_view, "set_raster_overlay_layer_opacity"
        ):
            return False
        normalized = max(0.0, min(1.0, float(opacity)))
        changed = bool(
            large_view.set_raster_overlay_layer_opacity(layer_id, float(normalized))
        )
        if not changed:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is not None:
            target_record["opacity"] = float(normalized)
            self._set_raster_layer_records(records)
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def setRasterImageLayerTransform(
        self,
        layer_id: str,
        *,
        tx: float | None = None,
        ty: float | None = None,
        sx: float | None = None,
        sy: float | None = None,
        rotation_deg: float | None = None,
    ) -> bool:
        return _raster_layer_controller_for(self).set_transform(
            layer_id,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
        )

    def _rasterContentSize(self) -> tuple[float, float]:
        return _raster_layer_controller_for(self).content_size()

    def scaleRasterImageLayer(
        self,
        layer_id: str,
        *,
        factor: float,
        keep_center: bool = True,
    ) -> bool:
        return _raster_layer_controller_for(self).scale_layer(
            layer_id, factor=factor, keep_center=keep_center
        )

    def alignRasterImageLayer(
        self,
        layer_id: str,
        *,
        horizontal: str | None = None,
        vertical: str | None = None,
    ) -> bool:
        return _raster_layer_controller_for(self).align_layer(
            layer_id, horizontal=horizontal, vertical=vertical
        )

    def rotateRasterImageLayer(self, layer_id: str, *, delta_deg: float) -> bool:
        return _raster_layer_controller_for(self).rotate_layer(
            layer_id, delta_deg=delta_deg
        )

    def setRasterImageLayerPageIndex(self, layer_id: str, page_index: int) -> bool:
        return _raster_layer_controller_for(self).set_page_index(layer_id, page_index)

    def translateRasterImageLayer(
        self, layer_id: str, dx: float = 0.0, dy: float = 0.0
    ) -> bool:
        return _raster_layer_controller_for(self).translate_layer(
            layer_id, dx=dx, dy=dy
        )

    def moveRasterImageLayer(self, layer_id: str, direction: int) -> bool:
        return _raster_layer_controller_for(self).move_layer(layer_id, direction)

    def moveRasterImageLayerToEdge(self, layer_id: str, where: str) -> bool:
        return _raster_layer_controller_for(self).move_layer_to_edge(layer_id, where)

    def renameRasterImageLayer(self, layer_id: str, name: str) -> bool:
        return _raster_layer_controller_for(self).rename_layer(layer_id, name)

    def removeRasterImageLayer(self, layer_id: str) -> bool:
        return _raster_layer_controller_for(self).remove_layer(layer_id)

    def _restoreRasterImageLayersFromState(self) -> None:
        _raster_layer_controller_for(self).restore_from_state()

    def _syncRasterImageLayerPages(self) -> None:
        _raster_layer_controller_for(self).sync_pages()

    def _raster_layer_records(self) -> list[dict]:
        data = getattr(self, "otherData", None)
        if not isinstance(data, dict):
            return []
        raw = data.get("raster_image_layers")
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, dict)]

    def _set_raster_layer_records(self, records: list[dict]) -> None:
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["raster_image_layers"] = list(records or [])
