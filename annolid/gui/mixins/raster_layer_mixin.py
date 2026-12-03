from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from qtpy import QtWidgets

from annolid.gui.large_image import open_large_image
from annolid.gui.status import post_window_status
from annolid.gui.viewer_layers import AffineTransform, RasterImageLayer
from annolid.utils.logger import logger


def _opt_float(mapping: dict | None, key: str, default: float) -> float:
    raw = (mapping or {}).get(key)
    return float(default) if raw is None else float(raw)


def _opt_int(mapping: dict | None, key: str, default: int) -> int:
    raw = (mapping or {}).get(key)
    return int(default) if raw is None else int(raw)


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
            path = Path(str(raw or "").strip()).expanduser()
            if not path:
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
        added = 0
        for source_path in normalized_paths:
            if source_path in existing_sources:
                continue
            existing_sources.add(source_path)
            layer_name = Path(source_path).name
            records.append(
                {
                    "id": f"raster_overlay_{uuid4().hex[:10]}",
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
            added += 1
        if added <= 0:
            return 0
        self._set_raster_layer_records(records)
        self._restoreRasterImageLayersFromState()
        self._mark_raster_layers_dirty()
        return int(added)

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
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        self._ensure_raster_alignment_context(layer_id)
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False

        cur_tx = _opt_float(target_record, "tx", 0.0)
        cur_ty = _opt_float(target_record, "ty", 0.0)
        cur_sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        cur_sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        cur_rotation = _opt_float(target_record, "rotation_deg", 0.0)

        next_tx = cur_tx if tx is None else float(tx)
        next_ty = cur_ty if ty is None else float(ty)
        next_sx = max(1e-6, cur_sx if sx is None else float(sx))
        next_sy = max(1e-6, cur_sy if sy is None else float(sy))
        next_rotation = cur_rotation if rotation_deg is None else float(rotation_deg)
        if (
            abs(cur_tx - next_tx) < 1e-9
            and abs(cur_ty - next_ty) < 1e-9
            and abs(cur_sx - next_sx) < 1e-9
            and abs(cur_sy - next_sy) < 1e-9
            and abs(cur_rotation - next_rotation) < 1e-9
        ):
            return False

        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_transform"
        ):
            changed = bool(
                large_view.set_raster_overlay_layer_transform(
                    layer_id,
                    tx=float(next_tx),
                    ty=float(next_ty),
                    sx=float(next_sx),
                    sy=float(next_sy),
                    rotation_deg=float(next_rotation),
                )
            )
            if not changed:
                return False

        target_record["tx"] = float(next_tx)
        target_record["ty"] = float(next_ty)
        target_record["sx"] = float(next_sx)
        target_record["sy"] = float(next_sy)
        target_record["rotation_deg"] = float(next_rotation)
        self._set_raster_layer_records(records)
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def _rasterContentSize(self) -> tuple[float, float]:
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "content_size"):
            try:
                width, height = large_view.content_size()
                if float(width) > 0.0 and float(height) > 0.0:
                    return float(width), float(height)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed reading large_image_view content_size: %s", exc)
        backend = getattr(self, "large_image_backend", None)
        if backend is not None and hasattr(backend, "get_level_shape"):
            try:
                width, height = backend.get_level_shape(0)
                if float(width) > 0.0 and float(height) > 0.0:
                    return float(width), float(height)
            except Exception as exc:
                logger.debug(
                    "Failed reading large_image_backend level 0 shape: %s", exc
                )
        return (0.0, 0.0)

    def scaleRasterImageLayer(
        self,
        layer_id: str,
        *,
        factor: float,
        keep_center: bool = True,
    ) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        scale_factor = max(1e-6, float(factor))
        if abs(scale_factor - 1.0) < 1e-9:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        tx = _opt_float(target_record, "tx", 0.0)
        ty = _opt_float(target_record, "ty", 0.0)
        sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        next_sx = max(1e-6, sx * scale_factor)
        next_sy = max(1e-6, sy * scale_factor)
        next_tx = tx
        next_ty = ty
        if bool(keep_center):
            full_w, full_h = self._rasterContentSize()
            if full_w > 0.0 and full_h > 0.0:
                next_tx = tx + (full_w * (sx - next_sx) * 0.5)
                next_ty = ty + (full_h * (sy - next_sy) * 0.5)
        return bool(
            self.setRasterImageLayerTransform(
                layer_id,
                tx=float(next_tx),
                ty=float(next_ty),
                sx=float(next_sx),
                sy=float(next_sy),
                rotation_deg=_opt_float(target_record, "rotation_deg", 0.0),
            )
        )

    def alignRasterImageLayer(
        self,
        layer_id: str,
        *,
        horizontal: str | None = None,
        vertical: str | None = None,
    ) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        full_w, full_h = self._rasterContentSize()
        if full_w <= 0.0 or full_h <= 0.0:
            return False
        sx = max(1e-6, _opt_float(target_record, "sx", 1.0))
        sy = max(1e-6, _opt_float(target_record, "sy", 1.0))
        next_tx = _opt_float(target_record, "tx", 0.0)
        next_ty = _opt_float(target_record, "ty", 0.0)
        horizontal_mode = str(horizontal or "").strip().lower()
        vertical_mode = str(vertical or "").strip().lower()
        if horizontal_mode == "left":
            next_tx = 0.0
        elif horizontal_mode == "center":
            next_tx = (full_w * (1.0 - sx)) * 0.5
        elif horizontal_mode == "right":
            next_tx = full_w * (1.0 - sx)
        if vertical_mode == "top":
            next_ty = 0.0
        elif vertical_mode == "center":
            next_ty = (full_h * (1.0 - sy)) * 0.5
        elif vertical_mode == "bottom":
            next_ty = full_h * (1.0 - sy)
        return bool(
            self.setRasterImageLayerTransform(
                layer_id,
                tx=float(next_tx),
                ty=float(next_ty),
                sx=float(sx),
                sy=float(sy),
                rotation_deg=_opt_float(target_record, "rotation_deg", 0.0),
            )
        )

    def rotateRasterImageLayer(self, layer_id: str, *, delta_deg: float) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        current_rotation = _opt_float(target_record, "rotation_deg", 0.0)
        next_rotation = current_rotation + float(delta_deg)
        while next_rotation > 180.0:
            next_rotation -= 360.0
        while next_rotation <= -180.0:
            next_rotation += 360.0
        return bool(
            self.setRasterImageLayerTransform(
                layer_id,
                tx=_opt_float(target_record, "tx", 0.0),
                ty=_opt_float(target_record, "ty", 0.0),
                sx=_opt_float(target_record, "sx", 1.0),
                sy=_opt_float(target_record, "sy", 1.0),
                rotation_deg=float(next_rotation),
            )
        )

    def setRasterImageLayerPageIndex(self, layer_id: str, page_index: int) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        source_path = Path(str(target_record.get("source_path") or "")).expanduser()
        if not source_path.exists():
            return False
        large_view = getattr(self, "large_image_view", None)
        runtime = (
            large_view._raster_overlay_runtime(layer_id)
            if large_view is not None and hasattr(large_view, "_raster_overlay_runtime")
            else None
        )
        normalized_page = max(0, int(page_index))
        if runtime is not None and getattr(runtime, "backend", None) is not None:
            try:
                page_count = int(
                    getattr(runtime.backend, "get_page_count", lambda: 1)() or 1
                )
                normalized_page = max(0, min(normalized_page, max(0, page_count - 1)))
            except Exception as exc:
                logger.debug("Failed querying active raster layer page count: %s", exc)
        else:
            temp_backend = None
            try:
                temp_backend = open_large_image(source_path)
                page_count = int(
                    getattr(temp_backend, "get_page_count", lambda: 1)() or 1
                )
                normalized_page = max(0, min(normalized_page, max(0, page_count - 1)))
            except Exception as exc:
                logger.debug(
                    "Failed querying raster layer page count from %s: %s",
                    source_path,
                    exc,
                )
            finally:
                if temp_backend is not None and hasattr(temp_backend, "close"):
                    try:
                        temp_backend.close()
                    except Exception as exc:
                        logger.debug(
                            "Failed closing temporary raster backend for %s: %s",
                            source_path,
                            exc,
                        )
        current_page = _opt_int(target_record, "page_index", 0)
        if current_page == normalized_page:
            return False
        target_record["page_index"] = int(normalized_page)
        target_record["page_locked"] = True
        self._set_raster_layer_records(records)
        if (
            runtime is not None
            and large_view is not None
            and hasattr(large_view, "set_raster_overlay_layer_page")
        ):
            large_view.set_raster_overlay_layer_page(layer_id, int(normalized_page))
        else:
            self._restoreRasterImageLayersFromState()
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def translateRasterImageLayer(
        self, layer_id: str, dx: float = 0.0, dy: float = 0.0
    ) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        next_tx = _opt_float(target_record, "tx", 0.0) + float(dx)
        next_ty = _opt_float(target_record, "ty", 0.0) + float(dy)
        return bool(
            self.setRasterImageLayerTransform(
                layer_id,
                tx=next_tx,
                ty=next_ty,
                sx=_opt_float(target_record, "sx", 1.0),
                sy=_opt_float(target_record, "sy", 1.0),
            )
        )

    def moveRasterImageLayer(self, layer_id: str, direction: int) -> bool:
        layer_id = str(layer_id or "").strip()
        step = int(direction)
        if not layer_id or step not in {-1, 1}:
            return False
        all_layers = list(getattr(self, "viewerLayerModels", lambda: [])() or [])
        if not all_layers:
            return False
        ordered = sorted(
            all_layers,
            key=lambda layer: float(getattr(layer, "z_index", 0.0) or 0.0),
        )
        current_index = next(
            (idx for idx, layer in enumerate(ordered) if str(layer.id) == layer_id),
            -1,
        )
        if current_index < 0:
            return False
        target_index = current_index + (1 if step < 0 else -1)
        if target_index < 0 or target_index >= len(ordered):
            return False
        target_layer = ordered[target_index]
        target_z = float(getattr(target_layer, "z_index", 0.0) or 0.0)
        base_z = self._base_raster_layer_z_index()
        if step < 0:
            # Move "up" toward the front of the stack: place directly above target_layer.
            next_index = min(len(ordered) - 1, target_index + 1)
            if next_index == target_index:
                new_z = target_z + 1.0
            else:
                next_z = float(getattr(ordered[next_index], "z_index", 0.0) or 0.0)
                if next_z > target_z:
                    new_z = (target_z + next_z) * 0.5
                else:
                    new_z = target_z + 0.5
        else:
            # Move "down" toward the back of the stack: place directly below target_layer
            # while staying above the base raster image.
            prev_index = max(0, target_index - 1)
            if prev_index == target_index:
                new_z = target_z - 1.0
            else:
                prev_z = float(getattr(ordered[prev_index], "z_index", 0.0) or 0.0)
                if prev_z < target_z:
                    new_z = (target_z + prev_z) * 0.5
                else:
                    new_z = target_z - 0.5
            new_z = max(base_z + 0.1, new_z)
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_z_index"
        ):
            changed = bool(large_view.set_raster_overlay_layer_z_index(layer_id, new_z))
            if not changed:
                return False
            target_record["z_index"] = float(new_z)
            self._set_raster_layer_records(records)
        else:
            target_record["z_index"] = float(new_z)
            self._set_raster_layer_records(records)
            self._restoreRasterImageLayersFromState()
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def moveRasterImageLayerToEdge(self, layer_id: str, where: str) -> bool:
        layer_id = str(layer_id or "").strip()
        edge = str(where or "").strip().lower()
        if not layer_id or edge not in {"top", "bottom"}:
            return False
        all_layers = list(getattr(self, "viewerLayerModels", lambda: [])() or [])
        if not all_layers:
            return False
        ordered = sorted(
            all_layers,
            key=lambda layer: float(getattr(layer, "z_index", 0.0) or 0.0),
        )
        current_index = next(
            (idx for idx, layer in enumerate(ordered) if str(layer.id) == layer_id),
            -1,
        )
        if current_index < 0:
            return False
        if edge == "top":
            target_z = float(getattr(ordered[-1], "z_index", 0.0) or 0.0) + 1.0
        else:
            target_z = max(
                self._base_raster_layer_z_index() + 0.1,
                float(getattr(ordered[0], "z_index", 0.0) or 0.0) - 1.0,
            )
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None:
            return False
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_z_index"
        ):
            changed = bool(
                large_view.set_raster_overlay_layer_z_index(layer_id, target_z)
            )
            if not changed:
                return False
            target_record["z_index"] = float(target_z)
            self._set_raster_layer_records(records)
        else:
            target_record["z_index"] = float(target_z)
            self._set_raster_layer_records(records)
            self._restoreRasterImageLayersFromState()
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def renameRasterImageLayer(self, layer_id: str, name: str) -> bool:
        layer_id = str(layer_id or "").strip()
        normalized = str(name or "").strip()
        if not layer_id or not normalized:
            return False
        records = list(self._raster_layer_records())
        target_record = _find_raster_layer_record(records, layer_id)
        if target_record is None or str(target_record.get("name") or "") == normalized:
            return False
        target_record["name"] = normalized
        self._set_raster_layer_records(records)
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "set_raster_overlay_layer_name"
        ):
            large_view.set_raster_overlay_layer_name(layer_id, normalized)
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def removeRasterImageLayer(self, layer_id: str) -> bool:
        layer_id = str(layer_id or "").strip()
        if not layer_id:
            return False
        records = list(self._raster_layer_records())
        kept = [
            record
            for record in records
            if str((record or {}).get("id") or "") != layer_id
        ]
        if len(kept) == len(records):
            return False
        self._set_raster_layer_records(kept)
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(
            large_view, "remove_raster_overlay_layer"
        ):
            large_view.remove_raster_overlay_layer(layer_id)
        else:
            self._restoreRasterImageLayersFromState()
        self._mark_raster_layers_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def _restoreRasterImageLayersFromState(self) -> None:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None:
            return
        if getattr(self, "_active_image_view", "") != "tiled":
            if hasattr(large_view, "clear_raster_overlay_layers"):
                large_view.clear_raster_overlay_layers()
            return
        records = list(self._raster_layer_records())
        if not records:
            if hasattr(large_view, "clear_raster_overlay_layers"):
                large_view.clear_raster_overlay_layers()
            return
        existing_runtimes = dict(
            getattr(large_view, "_raster_overlay_layers", {}) or {}
        )
        layer_payloads: list[dict] = []
        base_backend = getattr(self, "large_image_backend", None)
        base_page = int(getattr(base_backend, "get_current_page", lambda: 0)() or 0)
        base_page_count = int(getattr(base_backend, "get_page_count", lambda: 1)() or 1)
        valid_records: list[dict] = []
        ordered_records = sorted(
            records,
            key=lambda item: _opt_float(item, "z_index", 0.0),
        )
        for index, record in enumerate(ordered_records):
            source_path = str((record or {}).get("source_path") or "").strip()
            if not source_path:
                continue
            path = Path(source_path).expanduser()
            if not path.exists():
                continue
            layer_id = str(record.get("id") or "")
            if not layer_id:
                layer_id = f"raster_overlay_{uuid4().hex[:10]}"
            path_key = _normalized_path_key(path)
            existing_runtime = existing_runtimes.get(layer_id)
            if (
                existing_runtime is not None
                and getattr(existing_runtime, "backend", None) is not None
                and _normalized_path_key(getattr(existing_runtime, "source_path", ""))
                == path_key
            ):
                backend = existing_runtime.backend
            else:
                try:
                    backend = open_large_image(path)
                except Exception:
                    continue
            target_page = _opt_int(record, "page_index", 0)
            try:
                overlay_page_count = int(
                    getattr(backend, "get_page_count", lambda: 1)() or 1
                )
            except Exception:
                overlay_page_count = 1
            if (
                overlay_page_count == base_page_count
                and overlay_page_count > 1
                and not bool(record.get("page_locked", False))
            ):
                target_page = base_page
            target_page = max(0, min(target_page, max(0, overlay_page_count - 1)))
            try:
                backend.set_page(target_page)
            except Exception:
                target_page = int(
                    getattr(backend, "get_current_page", lambda: 0)() or 0
                )
            layer_name = str(record.get("name") or path.name or layer_id)
            opacity = max(0.0, min(1.0, _opt_float(record, "opacity", 1.0)))
            visible = bool(record.get("visible", True))
            z_index = _opt_float(record, "z_index", float(10 + index))
            tx = _opt_float(record, "tx", 0.0)
            ty = _opt_float(record, "ty", 0.0)
            sx = max(1e-6, _opt_float(record, "sx", 1.0))
            sy = max(1e-6, _opt_float(record, "sy", 1.0))
            rotation_deg = _opt_float(record, "rotation_deg", 0.0)
            layer_payloads.append(
                {
                    "id": layer_id,
                    "name": layer_name,
                    "source_path": str(path),
                    "backend": backend,
                    "visible": visible,
                    "opacity": opacity,
                    "z_index": z_index,
                    "page_index": int(target_page),
                    "tx": tx,
                    "ty": ty,
                    "sx": sx,
                    "sy": sy,
                    "rotation_deg": rotation_deg,
                }
            )
            valid_record = {
                "id": layer_id,
                "name": layer_name,
                "source_path": str(path),
                "visible": visible,
                "opacity": opacity,
                "z_index": z_index,
                "page_index": int(target_page),
                "tx": tx,
                "ty": ty,
                "sx": sx,
                "sy": sy,
                "rotation_deg": rotation_deg,
            }
            if bool(record.get("page_locked", False)):
                valid_record["page_locked"] = True
            valid_records.append(valid_record)
        if hasattr(large_view, "set_raster_overlay_layers"):
            large_view.set_raster_overlay_layers(layer_payloads)
        self._set_raster_layer_records(valid_records)
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()

    def _syncRasterImageLayerPages(self) -> None:
        large_view = getattr(self, "large_image_view", None)
        base_backend = getattr(self, "large_image_backend", None)
        if (
            large_view is None
            or base_backend is None
            or not hasattr(large_view, "sync_raster_overlay_pages")
        ):
            return
        base_page = int(getattr(base_backend, "get_current_page", lambda: 0)() or 0)
        base_page_count = int(getattr(base_backend, "get_page_count", lambda: 1)() or 1)
        large_view.sync_raster_overlay_pages(
            base_page=int(base_page),
            base_page_count=int(base_page_count),
        )
        state = (
            list(large_view.raster_overlay_layers_state() or [])
            if hasattr(large_view, "raster_overlay_layers_state")
            else []
        )
        if state:
            self._set_raster_layer_records(state)

    def _raster_layer_records(self) -> list[dict]:
        data = getattr(self, "otherData", None)
        if not isinstance(data, dict):
            return []
        return list(data.get("raster_image_layers") or [])

    def _set_raster_layer_records(self, records: list[dict]) -> None:
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["raster_image_layers"] = list(records or [])
