from __future__ import annotations

import logging
from pathlib import Path

from qtpy import QtCore
from qtpy import QtGui

from annolid.gui.widgets.layer_dock import ViewerLayerDockWidget
from annolid.gui.viewer_layers import (
    AnnotationLayer,
    LandmarkLayer,
    RasterImageLayer,
    RasterLabelLayer,
    VectorOverlayLayer,
)
from annolid.utils.coerce import safe_float, safe_int

logger = logging.getLogger(__name__)


class LayerDockMixin:
    def _currentLayerSettingsFilePath(self) -> str:
        candidates: list[str] = []
        label_file = getattr(self, "labelFile", None)
        for raw in (
            getattr(label_file, "filename", ""),
            getattr(self, "filename", ""),
        ):
            value = str(raw or "").strip()
            if value.lower().endswith(".json"):
                candidates.append(value)
        image_path = str(getattr(self, "imagePath", "") or "").strip()
        if image_path:
            try:
                candidates.append(
                    str(Path(image_path).expanduser().with_suffix(".json"))
                )
            except (ValueError, TypeError, OSError):
                logger.debug(
                    "Failed deriving default layer settings JSON path from %r",
                    image_path,
                    exc_info=True,
                )
        for candidate in candidates:
            path = Path(candidate).expanduser()
            if path.exists():
                return str(path)
        return str(candidates[0]) if candidates else ""

    def _rasterOverlaySettingsPath(self, record: dict | None) -> str:
        settings_path = str((record or {}).get("settings_path") or "").strip()
        if settings_path:
            return settings_path
        current_settings_path = self._currentLayerSettingsFilePath()
        if current_settings_path:
            return current_settings_path
        return str((record or {}).get("source_path") or "").strip()

    def _is_raster_overlay_layer_id(self, layer_id: str) -> bool:
        target = str(layer_id or "")
        if not target or target == "raster_image":
            return False
        for layer in list(getattr(self, "viewerLayerModels", lambda: [])() or []):
            if (
                isinstance(layer, RasterImageLayer)
                and str(getattr(layer, "id", "") or "") == target
                and target != "raster_image"
            ):
                return True
        return False

    def _ensureViewerLayerDock(self) -> ViewerLayerDockWidget:
        dock = getattr(self, "viewer_layer_dock", None)
        if isinstance(dock, ViewerLayerDockWidget):
            return dock
        dock = ViewerLayerDockWidget(self)
        dock.layerVisibilityChanged.connect(self._onViewerLayerVisibilityChanged)
        dock.layerOpacityChanged.connect(self._onViewerLayerOpacityChanged)
        dock.layerSelected.connect(self._onViewerLayerSelected)
        dock.layerTranslateRequested.connect(self._onViewerLayerTranslateRequested)
        dock.layerResetTransformRequested.connect(
            self._onViewerLayerResetTransformRequested
        )
        dock.layerMoveRequested.connect(self._onViewerLayerMoveRequested)
        dock.layerRenameRequested.connect(self._onViewerLayerRenameRequested)
        dock.layerRemoveRequested.connect(self._onViewerLayerRemoveRequested)
        dock.layerMoveToTopRequested.connect(self._onViewerLayerMoveToTopRequested)
        dock.layerMoveToBottomRequested.connect(
            self._onViewerLayerMoveToBottomRequested
        )
        dock.layerOpenSourceRequested.connect(self._onViewerLayerOpenSourceRequested)
        dock.layerOpenSourceFolderRequested.connect(
            self._onViewerLayerOpenSourceFolderRequested
        )
        dock.layerApplySettingsRequested.connect(
            self._onViewerLayerApplySettingsRequested
        )
        dock.layerSaveSettingsRequested.connect(
            self._onViewerLayerSaveSettingsRequested
        )
        dock.layerQuickTransformRequested.connect(
            self._onViewerLayerQuickTransformRequested
        )
        dock.layerInteractiveResizeToggled.connect(
            self._onViewerLayerInteractiveResizeToggled
        )
        self.viewer_layer_dock = dock
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
        vector_dock = getattr(self, "vector_overlay_dock", None)
        if vector_dock is not None:
            try:
                self.tabifyDockWidget(dock, vector_dock)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed tabifying viewer layer dock with vector overlay dock",
                    exc_info=True,
                )
        return dock

    def _viewerLayerEntries(self) -> list[dict]:
        entries = []
        for layer in list(getattr(self, "viewerLayerModels", lambda: [])() or []):
            details = []
            page_index = 0
            source_path = ""
            rotation_deg = 0.0
            is_base_raster = (
                isinstance(layer, RasterImageLayer) and str(layer.id) == "raster_image"
            )
            is_raster_overlay = (
                isinstance(layer, RasterImageLayer) and not is_base_raster
            )
            supports_opacity = (
                isinstance(layer, (RasterLabelLayer, VectorOverlayLayer))
                or is_raster_overlay
            )
            supports_translate = bool(is_raster_overlay)
            checkable = bool(
                is_base_raster
                or not isinstance(layer, RasterImageLayer)
                or is_raster_overlay
            )
            if isinstance(layer, RasterImageLayer):
                page_index = int(layer.backend_page_index)
                rotation_deg = float(
                    getattr(getattr(layer, "transform", None), "rotation_deg", 0.0)
                    or 0.0
                )
                for record in list(
                    getattr(self, "_raster_layer_records", lambda: [])() or []
                ):
                    if str((record or {}).get("id") or "") != str(layer.id):
                        continue
                    source_path = self._rasterOverlaySettingsPath(record)
                    raw_page = (record or {}).get("page_index")
                    if raw_page is not None:
                        page_index = int(raw_page)
                    raw_rot = (record or {}).get("rotation_deg")
                    if raw_rot is not None:
                        rotation_deg = float(raw_rot)
                    break
                if str(layer.id) == "raster_image":
                    details.append("Base raster image")
                else:
                    details.append("Raster overlay image")
                details.append(f"page {int(page_index) + 1}")
                transform = getattr(layer, "transform", None)
                if transform is not None:
                    try:
                        tx = float(getattr(transform, "tx", 0.0) or 0.0)
                        ty = float(getattr(transform, "ty", 0.0) or 0.0)
                        sx = float(getattr(transform, "sx", 1.0) or 1.0)
                        sy = float(getattr(transform, "sy", 1.0) or 1.0)
                        if (
                            abs(tx) > 1e-6
                            or abs(ty) > 1e-6
                            or abs(sx - 1.0) > 1e-6
                            or abs(sy - 1.0) > 1e-6
                        ):
                            details.append(
                                f"offset=({tx:.1f}, {ty:.1f}) scale=({sx:.3f}, {sy:.3f})"
                            )
                        if abs(float(rotation_deg)) > 1e-6:
                            details.append(f"rotation={float(rotation_deg):.2f} deg")
                    except (ValueError, TypeError, AttributeError):
                        logger.debug(
                            "Failed formatting raster layer transform details",
                            exc_info=True,
                        )
            elif isinstance(layer, RasterLabelLayer):
                details.append("Label overlay")
                details.append(f"page {int(layer.page_index) + 1}")
            elif isinstance(layer, VectorOverlayLayer):
                details.append(f"{int(layer.shape_count)} shapes")
                details.append(f"source: {str(layer.source_kind or 'svg')}")
            elif isinstance(layer, LandmarkLayer):
                details.append(f"{len(list(layer.pairs or []))} landmark pairs")
            elif isinstance(layer, AnnotationLayer):
                details.append(f"{len(list(layer.shapes or []))} annotations")
            entries.append(
                {
                    "id": str(layer.id),
                    "name": str(layer.name),
                    "visible": bool(getattr(layer, "visible", True)),
                    "opacity": float(getattr(layer, "opacity", 1.0)),
                    "supports_opacity": supports_opacity,
                    "supports_translate": supports_translate,
                    "supports_settings": is_raster_overlay,
                    "supports_reorder": is_raster_overlay,
                    "checkable": checkable,
                    "source_path": source_path if is_raster_overlay else "",
                    "page_index": int(page_index),
                    "tx": float(
                        getattr(getattr(layer, "transform", None), "tx", 0.0) or 0.0
                    ),
                    "ty": float(
                        getattr(getattr(layer, "transform", None), "ty", 0.0) or 0.0
                    ),
                    "sx": float(
                        getattr(getattr(layer, "transform", None), "sx", 1.0) or 1.0
                    ),
                    "sy": float(
                        getattr(getattr(layer, "transform", None), "sy", 1.0) or 1.0
                    ),
                    "rotation_deg": float(rotation_deg) if is_raster_overlay else 0.0,
                    "details": " | ".join(details),
                }
            )
        return entries

    def _rasterOverlayLayerRecord(self, layer_id: str) -> dict | None:
        target = str(layer_id or "")
        if not target or not hasattr(self, "_raster_layer_records"):
            return None
        for record in list(self._raster_layer_records() or []):
            if str((record or {}).get("id") or "") == target:
                return dict(record or {})
        return None

    def _refreshViewerLayerDock(self) -> None:
        dock = self._ensureViewerLayerDock()
        entries = self._viewerLayerEntries()
        dock.set_layers(entries, selected_layer_id=self.selectedViewerLayerId())
        dock.setVisible(bool(entries))

    def selectedViewerLayerId(self) -> str | None:
        layer_id = str(getattr(self, "_selected_viewer_layer_id", "") or "")
        return layer_id or None

    def selectedRasterOverlayLayerId(self) -> str | None:
        layer_id = self.selectedViewerLayerId()
        if not layer_id:
            return None
        if self._is_raster_overlay_layer_id(layer_id):
            return layer_id
        return None

    def _setAnnotationLayerVisible(self, visible: bool) -> bool:
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return False
        visible_flag = bool(visible)
        annotation_shapes = [
            shape
            for shape in list(getattr(canvas, "shapes", []) or [])
            if "overlay_id" not in dict(getattr(shape, "other_data", {}) or {})
        ]
        changed = False
        for shape in annotation_shapes:
            if bool(getattr(shape, "visible", True)) == visible_flag:
                continue
            if hasattr(canvas, "setShapeVisible"):
                canvas.setShapeVisible(shape, visible_flag)
            else:
                shape.visible = visible_flag
            changed = True
        label_list = getattr(self, "labelList", None)
        if label_list is not None:
            target_ids = {id(shape) for shape in annotation_shapes}
            target_state = QtCore.Qt.Checked if visible_flag else QtCore.Qt.Unchecked
            with QtCore.QSignalBlocker(label_list):
                if callable(getattr(label_list, "count", None)) and callable(
                    getattr(label_list, "item", None)
                ):
                    items = [
                        label_list.item(row) for row in range(int(label_list.count()))
                    ]
                else:
                    items = list(label_list)
                for item in items:
                    if item is None:
                        continue
                    shape_fn = getattr(item, "shape", None)
                    item_shape = shape_fn() if callable(shape_fn) else None
                    if item_shape is not None and id(item_shape) in target_ids:
                        item.setCheckState(target_state)
        if not visible_flag:
            hidden_ids = {id(shape) for shape in annotation_shapes}
            selected_shapes = list(getattr(canvas, "selectedShapes", []) or [])
            if any(id(shape) in hidden_ids for shape in selected_shapes):
                remaining = [
                    shape for shape in selected_shapes if id(shape) not in hidden_ids
                ]
                canvas.selectedShapes = remaining
                for shape in annotation_shapes:
                    shape.selected = False
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None:
            for shape in annotation_shapes:
                if hasattr(large_view, "setShapeVisible"):
                    try:
                        large_view.setShapeVisible(shape, visible_flag)
                    except (RuntimeError, TypeError, AttributeError):
                        logger.debug(
                            "Failed syncing annotation visibility on large image view",
                            exc_info=True,
                        )
        if not changed:
            return False
        try:
            canvas.update()
        except (RuntimeError, AttributeError):
            logger.debug(
                "Failed updating canvas after annotation layer visibility toggle",
                exc_info=True,
            )
        if hasattr(self, "setDirty"):
            self.setDirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def _onViewerLayerVisibilityChanged(self, layer_id: str, visible: bool) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if layer_id == "label_image_overlay" and hasattr(
            self, "setLabelImageOverlayVisible"
        ):
            changed = bool(self.setLabelImageOverlayVisible(bool(visible)))
        elif layer_id == "raster_image" and hasattr(self, "setBaseRasterImageVisible"):
            changed = bool(self.setBaseRasterImageVisible(bool(visible)))
        elif self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "setRasterImageLayerVisible"
        ):
            changed = bool(self.setRasterImageLayerVisible(layer_id, bool(visible)))
        elif layer_id == "annotations":
            changed = self._setAnnotationLayerVisible(bool(visible))
        elif layer_id.endswith("_landmarks") and hasattr(
            self, "setVectorOverlayLandmarkLayerVisible"
        ):
            overlay_id = layer_id[: -len("_landmarks")]
            changed = bool(
                self.setVectorOverlayLandmarkLayerVisible(overlay_id, bool(visible))
            )
        elif hasattr(self, "setVectorOverlayTransform"):
            changed = bool(
                self.setVectorOverlayTransform(str(layer_id), visible=bool(visible))
            )
        if changed:
            self._refreshViewerLayerDock()

    def _setLabelImageOverlayOpacity(self, opacity: float) -> bool:
        large_view = getattr(self, "large_image_view", None)
        if (
            large_view is None
            or getattr(large_view, "label_layer_backend", lambda: None)() is None
        ):
            return False
        large_view.set_label_layer_opacity(float(opacity))
        if hasattr(self, "_sync_label_overlay_other_data"):
            self._sync_label_overlay_other_data(large_view)
        else:
            if not isinstance(getattr(self, "otherData", None), dict):
                self.otherData = {}
            state = dict(large_view.label_overlay_state() or {})
            record = dict(self.otherData.get("label_image_overlay") or {})
            raw_opacity = state.get("opacity")
            record["opacity"] = (
                float(opacity) if raw_opacity is None else float(raw_opacity)
            )
            record["visible"] = bool(state.get("visible", True))
            record["selected_label"] = state.get("selected_label")
            record["mapping_path"] = str(state.get("mapping_path", "") or "")
            record["source_path"] = str(state.get("source_path", "") or "")
            raw_page = state.get("page_index")
            record["page_index"] = 0 if raw_page is None else int(raw_page)
            record["transform"] = dict(state.get("transform") or {})
            self.otherData["label_image_overlay"] = record
        if hasattr(self, "setDirty"):
            self.setDirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        return True

    def _onViewerLayerOpacityChanged(self, layer_id: str, opacity: float) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if layer_id == "label_image_overlay":
            changed = self._setLabelImageOverlayOpacity(float(opacity))
        elif self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "setRasterImageLayerOpacity"
        ):
            changed = bool(self.setRasterImageLayerOpacity(layer_id, float(opacity)))
        elif hasattr(self, "setVectorOverlayTransform"):
            changed = bool(
                self.setVectorOverlayTransform(str(layer_id), opacity=float(opacity))
            )
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerTranslateRequested(
        self, layer_id: str, dx: float, dy: float
    ) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "translateRasterImageLayer"
        ):
            changed = bool(
                self.translateRasterImageLayer(layer_id, float(dx), float(dy))
            )
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerResetTransformRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "setRasterImageLayerTransform"
        ):
            changed = bool(
                self.setRasterImageLayerTransform(
                    layer_id, tx=0.0, ty=0.0, sx=1.0, sy=1.0, rotation_deg=0.0
                )
            )
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerMoveRequested(self, layer_id: str, direction: int) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "moveRasterImageLayer"
        ):
            changed = bool(self.moveRasterImageLayer(layer_id, int(direction)))
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerRenameRequested(self, layer_id: str, new_name: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "renameRasterImageLayer"
        ):
            changed = bool(self.renameRasterImageLayer(layer_id, str(new_name or "")))
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerRemoveRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "removeRasterImageLayer"
        ):
            changed = bool(self.removeRasterImageLayer(layer_id))
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerMoveToTopRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "moveRasterImageLayerToEdge"
        ):
            changed = bool(self.moveRasterImageLayerToEdge(layer_id, "top"))
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerMoveToBottomRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            return
        changed = False
        if self._is_raster_overlay_layer_id(layer_id) and hasattr(
            self, "moveRasterImageLayerToEdge"
        ):
            changed = bool(self.moveRasterImageLayerToEdge(layer_id, "bottom"))
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerSelected(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not layer_id:
            self._selected_viewer_layer_id = None
            return
        self._selected_viewer_layer_id = layer_id
        vector_dock = getattr(self, "vector_overlay_dock", None)
        if layer_id.endswith("_landmarks"):
            overlay_id = layer_id[: -len("_landmarks")]
            if vector_dock is not None and hasattr(vector_dock, "set_current_overlay"):
                vector_dock.set_current_overlay(overlay_id)
            if hasattr(self, "_setSelectedVectorOverlayLandmarkPair"):
                self._setSelectedVectorOverlayLandmarkPair(None)
            return
        overlays = {
            str(layer.id)
            for layer in list(getattr(self, "vectorOverlayLayers", lambda: [])() or [])
        }
        if (
            layer_id in overlays
            and vector_dock is not None
            and hasattr(vector_dock, "set_current_overlay")
        ):
            vector_dock.set_current_overlay(layer_id)

    def _onViewerLayerOpenSourceRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not self._is_raster_overlay_layer_id(layer_id):
            return
        record = self._rasterOverlayLayerRecord(layer_id)
        source_path = Path(self._rasterOverlaySettingsPath(record)).expanduser()
        if not source_path.exists():
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(source_path)))

    def _onViewerLayerOpenSourceFolderRequested(self, layer_id: str) -> None:
        layer_id = str(layer_id or "")
        if not self._is_raster_overlay_layer_id(layer_id):
            return
        record = self._rasterOverlayLayerRecord(layer_id)
        source_path = Path(self._rasterOverlaySettingsPath(record)).expanduser()
        if not source_path.exists():
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(source_path.parent))
        )

    def _applyViewerLayerSettings(self, layer_id: str, settings: dict) -> bool:
        layer_id = str(layer_id or "")
        if not self._is_raster_overlay_layer_id(layer_id):
            return False
        payload = dict(settings or {})
        changed = False
        if hasattr(self, "renameRasterImageLayer"):
            changed = (
                bool(
                    self.renameRasterImageLayer(
                        layer_id, str(payload.get("name") or "")
                    )
                )
                or changed
            )
        if hasattr(self, "setRasterImageLayerPageIndex"):
            changed = (
                bool(
                    self.setRasterImageLayerPageIndex(
                        layer_id,
                        int(safe_int(payload.get("page_index"), default=0) or 0),
                    )
                )
                or changed
            )
        if hasattr(self, "setRasterImageLayerTransform"):
            tx = safe_float(payload.get("tx"), default=0.0)
            ty = safe_float(payload.get("ty"), default=0.0)
            sx = safe_float(payload.get("sx"), default=1.0)
            sy = safe_float(payload.get("sy"), default=1.0)
            rotation_deg = safe_float(payload.get("rotation_deg"), default=0.0)
            changed = (
                bool(
                    self.setRasterImageLayerTransform(
                        layer_id,
                        tx=0.0 if tx is None else float(tx),
                        ty=0.0 if ty is None else float(ty),
                        sx=1.0 if sx is None else float(sx),
                        sy=1.0 if sy is None else float(sy),
                        rotation_deg=(
                            0.0 if rotation_deg is None else float(rotation_deg)
                        ),
                    )
                )
                or changed
            )
        if changed:
            self._refreshViewerLayerDock()
        return changed

    def _onViewerLayerApplySettingsRequested(
        self, layer_id: str, settings: dict
    ) -> None:
        self._applyViewerLayerSettings(layer_id, settings)

    def _onViewerLayerSaveSettingsRequested(
        self, layer_id: str, settings: dict
    ) -> None:
        self._applyViewerLayerSettings(layer_id, settings)
        save_fn = getattr(self, "saveFile", None)
        has_target = bool(
            getattr(self, "filename", None) or getattr(self, "imagePath", None)
        )
        if callable(save_fn) and has_target:
            try:
                save_fn()
            except Exception as exc:
                logger.debug("Failed saving viewer layer settings to file: %s", exc)

    def _onViewerLayerQuickTransformRequested(
        self, layer_id: str, payload: dict
    ) -> None:
        layer_id = str(layer_id or "")
        if not self._is_raster_overlay_layer_id(layer_id):
            return
        data = dict(payload or {})
        action = str(data.get("action") or "").strip().lower()
        changed = False
        if action == "scale" and hasattr(self, "scaleRasterImageLayer"):
            factor = safe_float(data.get("factor"), default=1.0)
            changed = bool(
                self.scaleRasterImageLayer(
                    layer_id,
                    factor=1.0 if factor is None else float(factor),
                    keep_center=bool(data.get("keep_center", True)),
                )
            )
        elif action == "align" and hasattr(self, "alignRasterImageLayer"):
            changed = bool(
                self.alignRasterImageLayer(
                    layer_id,
                    horizontal=data.get("horizontal"),
                    vertical=data.get("vertical"),
                )
            )
        elif action == "rotate" and hasattr(self, "rotateRasterImageLayer"):
            delta_deg = safe_float(data.get("delta_deg"), default=0.0)
            changed = bool(
                self.rotateRasterImageLayer(
                    layer_id,
                    delta_deg=0.0 if delta_deg is None else float(delta_deg),
                )
            )
        if changed:
            self._refreshViewerLayerDock()

    def _onViewerLayerInteractiveResizeToggled(self, enabled: bool) -> None:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(
            large_view, "set_raster_overlay_arrow_mode"
        ):
            return
        try:
            large_view.set_raster_overlay_arrow_mode(bool(enabled))
        except Exception as exc:
            logger.debug("Failed toggling interactive raster overlay resize: %s", exc)
            return
