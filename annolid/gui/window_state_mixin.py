from __future__ import annotations

from pathlib import Path
from typing import Iterable

from annolid.gui.large_image import is_large_tiff_path as _default_is_large_tiff_path
from annolid.gui.large_image_document import (
    LargeImageDocument,
    LargeImageSelectionState,
    LargeImageViewport,
)
from annolid.gui.status import post_window_status
from annolid.gui.viewer_layers import (
    AffineTransform,
    RasterImageLayer,
    ViewerLayerModel,
)
from annolid.io.large_image.base import LargeImageBackendCapabilities
from annolid.utils.logger import logger


class WindowStateMixin:
    """Selection, undo/redo, action-state, settings/status, and layer/document state sync."""

    def _resolve_is_large_tiff_path(self):
        return _default_is_large_tiff_path

    def addRecentFile(self, filename: str) -> None:
        if not filename:
            return
        path = str(filename)
        recent = [p for p in self.recentFiles if p != path]
        recent.insert(0, path)
        self.recentFiles = recent[:20]
        settings = getattr(self, "settings", None)
        if settings is not None:
            try:
                settings.setValue("recentFiles", list(self.recentFiles))
            except Exception as exc:
                logger.debug("Failed persisting recentFiles setting: %s", exc)

    def noShapes(self) -> bool:
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return True
        return len(getattr(canvas, "shapes", []) or []) == 0

    def remLabels(self, shapes: Iterable) -> None:
        # Shapes are mutable and implement custom __eq__/__hash__ semantics, so
        # using them directly in sets/dicts is fragile (hash can change when
        # points move; __eq__ may consider near-overlapping polygons equal).
        # Use object identity instead.
        shape_ids = {id(s) for s in (shapes or [])}
        for row in reversed(range(self.labelList.count())):
            item = self.labelList.item(row)
            item_shape = item.shape() if hasattr(item, "shape") else None
            if item_shape is not None and id(item_shape) in shape_ids:
                self.labelList.takeItem(row)

    def deleteSelectedShapes(self, _value=False) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return
        active_editor = canvas
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            if tiled is not None:
                active_editor = tiled
                editor_selection = list(getattr(tiled, "selectedShapes", []) or [])
                if editor_selection:
                    try:
                        canvas.selectShapes(editor_selection)
                    except Exception as exc:
                        logger.debug(
                            "Failed syncing editor selection to canvas before delete: %s",
                            exc,
                        )

        deleted = canvas.deleteSelected() or []
        if deleted and active_editor is not canvas:
            try:
                if hasattr(active_editor, "set_selected_shapes"):
                    active_editor.set_selected_shapes([])
                elif hasattr(active_editor, "selectedShapes"):
                    active_editor.selectedShapes = []
            except Exception as exc:
                logger.debug(
                    "Failed clearing active editor selection after delete: %s", exc
                )
            try:
                if hasattr(active_editor, "set_shapes"):
                    active_editor.set_shapes(list(getattr(canvas, "shapes", []) or []))
            except Exception as exc:
                logger.debug(
                    "Failed refreshing active editor shapes after delete: %s", exc
                )
        if deleted and hasattr(self, "remLabels"):
            self.remLabels(deleted)
        if deleted:
            self._sync_undo_redo_actions()
            if active_editor is not canvas and hasattr(self, "_syncLargeImageDocument"):
                self._syncLargeImageDocument()
            if hasattr(self, "setDirty"):
                self.setDirty()

    def duplicateSelectedShapes(self, _value=False) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return
        active_editor = canvas
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            if tiled is not None:
                active_editor = tiled
                editor_selection = list(getattr(tiled, "selectedShapes", []) or [])
                if editor_selection and callable(getattr(canvas, "selectShapes", None)):
                    try:
                        canvas.selectShapes(editor_selection)
                    except Exception as exc:
                        logger.debug(
                            "Failed syncing editor selection to canvas before duplicate: %s",
                            exc,
                        )
        duplicated = canvas.duplicateSelectedShapes() or []
        if duplicated and active_editor is not canvas:
            try:
                if hasattr(active_editor, "set_shapes"):
                    active_editor.set_shapes(list(getattr(canvas, "shapes", []) or []))
                if hasattr(active_editor, "set_selected_shapes"):
                    active_editor.set_selected_shapes(list(duplicated))
            except Exception as exc:
                logger.debug("Failed refreshing tiled editor after duplicate: %s", exc)
        if duplicated:
            self._sync_undo_redo_actions()
            if active_editor is not canvas and hasattr(self, "_syncLargeImageDocument"):
                self._syncLargeImageDocument()
            if hasattr(self, "setDirty"):
                self.setDirty()

    def _sync_undo_redo_actions(self) -> None:
        canvas = getattr(self, "canvas", None)
        undo_act = getattr(self.actions, "undo", None)
        if undo_act is not None:
            undo_act.setEnabled(bool(getattr(canvas, "isShapeRestorable", False)))
        redo_act = getattr(self.actions, "redo", None)
        if redo_act is not None:
            redo_act.setEnabled(bool(getattr(canvas, "isShapeRedoable", False)))

    def _sync_negative_frame_after_history_restore(self) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is None or not hasattr(canvas, "isNegativeFrame"):
            return
        if not canvas.isNegativeFrame():
            return
        from annolid.utils.zone_shapes import is_zone_shape_payload

        has_non_zone = any(
            not is_zone_shape_payload(
                {
                    "label": getattr(s, "label", ""),
                    "flags": getattr(s, "flags", {}) or {},
                    "other_data": getattr(s, "other_data", {}) or {},
                    "description": getattr(s, "description", ""),
                }
            )
            for s in (getattr(canvas, "shapes", None) or ())
        )
        if has_non_zone:
            canvas.setNegativeFrame(False)

    def _sync_tiled_view_after_history_restore(self, canvas) -> None:
        if getattr(self, "_active_image_view", "canvas") != "tiled":
            return
        tiled = getattr(self, "large_image_view", None)
        if tiled is None:
            return
        try:
            if hasattr(tiled, "set_shapes"):
                tiled.set_shapes(list(getattr(canvas, "shapes", []) or []))
            if hasattr(tiled, "set_selected_shapes"):
                tiled.set_selected_shapes([])
        except Exception as exc:
            logger.debug(
                "Failed syncing tiled view after undo/redo history restore: %s", exc
            )
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()

    def undoShapeEdit(self, _value=False) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is None or not getattr(canvas, "isShapeRestorable", False):
            return
        canvas._restoring_history = True
        try:
            canvas.restoreShape()
            if hasattr(self, "loadShapes"):
                self.loadShapes(canvas.shapes, replace=True, preserve_caption=True)
            self._sync_negative_frame_after_history_restore()
            self._sync_tiled_view_after_history_restore(canvas)
        finally:
            canvas._restoring_history = False
        self._sync_undo_redo_actions()
        if hasattr(self, "setDirty"):
            self.setDirty()

    def redoShapeEdit(self, _value=False) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is None or not getattr(canvas, "isShapeRedoable", False):
            return
        canvas._restoring_history = True
        try:
            canvas.redoShape()
            if hasattr(self, "loadShapes"):
                self.loadShapes(canvas.shapes, replace=True, preserve_caption=True)
            self._sync_negative_frame_after_history_restore()
            self._sync_tiled_view_after_history_restore(canvas)
        finally:
            canvas._restoring_history = False
        self._sync_undo_redo_actions()
        if hasattr(self, "setDirty"):
            self.setDirty()

    def toggleKeepPrevMode(self, value=False):
        enabled = bool(value)
        self._config["keep_prev"] = enabled
        if getattr(self.actions, "keepPrevMode", None) is not None:
            self.actions.keepPrevMode.setChecked(enabled)

    def toggleDisplayZonesOnAllFrames(self, value=False):
        enabled = bool(value)
        self._display_zones_on_all_frames = enabled
        settings = getattr(self, "settings", None)
        if settings is not None and hasattr(settings, "setValue"):
            try:
                settings.setValue("zones/display_on_all_frames", enabled)
            except Exception as exc:
                logger.debug(
                    "Failed saving zones/display_on_all_frames setting: %s", exc
                )
        action = getattr(self.actions, "displayZonesAllFrames", None)
        if action is not None:
            action.blockSignals(True)
            try:
                action.setChecked(enabled)
            finally:
                action.blockSignals(False)
        frame_setter = getattr(self, "set_frame_number", None)
        if callable(frame_setter) and int(getattr(self, "num_frames", 0) or 0) > 0:
            frame_setter(int(getattr(self, "frame_number", 0) or 0))

    def toggleActions(self, value: bool) -> None:
        enabled = bool(value)
        image_actions = (
            "close",
            "openNextImg",
            "openPrevImg",
            "save",
            "saveAs",
            "deleteFile",
            "selectAllShapes",
            "showAllPolygons",
            "hideAllPolygons",
            "toggleAllPolygons",
            "createMode",
            "createRectangleMode",
            "createOrientedRectangleMode",
            "createCircleMode",
            "createCircle3PMode",
            "createLineMode",
            "createPointMode",
            "createLineStripMode",
            "createAiPolygonMode",
            "createAiMaskMode",
            "createGroundingSAMMode",
            "editMode",
            "fitWindow",
            "fitWidth",
            "zoomIn",
            "zoomOut",
            "zoomOrg",
            "brightnessContrast",
            "keepPrevMode",
        )
        for name in image_actions:
            action = getattr(self.actions, name, None)
            if action is not None:
                action.setEnabled(enabled)
        if enabled:
            canvas = getattr(self, "canvas", None)
            self._sync_undo_redo_actions()
            paste_act = getattr(self.actions, "pasteShapes", None)
            if paste_act is not None:
                paste_act.setEnabled(bool(getattr(self, "_copied_shapes", None)))
            if canvas is not None:
                self.shapeSelectionChanged(
                    list(getattr(canvas, "selectedShapes", None) or [])
                )
            else:
                self._update_adjoining_polygon_action_state()
                self._update_polygon_tool_action_state()
        else:
            contextual_actions = (
                "editLabel",
                "toggleLockShapes",
                "fitSelection",
                "copyShapes",
                "pasteShapes",
                "deleteShapes",
                "duplicateShapes",
                "mergeShapes",
                "startAdjoiningPolygon",
                "inferPagePolygons",
                "collapsePolygons",
                "restorePolygons",
                "addPointToEdge",
                "removePoint",
                "undo",
                "redo",
                "undoLastPoint",
            )
            for name in contextual_actions:
                action = getattr(self.actions, name, None)
                if action is not None:
                    action.setEnabled(False)

        # Some mode actions live outside `self.actions` (historical compatibility).
        try:
            act = getattr(self, "createPolygonSAMMode", None)
            if act is not None:
                act.setEnabled(enabled)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed toggling createPolygonSAMMode enabled state: %s", exc)

    def validateLabel(self, text: str) -> bool:
        text = str(text or "").strip()
        if not text:
            return False
        if self._config.get("validate_label") == "exact":
            labels = set(self._config.get("labels") or [])
            if labels and text not in labels:
                return False
        return True

    def currentItem(self):
        items = self.labelList.selectedItems()
        return items[0] if items else None

    def shapeSelectionChanged(self, selected_shapes) -> None:
        selected_list = list(selected_shapes or [])
        selected_ids = {id(s) for s in selected_list}
        has_selected = len(selected_ids) > 0
        has_unlocked = any(not s.is_locked() for s in selected_list)
        if getattr(self.actions, "deleteShapes", None) is not None:
            self.actions.deleteShapes.setEnabled(has_selected and has_unlocked)
        if getattr(self.actions, "duplicateShapes", None) is not None:
            self.actions.duplicateShapes.setEnabled(has_selected)
        if getattr(self.actions, "copyShapes", None) is not None:
            self.actions.copyShapes.setEnabled(has_selected)
        if getattr(self.actions, "pasteShapes", None) is not None:
            self.actions.pasteShapes.setEnabled(
                bool(getattr(self, "_copied_shapes", None))
            )
        if getattr(self.actions, "editLabel", None) is not None:
            self.actions.editLabel.setEnabled(len(selected_list) == 1 and has_unlocked)
        if getattr(self.actions, "toggleLockShapes", None) is not None:
            self.actions.toggleLockShapes.setEnabled(has_selected)
            if has_selected:
                all_locked = all(s.is_locked() for s in selected_list)
                self.actions.toggleLockShapes.setText(
                    self.tr("Unlock Shape") if all_locked else self.tr("Lock Shape")
                )
        if getattr(self.actions, "fitSelection", None) is not None:
            self.actions.fitSelection.setEnabled(has_selected)
        self._update_adjoining_polygon_action_state()
        self._update_polygon_tool_action_state()
        # Avoid feedback loops: selecting shapes on the canvas updates the list,
        # which would otherwise re-select shapes via list selection handlers.
        prev_no_slot = bool(getattr(self, "_noSelectionSlot", False))
        try:
            setattr(self, "_noSelectionSlot", True)
            self.labelList.blockSignals(True)
            for idx in range(self.labelList.count()):
                item = self.labelList.item(idx)
                item_shape = item.shape() if hasattr(item, "shape") else None
                item.setSelected(
                    item_shape is not None and id(item_shape) in selected_ids
                )
        finally:
            self.labelList.blockSignals(False)
            setattr(self, "_noSelectionSlot", prev_no_slot)
        sync_brain3d = getattr(self, "_syncBrain3DSelectionFromShapes", None)
        if callable(sync_brain3d):
            try:
                sync_brain3d(selected_list)
            except Exception as exc:
                logger.debug("Failed syncing selection with Brain3D dock: %s", exc)

    def toggleDrawingSensitive(self, drawing: bool) -> None:
        self.actions.editMode.setEnabled(not bool(drawing))
        self.actions.undoLastPoint.setEnabled(bool(drawing))
        self._update_adjoining_polygon_action_state()
        self._update_polygon_tool_action_state()

    def _update_adjoining_polygon_action_state(self) -> None:
        action = getattr(self.actions, "startAdjoiningPolygon", None)
        if action is None:
            return
        editor = None
        tiled_editor = getattr(self, "large_image_view", None)
        try:
            editor = self._active_shape_editor()
        except Exception:
            editor = None
        can_start = False
        if editor is not None:
            can_start = bool(
                getattr(editor, "canStartAdjoiningPolygon", lambda: False)()
            )
        if not can_start and tiled_editor is not None:
            can_start = bool(
                getattr(tiled_editor, "canStartAdjoiningPolygon", lambda: False)()
            )
        action.setEnabled(can_start)

    def _update_polygon_tool_action_state(self) -> None:
        merge_action = getattr(self.actions, "mergeShapes", None)
        if merge_action is not None:
            merge_action.setEnabled(
                bool(getattr(self, "canMergeSelectedShapes", lambda: False)())
            )
        collapse_action = getattr(self.actions, "collapsePolygons", None)
        restore_action = getattr(self.actions, "restorePolygons", None)
        infer_action = getattr(self.actions, "inferPagePolygons", None)
        try:
            can_collapse = bool(
                getattr(self, "canCollapseSelectedPolygons", lambda: False)()
            )
        except Exception:
            can_collapse = False
        try:
            can_restore = bool(
                getattr(self, "canRestoreSelectedPolygons", lambda: False)()
            )
        except Exception:
            can_restore = False
        try:
            can_infer = bool(
                getattr(self, "canInferCurrentLargeImagePagePolygons", lambda: False)()
            )
        except Exception:
            can_infer = False
        if collapse_action is not None:
            collapse_action.setEnabled(can_collapse)
        if restore_action is not None:
            restore_action.setEnabled(can_restore)
        if infer_action is not None:
            infer_action.setEnabled(can_infer)

    def _settings_value(self, key: str, default, value_type):
        settings = getattr(self, "settings", None)
        if settings is None:
            return default
        try:
            return settings.value(key, default, type=value_type)
        except Exception:
            return default

    def status(self, message: str, timeout: int = 4000) -> None:
        """Compat status updater for mixins expecting LabelMe-like status()."""
        try:
            bar = self.statusBar()
        except Exception:
            bar = None
        if bar is None:
            return
        try:
            bar.showMessage(str(message), int(timeout))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed showing statusBar message: %s", exc)

    def _post_window_status(self, message: str, timeout: int = 4000) -> None:
        image_path = str(getattr(self, "imagePath", "") or "")
        is_large_tiff_fn = self._resolve_is_large_tiff_path()
        if (
            (image_path and bool(is_large_tiff_fn(image_path)))
            or getattr(self, "large_image_backend", None) is not None
            or getattr(self, "_active_image_view", "canvas") == "tiled"
        ):
            return
        post_window_status(self, message, timeout)

    def _captureLargeImageViewport(self) -> LargeImageViewport:
        tiled = getattr(self, "large_image_view", None)
        zoom_widget = getattr(self, "zoomWidget", None)
        default_zoom = int(zoom_widget.value()) if zoom_widget is not None else 100
        if tiled is not None and hasattr(tiled, "viewport_state"):
            try:
                state = dict(tiled.viewport_state() or {})
                return LargeImageViewport(
                    zoom_percent=int(
                        state.get("zoom_percent", default_zoom) or default_zoom
                    ),
                    center_x=float(state.get("center_x", 0.0) or 0.0),
                    center_y=float(state.get("center_y", 0.0) or 0.0),
                    fit_mode=str(state.get("fit_mode", "fit_window") or "fit_window"),
                )
            except Exception as exc:
                logger.debug("Failed reading tiled viewport state: %s", exc)
        return LargeImageViewport(
            zoom_percent=default_zoom,
            center_x=0.0,
            center_y=0.0,
            fit_mode="fit_window",
        )

    def _captureLargeImageSelection(self) -> LargeImageSelectionState:
        canvas = getattr(self, "canvas", None)
        large_view = getattr(self, "large_image_view", None)
        selected_shapes = list(getattr(canvas, "selectedShapes", []) or [])
        selected_overlay_id = None
        for shape in selected_shapes:
            other = dict(getattr(shape, "other_data", {}) or {})
            overlay_id = str(other.get("overlay_id") or "")
            if overlay_id:
                selected_overlay_id = overlay_id
                break
        selected_label_value = None
        if large_view is not None and hasattr(large_view, "selected_label_value"):
            try:
                selected_label_value = large_view.selected_label_value()
            except Exception:
                selected_label_value = None
        return LargeImageSelectionState(
            selected_shape_count=len(selected_shapes),
            selected_shape_labels=[
                str(getattr(shape, "label", "") or "") for shape in selected_shapes
            ],
            selected_overlay_id=selected_overlay_id or None,
            selected_landmark_pair_id=(
                str(getattr(self, "_selected_overlay_landmark_pair_id", "") or "")
                or None
            ),
            selected_label_value=selected_label_value,
        )

    def _captureLargeImageCacheMetadata(self) -> dict:
        other_data = getattr(self, "otherData", None)
        if not isinstance(other_data, dict):
            return {}
        return dict(other_data.get("large_image") or {})

    def _captureLargeImageDrawMode(self) -> tuple[str, bool]:
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            if tiled is not None:
                try:
                    editing = bool(tiled.editing())
                except Exception:
                    editing = True
                return str(
                    getattr(tiled, "createMode", "polygon") or "polygon"
                ), editing
        canvas = getattr(self, "canvas", None)
        editing = True
        if canvas is not None and hasattr(canvas, "editing"):
            try:
                editing = bool(canvas.editing())
            except Exception:
                editing = True
        create_mode = (
            str(getattr(canvas, "createMode", "polygon") or "polygon")
            if canvas is not None
            else "polygon"
        )
        return create_mode, editing

    def _syncLargeImageDocument(self) -> LargeImageDocument | None:
        image_path = str(getattr(self, "imagePath", "") or "")
        backend = getattr(self, "large_image_backend", None)
        is_large_tiff_fn = self._resolve_is_large_tiff_path()
        if not image_path or not bool(is_large_tiff_fn(image_path)) or backend is None:
            self.large_image_document = None
            self._updateLargeImageModeWidgets()
            if getattr(self, "viewer_layer_dock", None) is not None:
                refresh_layer_dock = getattr(self, "_refreshViewerLayerDock", None)
                if callable(refresh_layer_dock):
                    try:
                        refresh_layer_dock()
                    except Exception as exc:
                        logger.debug(
                            "Failed clearing viewer layer dock without large image: %s",
                            exc,
                        )
            return None
        page_count = max(1, int(getattr(backend, "get_page_count", lambda: 1)() or 1))
        current_page = int(getattr(backend, "get_current_page", lambda: 0)() or 0)
        draw_mode, editing = self._captureLargeImageDrawMode()
        large_view = getattr(self, "large_image_view", None)
        active_label_layer_id = None
        if large_view is not None and hasattr(large_view, "label_layer_backend"):
            try:
                if large_view.label_layer_backend() is not None:
                    active_label_layer_id = "label_image_overlay"
            except Exception:
                active_label_layer_id = None
        label_overlay_state = {}
        if large_view is not None and hasattr(large_view, "label_overlay_state"):
            try:
                label_overlay_state = dict(large_view.label_overlay_state() or {})
            except Exception:
                label_overlay_state = {}
        capabilities = LargeImageBackendCapabilities()
        if hasattr(backend, "capabilities"):
            try:
                capabilities = backend.capabilities()
            except Exception:
                capabilities = LargeImageBackendCapabilities()
        self.large_image_document = LargeImageDocument(
            image_path=image_path,
            backend=backend,
            backend_name=str(getattr(backend, "name", "") or ""),
            backend_capabilities=capabilities,
            current_page=current_page,
            page_count=page_count,
            surface=str(getattr(self, "_active_image_view", "canvas") or "canvas"),
            draw_mode=draw_mode,
            editing=bool(editing),
            viewport=self._captureLargeImageViewport(),
            active_layers=self.viewerLayerModels(),
            active_label_layer_id=active_label_layer_id,
            label_overlay_state=label_overlay_state,
            cache_metadata=self._captureLargeImageCacheMetadata(),
            selection=self._captureLargeImageSelection(),
        )
        self._updateLargeImageModeWidgets()
        refresh_layer_dock = getattr(self, "_refreshViewerLayerDock", None)
        if callable(refresh_layer_dock):
            try:
                refresh_layer_dock()
            except Exception as exc:
                logger.debug("Failed refreshing large-image layer dock: %s", exc)
        return self.large_image_document

    def currentLargeImageDocument(self) -> LargeImageDocument | None:
        return self._syncLargeImageDocument()

    def currentLargeImageBackendCapabilities(self) -> LargeImageBackendCapabilities:
        return self._largeImageBackendCapabilities()

    def _largeImageBackendCapabilities(
        self, backend=None
    ) -> LargeImageBackendCapabilities:
        backend = (
            backend
            if backend is not None
            else getattr(self, "large_image_backend", None)
        )
        document = getattr(self, "large_image_document", None)
        if (
            document is not None
            and backend is not None
            and backend is getattr(document, "backend", None)
        ):
            return document.backend_capabilities
        if backend is None:
            document = self.currentLargeImageDocument()
            if document is not None:
                return document.backend_capabilities
        if backend is not None and hasattr(backend, "capabilities"):
            try:
                return backend.capabilities()
            except Exception as exc:
                logger.debug(
                    "Failed querying large-image backend capabilities: %s", exc
                )
        return LargeImageBackendCapabilities()

    def _largeImageSupportsPages(self, backend=None) -> bool:
        backend = (
            backend
            if backend is not None
            else getattr(self, "large_image_backend", None)
        )
        if backend is None:
            return False
        capabilities = self._largeImageBackendCapabilities(backend)
        if not bool(capabilities.supports_pages):
            return False
        if not hasattr(backend, "get_page_count"):
            return False
        try:
            return int(backend.get_page_count() or 1) > 1
        except Exception:
            return False

    def _largeImageCurrentPage(self) -> int:
        document = getattr(self, "large_image_document", None)
        if document is not None:
            return int(document.current_page or 0)
        return int(getattr(self, "frame_number", 0) or 0)

    def _largeImagePageCount(self) -> int:
        document = getattr(self, "large_image_document", None)
        if document is not None:
            return max(1, int(document.page_count or 1))
        backend = getattr(self, "large_image_backend", None)
        if backend is not None and hasattr(backend, "get_page_count"):
            try:
                return max(1, int(backend.get_page_count() or 1))
            except Exception as exc:
                logger.debug("Failed reading large-image page count: %s", exc)
        return max(1, int(getattr(self, "num_frames", 1) or 1))

    def currentRasterImageLayer(self) -> RasterImageLayer | None:
        image_path = str(getattr(self, "imagePath", "") or "")
        if not image_path:
            return None
        backend = getattr(self, "large_image_backend", None)
        page_index = 0
        if backend is not None and hasattr(backend, "get_current_page"):
            try:
                page_index = int(backend.get_current_page() or 0)
            except Exception:
                page_index = 0
        base_visible = bool(
            getattr(self, "_active_image_view", "canvas") in {"canvas", "tiled"}
        )
        large_view = getattr(self, "large_image_view", None)
        if (
            large_view is not None
            and getattr(self, "_active_image_view", "canvas") == "tiled"
            and hasattr(large_view, "base_raster_visible")
        ):
            try:
                base_visible = bool(large_view.base_raster_visible())
            except Exception as exc:
                logger.debug("Failed querying base raster visibility: %s", exc)
        return RasterImageLayer(
            id="raster_image",
            name=Path(image_path).name,
            visible=base_visible,
            opacity=1.0,
            locked=True,
            z_index=-100,
            transform=AffineTransform(),
            backend_page_index=page_index,
            channel=None,
        )

    def viewerLayerModels(self) -> list[ViewerLayerModel]:
        layers: list[ViewerLayerModel] = []
        raster_layer = self.currentRasterImageLayer()
        if raster_layer is not None:
            layers.append(raster_layer)
        if hasattr(self, "currentLabelImageLayer"):
            try:
                label_layer = self.currentLabelImageLayer()
            except Exception:
                label_layer = None
            if label_layer is not None:
                layers.append(label_layer)
        if hasattr(self, "rasterOverlayLayers"):
            try:
                layers.extend(list(self.rasterOverlayLayers() or []))
            except Exception as exc:
                logger.debug("Failed collecting raster overlay layer models: %s", exc)
        if hasattr(self, "vectorOverlayLayers"):
            try:
                layers.extend(list(self.vectorOverlayLayers() or []))
            except Exception as exc:
                logger.debug("Failed collecting vector overlay layer models: %s", exc)
        if hasattr(self, "vectorOverlayLandmarkLayers"):
            try:
                layers.extend(list(self.vectorOverlayLandmarkLayers() or []))
            except Exception as exc:
                logger.debug(
                    "Failed collecting vector overlay landmark layer models: %s", exc
                )
        if hasattr(self, "currentAnnotationLayer"):
            try:
                annotation_layer = self.currentAnnotationLayer()
            except Exception:
                annotation_layer = None
            if annotation_layer is not None:
                layers.append(annotation_layer)
        return sorted(layers, key=lambda layer: float(getattr(layer, "z_index", 0.0)))


__all__ = [
    "WindowStateMixin",
]
