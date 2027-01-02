"""Controller for vector overlay dock, landmark pairing/alignment, visibility, and export."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
from qtpy import QtCore, QtWidgets

from annolid.gui.affine import (
    apply_affine_to_shape_points,
    solve_affine_from_landmarks,
)
from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.overlay import (
    OverlayTransform,
    overlay_delta_matrix,
    overlay_transform_from_dict,
    overlay_transform_to_dict,
    points_bounds_center,
)
from annolid.gui.status import post_window_status
from annolid.gui.widgets.vector_overlay_dock import VectorOverlayDockWidget
from annolid.io.vector import (
    export_overlay_document_json,
    export_overlay_document_labelme,
    export_overlay_document_svg,
)

logger = logging.getLogger(__name__)

__all__ = ["VectorOverlayDockController"]


class VectorOverlayDockController(WindowControllerBase):
    """Coordinate vector overlay dock UI, refit, landmark alignment, visibility, and export."""

    _OVERLAY_AUTO_REFIT_KEY = "auto_refit_on_fit_window"

    def _list_overlays(self) -> list[dict]:
        list_overlays = getattr(self._window, "listVectorOverlays", None)
        return list(list_overlays() or []) if callable(list_overlays) else []

    def _post_status(self, message: str, timeout: int = 4000) -> None:
        post_fn = getattr(self._window, "_postVectorOverlayStatus", None)
        if callable(post_fn):
            post_fn(message, timeout)
            return
        post_window_status(self._window, message, timeout)

    def _queue_large_image_refresh(self, *, sync_document: bool = False) -> None:
        refresh_fn = getattr(self._window, "_queueVectorOverlayLargeImageRefresh", None)
        if callable(refresh_fn):
            refresh_fn(sync_document=sync_document)

    def setup_dock(self) -> None:
        win = self._window
        if not hasattr(win, "_selected_overlay_landmark_pair_id"):
            win._selected_overlay_landmark_pair_id = None
        if not hasattr(win, "_selected_overlay_landmark_overlay_id"):
            win._selected_overlay_landmark_overlay_id = None
        if not hasattr(win, "_vector_overlay_pair_sync_in_progress"):
            win._vector_overlay_pair_sync_in_progress = False
        dock = getattr(win, "vector_overlay_dock", None)
        if isinstance(dock, VectorOverlayDockWidget):
            self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
            return
        dock = VectorOverlayDockWidget(self._parent_widget())
        dock.overlayApplyRequested.connect(
            self._win_method("_applyVectorOverlayFromDock", self.apply_from_dock)
        )
        dock.overlayResetRequested.connect(
            self._win_method("_resetVectorOverlayFromDock", self.reset_from_dock)
        )
        dock.overlayPairSelectedRequested.connect(
            self._win_method("_pairVectorOverlayFromDock", self.pair_from_dock)
        )
        dock.overlayPairSelectionChanged.connect(
            self._win_method(
                "_selectVectorOverlayPairFromDock", self.select_pair_from_dock
            )
        )
        dock.overlayRemovePairRequested.connect(
            self._win_method(
                "_removeVectorOverlayPairFromDock", self.remove_pair_from_dock
            )
        )
        dock.overlayClearPairsRequested.connect(
            self._win_method(
                "_clearVectorOverlayPairsFromDock", self.clear_pairs_from_dock
            )
        )
        dock.overlayLandmarkAlignRequested.connect(
            self._win_method("_alignVectorOverlayFromDock", self.align_from_dock)
        )
        dock.overlayImportFitModeChanged.connect(win._setVectorOverlayImportFitMode)
        dock.overlayImportFitMarginChanged.connect(win._setVectorOverlayImportFitMargin)
        dock.overlayRefitRequested.connect(
            self._win_method("_refitVectorOverlayFromDock", self.refit_from_dock)
        )
        dock.set_import_fit_mode(win._vectorOverlayImportFitMode())
        dock.set_import_fit_margin(win._vectorOverlayImportFitMargin())
        win.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
        win.vector_overlay_dock = dock
        dock.hide()
        if hasattr(win, "shape_dock"):
            try:
                win.tabifyDockWidget(win.shape_dock, dock)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed tabifying vector overlay dock with shape dock",
                    exc_info=True,
                )
        canvas = getattr(win, "canvas", None)
        if canvas is not None and hasattr(canvas, "selectionChanged"):
            try:
                canvas.selectionChanged.connect(
                    self._win_method(
                        "_onVectorOverlayCanvasSelectionChanged",
                        self.on_canvas_selection_changed,
                    )
                )
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed connecting canvas selectionChanged to vector overlay dock",
                    exc_info=True,
                )
        if canvas is not None and hasattr(canvas, "overlayLandmarkPairSelected"):
            try:
                canvas.overlayLandmarkPairSelected.connect(
                    lambda pair_id: self._win_method(
                        "_selectCurrentVectorOverlayPair", self.select_current_pair
                    )(str(pair_id))
                )
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed connecting canvas overlayLandmarkPairSelected signal",
                    exc_info=True,
                )
        large_image_view = getattr(win, "large_image_view", None)
        if large_image_view is not None and hasattr(
            large_image_view, "overlayLandmarkPairSelected"
        ):
            try:
                large_image_view.overlayLandmarkPairSelected.connect(
                    lambda pair_id: self._win_method(
                        "_selectCurrentVectorOverlayPair", self.select_current_pair
                    )(str(pair_id))
                )
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed connecting large image view overlayLandmarkPairSelected signal",
                    exc_info=True,
                )
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()

    def on_canvas_selection_changed(self, shapes: Any) -> None:
        win = self._window
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        if getattr(win, "_vector_overlay_pair_sync_in_progress", False):
            if hasattr(win, "_syncLargeImageDocument"):
                win._syncLargeImageDocument()
            return
        self._win_method(
            "_syncSelectedVectorOverlayPairFromShapes",
            self.sync_selected_pair_from_shapes,
        )(shapes)
        if hasattr(win, "_syncLargeImageDocument"):
            win._syncLargeImageDocument()

    def refresh_dock(self) -> None:
        win = self._window
        dock = getattr(win, "vector_overlay_dock", None)
        self._win_method("_syncVectorOverlayActionState", self.sync_action_state)()
        if isinstance(dock, VectorOverlayDockWidget):
            overlays = self._list_overlays()
            dock.set_overlays(overlays)
            dock.set_import_fit_mode(win._vectorOverlayImportFitMode())
            dock.set_import_fit_margin(win._vectorOverlayImportFitMargin())
            overlay_id = dock._selected_overlay_id()
            self._win_method(
                "_applySelectedVectorOverlayPairHighlight",
                self.apply_selected_pair_highlight,
            )(overlay_id, getattr(win, "_selected_overlay_landmark_pair_id", None))

    def apply_from_dock(self, overlay_id: str, payload: dict) -> None:
        self._win_method("setVectorOverlayTransform", self.set_overlay_transform)(
            overlay_id,
            refresh_dock=False,
            **dict(payload or {}),
        )

    def reset_from_dock(self, overlay_id: str) -> None:
        win = self._window
        _idx, record = win._overlay_record_model(overlay_id)
        metadata = dict(getattr(record, "metadata", None) or {}) if record else {}
        use_origin_pivot = bool(metadata.get("initial_fit_to_image")) and not bool(
            metadata.get("manual_transform_applied")
        )
        kwargs: dict[str, Any] = {
            "tx": 0.0,
            "ty": 0.0,
            "sx": 1.0,
            "sy": 1.0,
            "rotation_deg": 0.0,
            "opacity": 0.5,
            "visible": True,
            "z_order": 0,
        }
        if use_origin_pivot:
            kwargs["pivot"] = (0.0, 0.0)
        set_fn = self._win_method(
            "setVectorOverlayTransform", self.set_overlay_transform
        )
        try:
            set_fn(overlay_id, **kwargs)
        except TypeError:
            kwargs.pop("pivot", None)
            set_fn(overlay_id, **kwargs)

    def align_from_dock(self, overlay_id: str) -> None:
        win = self._window
        try:
            pair_count = self._win_method(
                "alignVectorOverlayFromLandmarks", self.align_from_landmarks
            )(overlay_id)
        except Exception as exc:
            if hasattr(win, "errorMessage"):
                win.errorMessage(
                    self._tr("Landmark Alignment"),
                    self._tr("Failed to align overlay landmarks: %s") % str(exc),
                )
            return
        self._post_status(
            self._tr("Aligned overlay from %d landmark pairs") % int(pair_count)
        )

    def refit_from_dock(self, overlay_id: str) -> None:
        win = self._window
        dock = getattr(win, "vector_overlay_dock", None)
        if isinstance(dock, VectorOverlayDockWidget):
            win._setVectorOverlayImportFitMargin(dock.import_fit_margin())
        changed = self._win_method("_refitVectorOverlay", self.refit_overlay)(
            overlay_id,
            fit_mode=None,
            fit_margin=None,
            sync_mode_from_dock=True,
            mark_dirty=True,
            sync_large_image=True,
            refresh_dock=True,
        )
        if changed:
            self._post_status(self._tr("Re-fit overlay to current image"))
        else:
            self._post_status(self._tr("Overlay already fits current image"))

    def refit_overlay(
        self,
        overlay_id: str,
        *,
        fit_mode: str | None,
        fit_margin: float | None,
        sync_mode_from_dock: bool,
        mark_dirty: bool,
        sync_large_image: bool,
        refresh_dock: bool,
    ) -> bool:
        win = self._window
        record_index, record = win._overlay_record_model(overlay_id)
        if record_index is None or record is None:
            return False
        overlay_shapes = list(win._iter_overlay_shapes(overlay_id))
        if not overlay_shapes:
            return False
        mode = win._vectorOverlayImportFitMode() if fit_mode is None else str(fit_mode)
        margin = (
            win._vectorOverlayImportFitMargin()
            if fit_margin is None
            else max(0.1, min(1.0, float(fit_margin)))
        )
        dock = getattr(win, "vector_overlay_dock", None)
        if sync_mode_from_dock and isinstance(dock, VectorOverlayDockWidget):
            mode = dock.import_fit_mode()
            margin = dock.import_fit_margin()
            win._setVectorOverlayImportFitMode(mode)
            win._setVectorOverlayImportFitMargin(margin)
        snapshot_before = [
            [
                (float(point.x()), float(point.y()))
                for point in list(getattr(shape, "points", []) or [])
            ]
            for shape in overlay_shapes
        ]
        canvas = getattr(win, "canvas", None)
        stored_backup = False
        if canvas is not None and callable(getattr(canvas, "storeShapes", None)):
            try:
                canvas.storeShapes()
                stored_backup = True
            except Exception as exc:
                logger.debug(
                    "Failed storing undo snapshot before overlay refit: %s", exc
                )
        metadata = dict(record.metadata or {})
        metadata.setdefault("source_kind", str(record.source_kind or "svg"))
        result = SimpleNamespace(shapes=overlay_shapes, metadata=metadata)
        try:
            win._fitImportedOverlayToImage(
                result,
                fit_mode=mode,
                fit_margin=margin,
                current_transform=record.transform,
            )
        except TypeError:
            win._fitImportedOverlayToImage(result, fit_mode=mode, fit_margin=margin)
        snapshot_after = [
            [
                (float(point.x()), float(point.y()))
                for point in list(getattr(shape, "points", []) or [])
            ]
            for shape in overlay_shapes
        ]
        changed = snapshot_before != snapshot_after
        if not changed:
            if (
                stored_backup
                and canvas is not None
                and isinstance(getattr(canvas, "shapesBackups", None), list)
                and len(canvas.shapesBackups) > 1
            ):
                canvas.shapesBackups.pop()
            return False
        records = win._overlay_records()
        updated = record
        updated.transform = overlay_transform_from_dict(
            result.metadata.get("transform"), default=record.transform
        )
        updated.metadata = dict(result.metadata or {})
        updated.editable_shapes = [
            win._editable_shape_vector(shape) for shape in list(overlay_shapes)
        ]
        records[record_index] = updated
        win._set_overlay_records(records)
        canvas = getattr(win, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()
        if refresh_dock:
            self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        if mark_dirty and hasattr(win, "setDirty"):
            win.setDirty()
        if sync_large_image:
            self._queue_large_image_refresh(sync_document=True)
        return True

    def on_fit_mode_applied(self, mode: str) -> None:
        win = self._window
        if str(mode or "") not in {"fit_window", "fit_width"}:
            return
        records = win._overlay_records()
        if not records:
            return
        changed = False
        fit_mode = win._vectorOverlayImportFitMode()
        fit_margin = win._vectorOverlayImportFitMargin()
        auto_refit_key = getattr(
            win, "_OVERLAY_AUTO_REFIT_KEY", self._OVERLAY_AUTO_REFIT_KEY
        )
        for record in records:
            metadata = dict(record.metadata or {})
            if not bool(metadata.get(auto_refit_key, False)):
                continue
            changed = (
                self._win_method("_refitVectorOverlay", self.refit_overlay)(
                    str(record.id or ""),
                    fit_mode=fit_mode,
                    fit_margin=fit_margin,
                    sync_mode_from_dock=False,
                    mark_dirty=False,
                    sync_large_image=False,
                    refresh_dock=False,
                )
                or changed
            )
        if not changed:
            return
        canvas = getattr(win, "canvas", None)
        if canvas is not None and hasattr(canvas, "update"):
            canvas.update()
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        self._queue_large_image_refresh(sync_document=True)
        if hasattr(win, "setDirty"):
            win.setDirty()

    def pair_from_dock(self, overlay_id: str) -> None:
        win = self._window
        try:
            self._win_method(
                "pairSelectedVectorOverlayLandmarks", self.pair_selected_landmarks
            )(overlay_id)
        except Exception as exc:
            if hasattr(win, "errorMessage"):
                win.errorMessage(
                    self._tr("Landmark Pairing"),
                    self._tr("Failed to pair selected landmarks: %s") % str(exc),
                )
            return
        self._post_status(self._tr("Paired selected overlay/image landmarks"))

    def remove_pair_from_dock(self, overlay_id: str, pair_id: str) -> None:
        removed = self._win_method(
            "removeVectorOverlayLandmarkPair", self.remove_landmark_pair
        )(overlay_id, pair_id)
        if removed:
            self._post_status(self._tr("Removed selected landmark pair"))

    def clear_pairs_from_dock(self, overlay_id: str) -> None:
        removed = self._win_method(
            "clearVectorOverlayLandmarkPairs", self.clear_landmark_pairs
        )(overlay_id)
        if removed:
            self._post_status(
                self._tr("Cleared %d explicit landmark pair(s)") % int(removed)
            )

    def select_pair_from_dock(self, overlay_id: str, pair_id: str) -> None:
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, pair_id or None)

    def select_current_pair(self, pair_id: str | None) -> None:
        overlay_id = self._win_method(
            "_currentVectorOverlayId", self.current_overlay_id
        )()
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, pair_id or None)

    def set_selected_landmark_pair(self, pair_id: str | None) -> None:
        normalized = str(pair_id or "") or None
        if normalized is None:
            self._win_method(
                "_applySelectedVectorOverlayPairHighlight",
                self.apply_selected_pair_highlight,
            )(None, None)
            return
        self._win_method("_selectCurrentVectorOverlayPair", self.select_current_pair)(
            normalized
        )

    def overlay_id_for_pair_id(self, pair_id: str) -> str:
        target_pair_id = str(pair_id or "")
        if not target_pair_id:
            return ""
        for overlay in self._list_overlays():
            overlay_id = str((overlay or {}).get("id") or "")
            landmark_summary = dict((overlay or {}).get("landmark_summary") or {})
            for pair in list(landmark_summary.get("explicit_pairs") or []):
                if str((pair or {}).get("pair_id") or "") == target_pair_id:
                    return overlay_id
        return ""

    def selected_pair_from_shapes(self, shapes: Any) -> tuple[str, str] | None:
        selected = list(shapes or [])
        point_shapes = [
            shape
            for shape in selected
            if str(getattr(shape, "shape_type", "") or "").lower() == "point"
            and getattr(shape, "points", None)
        ]
        if not point_shapes:
            return None
        pair_ids = set()
        overlay_ids = set()
        for shape in point_shapes:
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if not pair_id:
                continue
            pair_ids.add(pair_id)
            overlay_id = str(other.get("overlay_id") or "")
            if overlay_id:
                overlay_ids.add(overlay_id)
        if len(pair_ids) != 1:
            return None
        pair_id = next(iter(pair_ids))
        overlay_id = next(iter(overlay_ids), "")
        if not overlay_id:
            overlay_id = self._win_method(
                "_overlay_id_for_pair_id", self.overlay_id_for_pair_id
            )(pair_id)
        if not overlay_id:
            return None
        return overlay_id, pair_id

    def sync_selected_pair_from_shapes(self, shapes: Any) -> None:
        win = self._window
        pair = self._win_method(
            "_selectedVectorOverlayPairFromShapes", self.selected_pair_from_shapes
        )(shapes)
        if pair is None:
            if getattr(win, "_selected_overlay_landmark_pair_id", None):
                self._win_method(
                    "_applySelectedVectorOverlayPairHighlight",
                    self.apply_selected_pair_highlight,
                )(None, None)
            return
        overlay_id, pair_id = pair
        if str(getattr(win, "_selected_overlay_landmark_overlay_id", "") or "") == str(
            overlay_id
        ) and str(getattr(win, "_selected_overlay_landmark_pair_id", "") or "") == str(
            pair_id
        ):
            return
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, pair_id)

    def apply_selected_pair_highlight(
        self, overlay_id: str | None, pair_id: str | None
    ) -> None:
        win = self._window
        selected_overlay_id = str(overlay_id or "")
        selected_pair_id = str(pair_id or "")
        if not selected_overlay_id or not selected_pair_id:
            selected_pair_id = ""
        else:
            valid_pair_ids = {
                str(pair.get("pair_id") or "")
                for overlay in self._list_overlays()
                if str((overlay or {}).get("id") or "") == selected_overlay_id
                for pair in list(
                    dict((overlay or {}).get("landmark_summary") or {}).get(
                        "explicit_pairs"
                    )
                    or []
                )
            }
            if selected_pair_id not in valid_pair_ids:
                selected_pair_id = ""
        current_overlay_id = str(
            getattr(win, "_selected_overlay_landmark_overlay_id", "") or ""
        )
        current_pair_id = str(
            getattr(win, "_selected_overlay_landmark_pair_id", "") or ""
        )
        canvas = getattr(win, "canvas", None)
        large_image_view = getattr(win, "large_image_view", None)
        dock = getattr(win, "vector_overlay_dock", None)
        if (
            current_overlay_id == selected_overlay_id
            and current_pair_id == selected_pair_id
        ):
            if canvas is not None and hasattr(canvas, "setSelectedOverlayLandmarkPair"):
                canvas.setSelectedOverlayLandmarkPair(selected_pair_id)
            if large_image_view is not None and hasattr(
                large_image_view, "set_selected_landmark_pair"
            ):
                large_image_view.set_selected_landmark_pair(selected_pair_id)
            if isinstance(dock, VectorOverlayDockWidget):
                dock.set_selected_pair(
                    selected_overlay_id or current_overlay_id, selected_pair_id
                )
            return
        win._selected_overlay_landmark_overlay_id = selected_overlay_id or None
        win._selected_overlay_landmark_pair_id = selected_pair_id or None
        if canvas is not None and hasattr(canvas, "setSelectedOverlayLandmarkPair"):
            canvas.setSelectedOverlayLandmarkPair(selected_pair_id)
        if selected_overlay_id and selected_pair_id:
            self._win_method("_selectVectorOverlayPairShapes", self.select_pair_shapes)(
                selected_overlay_id, selected_pair_id
            )
        if large_image_view is not None and hasattr(
            large_image_view, "set_selected_landmark_pair"
        ):
            large_image_view.set_selected_landmark_pair(selected_pair_id)
        if isinstance(dock, VectorOverlayDockWidget):
            dock.set_selected_pair(
                selected_overlay_id or current_overlay_id, selected_pair_id
            )

    def select_pair_shapes(self, overlay_id: str, pair_id: str) -> None:
        win = self._window
        overlay_shape = None
        for shape in win._iter_overlay_shapes(overlay_id):
            other = dict(getattr(shape, "other_data", {}) or {})
            if str(other.get("overlay_landmark_pair_id") or "") == str(pair_id):
                overlay_shape = shape
                break
        image_shape = win._find_image_landmark_pair_shape(pair_id)
        selected_shapes = [
            shape for shape in (overlay_shape, image_shape) if shape is not None
        ]
        if len(selected_shapes) != 2:
            return
        canvas = getattr(win, "canvas", None)
        win._vector_overlay_pair_sync_in_progress = True
        try:
            if canvas is not None and hasattr(canvas, "selectShapes"):
                canvas.selectShapes(selected_shapes)
            elif canvas is not None:
                canvas.selectedShapes = list(selected_shapes)
            if hasattr(win, "shapeSelectionChanged"):
                win.shapeSelectionChanged(selected_shapes)
        finally:
            win._vector_overlay_pair_sync_in_progress = False

    def current_overlay_id(self) -> str | None:
        win = self._window
        dock = getattr(win, "vector_overlay_dock", None)
        if isinstance(dock, VectorOverlayDockWidget):
            return dock._selected_overlay_id()
        overlays = self._list_overlays()
        if len(overlays) == 1:
            return str((overlays[0] or {}).get("id") or "")
        return None

    def overlay_bounds_center(self, overlay_id: str) -> tuple[float, float]:
        points = []
        for shape in self._window._iter_overlay_shapes(overlay_id):
            points.extend(
                [
                    (float(point.x()), float(point.y()))
                    for point in getattr(shape, "points", [])
                ]
            )
        return points_bounds_center(points)

    def sync_overlay_visibility_items(self, overlay_id: str, visible: bool) -> None:
        label_list = getattr(self._window, "labelList", None)
        if label_list is None:
            return
        with QtCore.QSignalBlocker(label_list):
            for index in range(label_list.count()):
                item = label_list.item(index)
                shape = item.shape() if hasattr(item, "shape") else None
                other = dict(getattr(shape, "other_data", {}) or {})
                if other.get("overlay_id") != overlay_id:
                    continue
                item.setCheckState(
                    QtCore.Qt.Checked if visible else QtCore.Qt.Unchecked
                )

    def set_all_overlays_visible(self, visible: bool) -> int:
        win = self._window
        if not isinstance(getattr(win, "otherData", None), dict):
            return 0
        raw_overlays = win.otherData.get("svg_overlays")
        if not isinstance(raw_overlays, list) or not raw_overlays:
            self._win_method("_syncVectorOverlayActionState", self.sync_action_state)()
            return 0
        overlays = list(raw_overlays)

        visible_flag = bool(visible)
        changed = 0
        for idx, overlay in enumerate(overlays):
            current = dict(overlay or {})
            overlay_id = str(current.get("id") or "")
            transform = overlay_transform_from_dict(current.get("transform"))
            if transform.visible == visible_flag:
                continue
            target_transform = OverlayTransform(
                tx=transform.tx,
                ty=transform.ty,
                sx=transform.sx,
                sy=transform.sy,
                rotation_deg=transform.rotation_deg,
                opacity=transform.opacity,
                visible=visible_flag,
                z_order=transform.z_order,
            )
            current["transform"] = overlay_transform_to_dict(target_transform)
            metadata = dict(current.get("metadata") or {})
            metadata["transform"] = dict(current["transform"])
            current["metadata"] = metadata
            overlays[idx] = current
            for shape in win._iter_overlay_shapes(overlay_id):
                other = dict(getattr(shape, "other_data", {}) or {})
                other["overlay_visible"] = visible_flag
                other["overlay_document_transform"] = overlay_transform_to_dict(
                    target_transform
                )
                shape.other_data = other
                shape.visible = visible_flag
            self._win_method(
                "_sync_overlay_visibility_items", self.sync_overlay_visibility_items
            )(overlay_id, visible_flag)
            changed += 1

        if changed <= 0:
            self._win_method("_syncVectorOverlayActionState", self.sync_action_state)()
            return 0

        win.otherData["svg_overlays"] = overlays
        canvas = getattr(win, "canvas", None)
        if canvas is not None:
            canvas.update()
        self._queue_large_image_refresh(sync_document=True)
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        self._win_method("_syncVectorOverlayActionState", self.sync_action_state)()
        if hasattr(win, "setDirty"):
            win.setDirty()
        return changed

    def toggle_overlays_visible(self, value: bool = False) -> None:
        self._win_method("setAllVectorOverlaysVisible", self.set_all_overlays_visible)(
            bool(value)
        )

    def sync_action_state(self) -> None:
        win = self._window
        actions = getattr(win, "actions", None)
        action = getattr(actions, "toggle_vector_overlays_visible", None)
        if action is None:
            return
        overlays = self._list_overlays()
        enabled = bool(overlays)
        checked = enabled and all(
            bool(dict(overlay.get("transform") or {}).get("visible", True))
            for overlay in overlays
        )
        with QtCore.QSignalBlocker(action):
            action.setEnabled(enabled)
            action.setChecked(bool(checked))

    def set_overlay_transform(
        self,
        overlay_id: str,
        *,
        tx: float | None = None,
        ty: float | None = None,
        sx: float | None = None,
        sy: float | None = None,
        rotation_deg: float | None = None,
        opacity: float | None = None,
        visible: bool | None = None,
        z_order: int | None = None,
        refresh_dock: bool = True,
        pivot: tuple[float, float] | None = None,
    ) -> bool:
        win = self._window
        overlay_index, current_record = win._overlay_record_model(overlay_id)
        if overlay_index is None or current_record is None:
            return False

        current_transform = current_record.transform
        target_transform = OverlayTransform(
            tx=current_transform.tx if tx is None else float(tx),
            ty=current_transform.ty if ty is None else float(ty),
            sx=current_transform.sx if sx is None else float(sx),
            sy=current_transform.sy if sy is None else float(sy),
            rotation_deg=(
                current_transform.rotation_deg
                if rotation_deg is None
                else float(rotation_deg)
            ),
            opacity=current_transform.opacity if opacity is None else float(opacity),
            visible=current_transform.visible if visible is None else bool(visible),
            z_order=current_transform.z_order if z_order is None else int(z_order),
        )
        if abs(target_transform.sx) < 1e-8 or abs(target_transform.sy) < 1e-8:
            raise ValueError("Overlay scale must be non-zero")

        resolved_pivot = (
            pivot
            if pivot is not None
            else self._win_method("_overlay_bounds_center", self.overlay_bounds_center)(
                overlay_id
            )
        )
        affine_delta = overlay_delta_matrix(
            current_transform, target_transform, pivot=resolved_pivot
        )
        has_geometry_delta = not (
            current_transform.tx == target_transform.tx
            and current_transform.ty == target_transform.ty
            and current_transform.sx == target_transform.sx
            and current_transform.sy == target_transform.sy
            and current_transform.rotation_deg == target_transform.rotation_deg
        )
        canvas = getattr(win, "canvas", None)
        if (
            has_geometry_delta
            and canvas is not None
            and callable(getattr(canvas, "storeShapes", None))
        ):
            try:
                canvas.storeShapes()
            except Exception as exc:
                logger.debug(
                    "Failed storing undo snapshot before overlay transform: %s", exc
                )
        for shape in win._iter_overlay_shapes(overlay_id):
            if has_geometry_delta:
                apply_affine_to_shape_points(shape, affine_delta)
            other = dict(getattr(shape, "other_data", {}) or {})
            other["overlay_visible"] = target_transform.visible
            other["overlay_opacity"] = target_transform.opacity
            other["overlay_z_order"] = target_transform.z_order
            other["overlay_document_transform"] = overlay_transform_to_dict(
                target_transform
            )
            shape.other_data = other
            shape.visible = bool(target_transform.visible)

        records = win._overlay_records()
        current_record.transform = target_transform
        metadata = dict(current_record.metadata or {})
        metadata["transform"] = overlay_transform_to_dict(target_transform)
        if has_geometry_delta and pivot is None:
            metadata["manual_transform_applied"] = True
        elif pivot == (0.0, 0.0):
            metadata.pop("manual_transform_applied", None)
        current_record.metadata = metadata
        current_record.editable_shapes = [
            win._editable_shape_vector(shape)
            for shape in win._iter_overlay_shapes(overlay_id)
        ]
        records[overlay_index] = current_record
        win._set_overlay_records(records)

        canvas = getattr(win, "canvas", None)
        if canvas is not None:
            canvas.update()
        self._queue_large_image_refresh(sync_document=True)
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, getattr(win, "_selected_overlay_landmark_pair_id", None))
        self._win_method(
            "_sync_overlay_visibility_items", self.sync_overlay_visibility_items
        )(overlay_id, target_transform.visible)
        if refresh_dock:
            self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        self._win_method("_syncVectorOverlayActionState", self.sync_action_state)()
        if hasattr(win, "setDirty"):
            win.setDirty()
        return True

    def align_from_landmarks(self, overlay_id: str) -> int:
        win = self._window
        overlay_index, current_record = win._overlay_record_model(overlay_id)
        if overlay_index is None or current_record is None:
            return 0

        pairs = win._collect_overlay_landmark_pairs(overlay_id)
        if len(pairs) < 3:
            raise ValueError(
                "Need at least 3 matching point landmarks shared by label/group_id"
            )

        source = [src for src, _dst, _key in pairs]
        target = [dst for _src, dst, _key in pairs]
        matrix = solve_affine_from_landmarks(source, target)

        canvas = getattr(win, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "storeShapes", None)):
            try:
                canvas.storeShapes()
            except Exception as exc:
                logger.debug(
                    "Failed storing undo snapshot before landmark alignment: %s", exc
                )

        current_transform = current_record.transform
        reset_transform = OverlayTransform(
            opacity=current_transform.opacity,
            visible=current_transform.visible,
            z_order=current_transform.z_order,
        )
        reset_transform_dict = overlay_transform_to_dict(reset_transform)
        for shape in win._iter_overlay_shapes(overlay_id):
            apply_affine_to_shape_points(shape, matrix)
            other = dict(getattr(shape, "other_data", {}) or {})
            other["overlay_landmark_alignment_matrix"] = matrix.tolist()
            other["overlay_landmark_pair_count"] = len(pairs)
            other["overlay_document_transform"] = dict(reset_transform_dict)
            shape.other_data = other

        metadata = dict(current_record.metadata or {})
        metadata["transform"] = dict(reset_transform_dict)
        metadata["manual_transform_applied"] = True
        metadata["landmark_alignment"] = {
            "affine_matrix": np.asarray(matrix, dtype=float).tolist(),
            "pair_count": len(pairs),
            "keys": [list(key) for _src, _dst, key in pairs],
        }
        records = win._overlay_records()
        current_record.transform = reset_transform
        current_record.metadata = metadata
        current_record.editable_shapes = [
            win._editable_shape_vector(shape)
            for shape in win._iter_overlay_shapes(overlay_id)
        ]
        records[overlay_index] = current_record
        win._set_overlay_records(records)
        win._sync_overlay_record_landmark_pairs(overlay_id)

        canvas = getattr(win, "canvas", None)
        if canvas is not None:
            canvas.update()
        self._queue_large_image_refresh(sync_document=True)
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, getattr(win, "_selected_overlay_landmark_pair_id", None))
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        if hasattr(win, "setDirty"):
            win.setDirty()
        return len(pairs)

    def pair_selected_landmarks(self, overlay_id: str) -> str:
        win = self._window
        candidate = win._selected_point_pair_candidate(overlay_id)
        if candidate is None:
            raise ValueError(
                "Select exactly two point shapes: one overlay point and one image point."
            )
        overlay_shape, image_shape = candidate
        pair_id = f"overlay_pair_{uuid4().hex}"
        for shape in (overlay_shape, image_shape):
            other = dict(getattr(shape, "other_data", {}) or {})
            other["overlay_landmark_pair_id"] = pair_id
            shape.other_data = other
        canvas = getattr(win, "canvas", None)
        if canvas is not None:
            canvas.update()
        win._sync_overlay_record_landmark_pairs(overlay_id)
        self._queue_large_image_refresh(sync_document=True)
        self._win_method(
            "_applySelectedVectorOverlayPairHighlight",
            self.apply_selected_pair_highlight,
        )(overlay_id, pair_id)
        self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
        if hasattr(win, "setDirty"):
            win.setDirty()
        return pair_id

    def remove_landmark_pair(self, overlay_id: str, pair_id: str) -> bool:
        win = self._window
        removed = False
        for shape in list(win._iter_overlay_shapes(overlay_id)) + list(
            win._iter_non_overlay_shapes()
        ):
            other = dict(getattr(shape, "other_data", {}) or {})
            if str(other.get("overlay_landmark_pair_id") or "") != str(pair_id):
                continue
            other.pop("overlay_landmark_pair_id", None)
            shape.other_data = other
            removed = True
        if removed:
            canvas = getattr(win, "canvas", None)
            if canvas is not None:
                canvas.update()
            win._sync_overlay_record_landmark_pairs(overlay_id)
            self._queue_large_image_refresh(sync_document=True)
            if str(getattr(win, "_selected_overlay_landmark_pair_id", "") or "") == str(
                pair_id
            ):
                self._win_method(
                    "_applySelectedVectorOverlayPairHighlight",
                    self.apply_selected_pair_highlight,
                )(overlay_id, None)
            self._win_method("_refreshVectorOverlayDock", self.refresh_dock)()
            if hasattr(win, "setDirty"):
                win.setDirty()
        return removed

    def clear_landmark_pairs(self, overlay_id: str) -> int:
        win = self._window
        pair_ids = set()
        for shape in win._iter_overlay_shapes(overlay_id):
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if pair_id:
                pair_ids.add(pair_id)
        removed = 0
        for pair_id in pair_ids:
            if self._win_method(
                "removeVectorOverlayLandmarkPair", self.remove_landmark_pair
            )(overlay_id, pair_id):
                removed += 1
        return removed

    def export_overlay(
        self,
        _value: bool = False,
        *,
        overlay_id: str | None = None,
        output_path: str | None = None,
    ) -> str | None:
        win = self._window
        resolved_overlay_id = str(
            overlay_id
            or self._win_method("_currentVectorOverlayId", self.current_overlay_id)()
            or ""
        )
        if not resolved_overlay_id:
            if hasattr(win, "errorMessage"):
                win.errorMessage(
                    self._tr("Export Vector Overlay"),
                    self._tr("Select or import an overlay before exporting."),
                )
            return None
        document = win.buildVectorOverlayDocument(resolved_overlay_id)
        if document is None:
            if hasattr(win, "errorMessage"):
                win.errorMessage(
                    self._tr("Export Vector Overlay"),
                    self._tr(
                        "Could not find the selected overlay in the current project."
                    ),
                )
            return None

        target = output_path
        if not target:
            suggested = f"{Path(document.source_path or 'overlay').stem}_corrected.svg"
            target, _ = QtWidgets.QFileDialog.getSaveFileName(
                self._parent_widget(),
                self._tr("Export Vector Overlay"),
                str(Path(getattr(win, "lastOpenDir", None) or Path.home()) / suggested),
                self._tr(
                    "SVG files (*.svg);;Overlay JSON files (*.json);;LabelMe JSON files (*.labelme.json)"
                ),
            )
        if not target:
            return None

        suffix = Path(target).suffix.lower()
        target_name = Path(target).name.lower()
        try:
            if target_name.endswith(".labelme.json"):
                exported = export_overlay_document_labelme(document, target)
            elif suffix == ".json":
                exported = export_overlay_document_json(document, target)
            else:
                exported = export_overlay_document_svg(document, target)
        except (OSError, ValueError) as exc:
            if hasattr(win, "errorMessage"):
                win.errorMessage(
                    self._tr("Export Vector Overlay"),
                    self._tr("Failed to export vector overlay: %s") % str(exc),
                )
            return None
        win.lastOpenDir = str(exported.parent)
        self._post_status(
            self._tr("Exported corrected overlay to %s") % str(exported.name)
        )
        return str(exported)
