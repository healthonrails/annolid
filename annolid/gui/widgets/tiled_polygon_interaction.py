"""Polygon/shape drawing, vertex editing, selection, and shared-topology interaction for TiledImageView."""

from __future__ import annotations

import math

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.large_image_modes import is_tile_native_create_mode
from annolid.gui.shape import Shape
from annolid.gui.shape_geometry import (
    circle_from_three_points,
    find_neighbor_shape,
    move_oriented_rect_vertex,
    oriented_rect_from_three_points,
    rotate_oriented_rect_by_vertex,
)
from annolid.gui.shared_vertices import SharedTopologyRegistry
from annolid.gui.widgets.tiled_graphics_items import (
    _LandmarkPairEndpointItem,
    _LandmarkPairItem,
    _ShapeGraphicsItem,
)
from annolid.gui.widgets.tiled_overlay_geometry import (
    clamp_move_delta_to_scene,
    clamp_scene_point,
    hit_test_shapes,
    is_editable_shape,
    is_selectable_shape,
    nearest_shape_vertex,
)
from annolid.utils.logger import logger

CURSOR_DEFAULT = QtCore.Qt.ArrowCursor
CURSOR_POINT = QtCore.Qt.PointingHandCursor
CURSOR_DRAW = QtCore.Qt.CrossCursor
CURSOR_MOVE = QtCore.Qt.ClosedHandCursor
CURSOR_GRAB = QtCore.Qt.OpenHandCursor


class TiledPolygonInteractionMixin:
    """Shape overlay rendering, selection, drawing, vertex editing, and shared-boundary interaction."""

    def drawing(self) -> bool:
        return self.mode == self.CREATE

    def editing(self) -> bool:
        return self.mode == self.EDIT

    def setEditing(self, value=True) -> None:
        self.mode = self.EDIT if value else self.CREATE
        self._clearSharedBoundaryReshape()
        self._dragging_shape = False
        self._shape_moved_during_drag = False
        self._active_shape = None
        self._active_vertex_index = None
        self._active_edge_index = None
        self._last_scene_pos = None
        if self.mode == self.EDIT:
            self.current = None
            self._adjoining_default_point_pending = False
            self._clear_adjoining_source()
            self._preview_item.setPath(QtGui.QPainterPath())
            self._preview_vertices_item.setPath(QtGui.QPainterPath())
            self._preview_close_item.setPath(QtGui.QPainterPath())
            self.drawingPolygon.emit(False)
            self.restoreCursor()
        else:
            self._set_selected_vertex(None, None)
        self._notify_host_large_image_document_changed()

    def _supports_create_mode(self, create_mode: str) -> bool:
        return is_tile_native_create_mode(create_mode)

    def set_shapes(self, shapes) -> None:
        self._clearSharedBoundaryReshape()
        previous_overlay_items = list(self._overlay_items or [])
        previous_by_shape_id: dict[int, _ShapeGraphicsItem] = {}
        for item in previous_overlay_items:
            if isinstance(item, _ShapeGraphicsItem):
                previous_by_shape_id[id(item._ann_shape)] = item
        self._overlay_items = []
        for item in self._pair_items:
            self._scene.removeItem(item)
        self._pair_items = []
        for item in self._pair_endpoint_items:
            self._scene.removeItem(item)
        self._pair_endpoint_items = []
        shapes_list = shapes if isinstance(shapes, list) else list(shapes or [])
        self._shapes = shapes_list
        self._shared_finalize_topology_edit()
        selected_ids = {id(shape) for shape in (self.selectedShapes or [])}
        self.selectedShapes = [
            shape for shape in shapes_list if id(shape) in selected_ids
        ]
        for item in self._make_pair_overlay_items(shapes_list):
            self._scene.addItem(item)
            self._pair_items.append(item)
        for item in self._make_pair_endpoint_items(shapes_list):
            self._scene.addItem(item)
            self._pair_endpoint_items.append(item)
        used_shape_ids: set[int] = set()
        for shape in shapes_list:
            shape_id = id(shape)
            used_shape_ids.add(shape_id)
            reused = previous_by_shape_id.get(shape_id)
            if reused is not None:
                other = dict(getattr(shape, "other_data", {}) or {})
                visible = bool(getattr(shape, "visible", True)) and bool(
                    other.get("overlay_visible", True)
                )
                if visible and bool(getattr(shape, "points", []) or []):
                    reused.content_size = self._content_size
                    reused.setVisible(True)
                    reused.setOpacity(
                        max(0.0, min(1.0, float(other.get("overlay_opacity", 1.0))))
                    )
                    reused.setZValue(100.0 + float(other.get("overlay_z_order", 0)))
                    reused.sync_shape_geometry()
                    self._overlay_items.append(reused)
                else:
                    self._scene.removeItem(reused)
                continue
            item = self._make_overlay_item(shape)
            if item is not None:
                self._scene.addItem(item)
                self._overlay_items.append(item)
        for item in previous_overlay_items:
            if not isinstance(item, _ShapeGraphicsItem):
                continue
            if id(item._ann_shape) in used_shape_ids:
                continue
            self._scene.removeItem(item)
        self._refresh_overlay_render_metrics()
        self._notify_host_large_image_document_changed()

    def _refresh_overlay_render_metrics(self) -> None:
        scale = self.current_scale()
        for item in self._overlay_items:
            if isinstance(item, _ShapeGraphicsItem):
                item.set_current_scale(scale)

    def _refresh_overlay_geometry(self) -> None:
        for item in self._overlay_items:
            if isinstance(item, _ShapeGraphicsItem):
                # Hidden or detached items are intentionally left untouched.
                # Calling prepareGeometryChange on those items can crash Qt.
                if not item.isVisible() or item.scene() is None:
                    continue
                try:
                    item.sync_shape_geometry()
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Failed syncing overlay item geometry: %s", exc)
                    continue

    def set_selected_landmark_pair(self, pair_id: str | None) -> None:
        self._selected_overlay_landmark_pair_id = str(pair_id or "") or None
        for item in self._pair_items:
            if isinstance(item, _LandmarkPairItem):
                item.set_selected(
                    item.pair_id == self._selected_overlay_landmark_pair_id
                )
        for item in self._pair_endpoint_items:
            if isinstance(item, _LandmarkPairEndpointItem):
                item.set_selected(
                    item.pair_id == self._selected_overlay_landmark_pair_id
                )

    def _apply_selection(self, shapes, *, emit_signal: bool = False) -> None:
        selected = list(shapes or [])
        selected_ids = {id(shape) for shape in selected}
        prev_selected_ids = {id(shape) for shape in (self.selectedShapes or [])}
        self.selectedShapes = [
            shape for shape in self._shapes if id(shape) in selected_ids
        ]
        if (
            self._selected_vertex_shape is not None
            and id(self._selected_vertex_shape) not in selected_ids
        ):
            self._set_selected_vertex(None, None)
        changed_ids = selected_ids ^ prev_selected_ids
        for shape in self._shapes:
            is_sel = id(shape) in selected_ids
            try:
                shape.selected = is_sel
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed setting shape.selected in tiled view: %s", exc)
            try:
                if not is_sel:
                    shape.highlightClear()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed clearing shape highlight in tiled view: %s", exc)
        items_by_shape_id = {
            id(item._ann_shape): item
            for item in self._overlay_items
            if isinstance(item, _ShapeGraphicsItem)
        }
        needs_rebuild = any(
            id(s) not in items_by_shape_id
            for s in self.selectedShapes
            if getattr(s, "visible", True) and getattr(s, "points", None)
        )
        if needs_rebuild:
            self.set_shapes(self._shapes)
        else:
            for shape_id in changed_ids | selected_ids:
                item = items_by_shape_id.get(shape_id)
                if item is not None and item.isVisible() and item.scene() is not None:
                    item.update()
        if emit_signal:
            self.selectionChanged.emit(list(self.selectedShapes))
        if changed_ids or emit_signal:
            self._defer_host_large_image_document_changed()

    def _set_selected_vertex(
        self, shape, index: int | None, *, apply_highlight: bool = True
    ) -> None:
        previous_shape = self._selected_vertex_shape
        if shape is None or index is None:
            self._selected_vertex_shape = None
            self._selected_vertex_index = None
            if previous_shape is not None and previous_shape is not shape:
                try:
                    previous_shape.highlightClear()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed clearing previous vertex highlight: %s", exc)
            self.vertexSelected.emit(False)
            return
        points = list(getattr(shape, "points", []) or [])
        normalized = int(index)
        if normalized < 0 or normalized >= len(points):
            self._selected_vertex_shape = None
            self._selected_vertex_index = None
            if previous_shape is not None and previous_shape is not shape:
                try:
                    previous_shape.highlightClear()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed clearing previous vertex highlight on out-of-range index: %s",
                        exc,
                    )
            self.vertexSelected.emit(False)
            return
        if previous_shape is not None and previous_shape is not shape:
            try:
                previous_shape.highlightClear()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed clearing previous shape highlight: %s", exc)
        self._selected_vertex_shape = shape
        self._selected_vertex_index = normalized
        if apply_highlight:
            try:
                shape.highlightVertex(normalized, shape.MOVE_VERTEX)
            except (
                AttributeError,
                IndexError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.debug(
                    "Failed highlighting selected vertex %s: %s", normalized, exc
                )
        self.vertexSelected.emit(True)

    def selectedVertex(self) -> bool:
        shape = self._selected_vertex_shape
        index = self._selected_vertex_index
        if shape is None or index is None:
            return False
        if not any(item is shape for item in self._shapes):
            return False
        points = list(getattr(shape, "points", []) or [])
        return 0 <= int(index) < len(points)

    def _boundary_polygon_source(self):
        if (
            self._active_shape is not None
            and str(getattr(self._active_shape, "shape_type", "") or "").lower()
            == "polygon"
            and len(getattr(self._active_shape, "points", []) or []) >= 2
            and self._active_edge_index is not None
        ):
            return self._active_shape, self._active_edge_index
        return None, None

    def _selected_polygon_source(self):
        candidates = list(self.selectedShapes or [])
        if not candidates:
            host = getattr(self, "_host_window", None)
            canvas = getattr(host, "canvas", None) if host is not None else None
            candidates = list(getattr(canvas, "selectedShapes", []) or [])
        for item in candidates:
            if (
                str(getattr(item, "shape_type", "") or "").lower() == "polygon"
                and len(getattr(item, "points", []) or []) >= 2
            ):
                return item
        return None

    def _selected_shared_boundary_candidate(self):
        shape = self._selected_polygon_source()
        if shape is None or (hasattr(shape, "is_locked") and shape.is_locked()):
            return None
        registry = getattr(self, "_shared_topology_registry", None)
        if not isinstance(registry, SharedTopologyRegistry):
            return None
        for edge_id in list(getattr(shape, "shared_edge_ids", []) or []):
            if not edge_id:
                continue
            try:
                if len(registry.edge_occurrences(edge_id)) >= 2:
                    return shape
            except Exception as exc:
                logger.debug(
                    "Failed checking shared edge occurrences for %s: %s", edge_id, exc
                )
                continue
        return None

    def _adjoining_boundary_source(self):
        source = getattr(self, "_adjoining_source_shape", None)
        if source is not None and source in (self._shapes or []):
            return source
        return self._selected_polygon_source()

    def _clear_adjoining_source(self):
        self._adjoining_source_shape = None

    def canStartAdjoiningPolygon(self) -> bool:
        return self._selected_polygon_source() is not None

    def _shared_boundary_source(self):
        shape = self._active_shape
        edge_index = self._active_edge_index
        if shape is None or edge_index is None:
            return None, None
        if hasattr(shape, "is_locked") and shape.is_locked():
            return None, None
        if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
            return None, None
        try:
            edge_id = shape.shared_edge_id(int(edge_index))
        except Exception as exc:
            logger.debug(
                "Failed resolving shared_edge_id at index %s: %s", edge_index, exc
            )
            edge_id = None
        if not edge_id:
            return None, None
        registry = getattr(self, "_shared_topology_registry", None)
        if isinstance(registry, SharedTopologyRegistry):
            if len(registry.edge_occurrences(edge_id)) < 2:
                return None, None
        return shape, int(edge_index)

    def canStartSharedBoundaryReshape(self) -> bool:
        shape, edge_index = self._shared_boundary_source()
        if shape is not None and edge_index is not None:
            return True
        return self._selected_shared_boundary_candidate() is not None

    def startSharedBoundaryReshape(self) -> bool:
        shape, edge_index = self._shared_boundary_source()
        if shape is None or edge_index is None:
            shape = self._selected_shared_boundary_candidate()
            edge_index = None
        if shape is None:
            return False
        self._shared_boundary_reshape_mode = True
        self._shared_boundary_shape = shape
        self._shared_boundary_edge_index = (
            int(edge_index) if edge_index is not None else None
        )
        self._dragging_shared_boundary = False
        self._shared_boundary_last_pos = None
        self.overrideCursor(CURSOR_MOVE)
        self._set_hover_feedback(self.tr("Drag shared boundary to reshape"))
        self._notify_host_large_image_document_changed()
        return True

    def _clearSharedBoundaryReshape(self) -> None:
        self._shared_boundary_reshape_mode = False
        self._shared_boundary_shape = None
        self._shared_boundary_edge_index = None
        self._dragging_shared_boundary = False
        self._shared_boundary_last_pos = None

    def _reshapeSharedBoundaryBy(self, delta) -> bool:
        shape = self._shared_boundary_shape
        edge_index = self._shared_boundary_edge_index
        if shape is None or edge_index is None:
            return False
        if hasattr(shape, "is_locked") and shape.is_locked():
            return False
        bounded = clamp_move_delta_to_scene(
            [shape],
            delta,
            self.sceneRect(),
            allow_outside=bool(self._allow_points_outside_image),
        )
        if bounded is None:
            return False
        if not self._shared_reshape_boundary(shape, int(edge_index), bounded):
            return False
        self._refresh_overlay_geometry()
        return True

    def adjoiningPolygonSeed(self, edge_index=None):
        _ = edge_index
        return None

    def beginAdjoiningPolygonFromSeed(self, seed_shape) -> bool:
        if seed_shape is None:
            return False
        seed_points = getattr(seed_shape, "points", None) or []
        if len(seed_points) < 2:
            return False
        seed = seed_shape
        self.current = seed
        self.current.setOpen()
        self.current.fill = bool(getattr(seed_shape, "fill", False))
        try:
            self.current.highlightClear()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed clearing highlight on adjoining polygon seed: %s", exc)
        self._active_shape = None
        self._active_vertex_index = None
        self._active_edge_index = None
        self._set_selected_vertex(None, None)
        self._apply_selection([], emit_signal=True)
        self.mode = self.CREATE
        self.createMode = "polygon"
        self.overrideCursor(CURSOR_DRAW)
        last_point = QtCore.QPointF(seed_points[-1])
        before_len = len(self.current.points)
        self.current.addPoint(QtCore.QPointF(last_point))
        self._adjoining_default_point_pending = len(self.current.points) > before_len
        self._update_drawing_preview(last_point)
        self.drawingPolygon.emit(True)
        self._notify_host_large_image_document_changed()
        return True

    def startAdjoiningPolygonFromSelection(self, edge_index=None) -> bool:
        shape = self._selected_polygon_source()
        if shape is None:
            return False
        seed = self._shared_adjoining_seed_for_shape(shape, edge_index=edge_index)
        if seed is None:
            return False
        self._adjoining_source_shape = shape
        self._adjoining_default_point_pending = False
        self.beginAdjoiningPolygonFromSeed(seed)
        return True

    def removeSelectedPoint(self) -> bool:
        shape = self._selected_vertex_shape
        index = self._selected_vertex_index
        if shape is None or index is None:
            return False
        if hasattr(shape, "is_locked") and shape.is_locked():
            return False
        points = list(getattr(shape, "points", []) or [])
        normalized = int(index)
        if normalized < 0 or normalized >= len(points):
            return False
        removed = self._shared_remove_vertex(shape, normalized)
        if (
            not removed
            and str(getattr(shape, "shape_type", "") or "").lower() != "polygon"
        ):
            before_count = len(points)
            remove_fn = getattr(shape, "removePoint", None)
            if callable(remove_fn):
                remove_fn(normalized)
                removed = len(getattr(shape, "points", []) or []) < before_count
        if not removed:
            return False
        updated_points = list(getattr(shape, "points", []) or [])
        try:
            shape.highlightClear()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed clearing shape highlight after point removal: %s", exc)
        if not updated_points:
            # Mutate in place to keep any shared list alias with canvas.shapes intact.
            self._shapes[:] = [item for item in self._shapes if item is not shape]
            self._set_selected_vertex(None, None)
            selected = [item for item in self.selectedShapes if item is not shape]
            self._apply_selection(selected, emit_signal=True)
            self.set_shapes(self._shapes)
            self.shapeMoved.emit()
            return True
        next_index = min(normalized, len(updated_points) - 1)
        self._set_selected_vertex(shape, next_index)
        if not any(item is shape for item in self.selectedShapes):
            self._apply_selection([shape], emit_signal=True)
        else:
            self.set_shapes(self._shapes)
        self.shapeMoved.emit()
        return True

    def setShapeVisible(self, shape, value, *, emit_selection: bool = True):
        visible_flag = bool(value)
        try:
            shape.visible = visible_flag
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating shape.visible flag: %s", exc)
        matched_item = None
        for item in list(self._overlay_items or []):
            if getattr(item, "_ann_shape", None) is shape:
                matched_item = item
                item.setVisible(visible_flag)
                # Only sync geometry when showing; syncing on hidden items can
                # cause crashes in Qt's graphics system (prepareGeometryChange
                # on invisible items is unsafe).
                if visible_flag:
                    try:
                        item.sync_shape_geometry()
                    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                        logger.debug(
                            "Failed syncing overlay item geometry on show: %s", exc
                        )
                break
        if visible_flag and matched_item is None:
            item = self._make_overlay_item(shape)
            if item is not None:
                self._scene.addItem(item)
                self._overlay_items.append(item)
                matched_item = item
        if not visible_flag:
            try:
                shape.selected = False
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed clearing hidden shape.selected: %s", exc)
            try:
                shape.highlightClear()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed clearing hidden shape highlight: %s", exc)
            if self._selected_vertex_shape is shape:
                self._set_selected_vertex(None, None)
            if self._active_shape is shape:
                self._active_shape = None
                self._active_vertex_index = None
                self._active_edge_index = None
                self._dragging_shape = False
            if getattr(self, "_adjoining_source_shape", None) is shape:
                self._clear_adjoining_source()
            if getattr(self, "_shared_boundary_shape", None) is shape:
                self._clearSharedBoundaryReshape()
            selected_changed = False
            next_selected = []
            for selected_shape in list(self.selectedShapes or []):
                if selected_shape is shape:
                    selected_changed = True
                    continue
                next_selected.append(selected_shape)
            if selected_changed:
                self.selectedShapes = next_selected
                if emit_selection:
                    try:
                        self.selectionChanged.emit(list(self.selectedShapes))
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "Failed emitting selectionChanged after hiding shape: %s",
                            exc,
                        )
        if visible_flag:
            self._refresh_overlay_geometry()
            self._notify_host_large_image_document_changed()
        else:
            # Avoid immediate geometry sync on hide; deferred repaint is safer
            # for Qt's graphics scene when visibility toggles happen rapidly.
            try:
                viewport = self.viewport()
                if viewport is not None:
                    viewport.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating tiled viewport on shape hide: %s", exc)
            self._defer_host_large_image_document_changed()

    def _scene_pos_from_event(self, event) -> QtCore.QPointF:
        pos = event.pos() if hasattr(event, "pos") else event.position().toPoint()
        return self.mapToScene(pos)

    def _scene_contains(self, point: QtCore.QPointF) -> bool:
        if self._allow_points_outside_image:
            return not self.sceneRect().isNull()
        return self.sceneRect().contains(point)

    def _close_enough(self, p1: QtCore.QPointF, p2: QtCore.QPointF) -> bool:
        return QtCore.QLineF(p1, p2).length() < (
            self.epsilon / max(self.current_scale(), 0.01)
        )

    def _nearest_shape_vertex(
        self,
        scene_pos: QtCore.QPointF,
        *,
        exclude_shape=None,
    ) -> QtCore.QPointF | None:
        return nearest_shape_vertex(
            self._shapes,
            scene_pos,
            epsilon=self.epsilon,
            scale=self.current_scale(),
            exclude_shape=exclude_shape,
        )

    def _adjoining_boundary_feature(
        self, scene_pos: QtCore.QPointF
    ) -> tuple[Shape | None, dict | None]:
        source = self._adjoining_boundary_source()
        if source is None or str(self.createMode or "").lower() != "polygon":
            return None, None
        epsilon = max(1.0, 12.0 / max(self.current_scale(), 0.01))
        feature = getattr(source, "nearest_boundary_feature", None)
        if not callable(feature):
            return source, None
        try:
            boundary = feature(scene_pos, epsilon)
        except Exception as exc:
            logger.debug("Failed computing adjoining boundary feature: %s", exc)
            boundary = None
        if not isinstance(boundary, dict):
            return source, None
        return source, boundary

    def _drawing_snap_target(self, scene_pos: QtCore.QPointF) -> QtCore.QPointF:
        mode = str(self.createMode or "").lower()
        source, boundary = self._adjoining_boundary_feature(scene_pos)
        if source is not None and boundary is not None and mode == "polygon":
            return QtCore.QPointF(boundary["point"])
        if self.current is None:
            return QtCore.QPointF(scene_pos)
        if mode not in {"polygon", "linestrip"}:
            return QtCore.QPointF(scene_pos)
        close_target = self._polygon_close_target(scene_pos)
        if close_target is not None:
            return QtCore.QPointF(close_target)
        vertex_target = self._nearest_shape_vertex(
            scene_pos, exclude_shape=self.current
        )
        if vertex_target is not None:
            return QtCore.QPointF(vertex_target)
        return QtCore.QPointF(scene_pos)

    def _sync_shared_vertex(self, shape, index, point=None):
        try:
            return self._shared_sync_vertex(shape, index, point=point)
        except Exception as exc:
            logger.debug("Failed synchronizing shared vertex %s: %s", index, exc)
            return None

    def _store_canvas_shapes_backup(self) -> None:
        host = self.window()
        canvas = getattr(host, "canvas", None)
        if canvas is not None and hasattr(canvas, "storeShapes"):
            try:
                canvas.storeShapes()
            except Exception as exc:
                logger.debug("Failed storing canvas shapes undo backup: %s", exc)

    def _update_drawing_preview(
        self,
        scene_pos: QtCore.QPointF | None = None,
        *,
        pre_snapped: bool = False,
    ) -> None:
        path = QtGui.QPainterPath()
        if self.current is None:
            self._preview_item.setPath(path)
            self._preview_vertices_item.setPath(QtGui.QPainterPath())
            self._preview_close_item.setPath(QtGui.QPainterPath())
            return
        points = list(getattr(self.current, "points", []) or [])
        if not points:
            self._preview_item.setPath(path)
            self._preview_vertices_item.setPath(QtGui.QPainterPath())
            self._preview_close_item.setPath(QtGui.QPainterPath())
            return
        mode = str(self.createMode or "").lower()
        pending_default = bool(
            mode == "polygon" and self._adjoining_default_point_pending
        )
        raw_target = (
            QtCore.QPointF(scene_pos)
            if scene_pos is not None
            else QtCore.QPointF(points[-1])
        )
        scene_target = (
            raw_target if pre_snapped else self._drawing_snap_target(raw_target)
        )
        close_target = self._polygon_close_target(scene_target)
        path.moveTo(points[0])
        if mode == "point":
            radius = 4.5
            path.addEllipse(points[0], radius, radius)
        elif mode in {"line", "rectangle", "circle"}:
            p2 = scene_target if len(points) == 1 else points[1]
            if mode == "line":
                path.lineTo(p2)
            elif mode == "rectangle":
                rect = QtCore.QRectF(points[0], p2).normalized()
                path = QtGui.QPainterPath()
                path.addRect(rect)
            else:
                dx = float(p2.x()) - float(points[0].x())
                dy = float(p2.y()) - float(points[0].y())
                radius = max(0.0, math.hypot(dx, dy))
                path = QtGui.QPainterPath()
                path.addEllipse(points[0], radius, radius)
        elif mode == "oriented_rectangle":
            if len(points) == 1:
                path.lineTo(scene_target)
            elif len(points) == 2:
                corners = oriented_rect_from_three_points(
                    points[0], points[1], scene_target
                )
                if corners is not None:
                    path = QtGui.QPainterPath(QtCore.QPointF(*corners[0]))
                    for cx, cy in corners[1:]:
                        path.lineTo(QtCore.QPointF(cx, cy))
                    path.closeSubpath()
                else:
                    path.lineTo(points[1])
            else:
                for point in points[1:]:
                    path.lineTo(point)
                path.closeSubpath()
        elif mode == "circle_3p":
            if len(points) == 1:
                path.lineTo(scene_target)
            elif len(points) == 2:
                circle = circle_from_three_points(points[0], points[1], scene_target)
                if circle is not None:
                    (cx, cy), (ex, ey) = circle
                    radius = math.hypot(ex - cx, ey - cy)
                    path = QtGui.QPainterPath()
                    path.addEllipse(QtCore.QPointF(cx, cy), radius, radius)
                else:
                    path.lineTo(points[1])
                    path.lineTo(scene_target)
            else:
                dx = float(points[1].x()) - float(points[0].x())
                dy = float(points[1].y()) - float(points[0].y())
                path.addEllipse(points[0], math.hypot(dx, dy), math.hypot(dx, dy))
        elif mode == "linestrip":
            for point in points[1:]:
                path.lineTo(point)
            path.lineTo(scene_target)
        else:
            for point in points[1:]:
                path.lineTo(point)
            if not pending_default:
                path.lineTo(scene_target)
        scale = max(self.current_scale(), 0.01)
        base_color = getattr(self.current, "line_color", None)
        if isinstance(base_color, QtGui.QColor):
            preview_color = QtGui.QColor(base_color)
        else:
            preview_color = QtGui.QColor(0, 255, 255, 235)
        preview_color.setAlpha(max(200, int(preview_color.alpha())))
        pen = QtGui.QPen(preview_color)
        pen.setWidthF(float(max(1, int(round(2.0 / scale)))))
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        preview_brush = QtGui.QBrush(QtCore.Qt.NoBrush)
        if mode == "polygon" and bool(getattr(self.current, "fill", False)):
            fill_color = getattr(self.current, "fill_color", None)
            if isinstance(fill_color, QtGui.QColor):
                fill = QtGui.QColor(fill_color)
            else:
                fill = QtGui.QColor(preview_color)
            fill.setAlpha(max(50, min(165, int(fill.alpha()))))
            preview_brush = QtGui.QBrush(fill)
            if not close_target and len(points) >= 2:
                fill_path = QtGui.QPainterPath(points[0])
                for point in points[1:]:
                    fill_path.lineTo(point)
                fill_path.lineTo(scene_target)
                fill_path.closeSubpath()
                path = fill_path
        self._preview_item.setPen(pen)
        self._preview_item.setBrush(preview_brush)
        self._preview_item.setPath(path)
        vertex_path = QtGui.QPainterPath()
        point_size = float(getattr(self.current, "point_size", Shape.point_size))
        vertex_radius = max(1.5, point_size / (2.0 * scale))
        for point in points:
            vertex_path.addEllipse(point, vertex_radius, vertex_radius)
        if (
            mode in {"polygon", "linestrip"}
            and scene_pos is not None
            and not pending_default
        ):
            vertex_path.addEllipse(
                scene_target, vertex_radius * 0.75, vertex_radius * 0.75
            )
        vertex_pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 245))
        vertex_pen.setWidthF(float(max(1, int(round(1.2 / scale)))))
        self._preview_vertices_item.setPen(vertex_pen)
        self._preview_vertices_item.setBrush(QtGui.QBrush(preview_color))
        self._preview_vertices_item.setPath(vertex_path)
        close_path = QtGui.QPainterPath()
        if close_target is not None and points:
            close_radius = vertex_radius * 1.9
            close_path.addEllipse(points[0], close_radius, close_radius)
            close_pen = QtGui.QPen(QtGui.QColor(255, 215, 0, 245))
            close_pen.setWidthF(float(max(1, int(round(2.0 / scale)))))
            self._preview_close_item.setPen(close_pen)
            self._preview_close_item.setBrush(QtGui.QBrush(QtCore.Qt.NoBrush))
        self._preview_close_item.setPath(close_path)

    def _polygon_close_target(
        self, scene_pos: QtCore.QPointF | None
    ) -> QtCore.QPointF | None:
        if self.current is None:
            return None
        if str(self.createMode or "").lower() != "polygon":
            return None
        points = list(getattr(self.current, "points", []) or [])
        if (
            len(points) < 3
            or Shape._distinct_point_count(points) < 3
            or scene_pos is None
        ):
            return None
        first_point = QtCore.QPointF(points[0])
        if self._close_enough(scene_pos, first_point):
            return first_point
        return None

    def finalise(self) -> None:
        if self.current is None:
            return
        if not self._supports_create_mode(self.createMode):
            return
        mode = str(self.createMode or "").lower()
        if mode == "polygon":
            if self._adjoining_default_point_pending and self.current.points:
                self.current.popPoint()
                self._adjoining_default_point_pending = False
            if (
                len(self.current.points) < 3
                or Shape._distinct_point_count(self.current.points) < 3
            ):
                return
            self.current.close()
        elif mode in {"line", "rectangle", "circle"}:
            if len(self.current.points) < 2:
                return
            if mode == "rectangle":
                self.current.close()
        elif mode == "oriented_rectangle":
            if len(self.current.points) != 4:
                return
            self.current.shape_type = "oriented_rectangle"
            self.current.close()
        elif mode == "circle_3p":
            if len(self.current.points) < 2:
                return
            self.current.shape_type = "circle"
            self.current.close()
        elif mode == "linestrip":
            if len(self.current.points) < 2:
                return
            self.current.setOpen()
        elif mode == "point":
            if len(self.current.points) < 1:
                return
        self._shapes.append(self.current)
        self._store_canvas_shapes_backup()
        finished = self.current
        self.current = None
        self._adjoining_default_point_pending = False
        self._clear_adjoining_source()
        self._preview_item.setPath(QtGui.QPainterPath())
        self._preview_vertices_item.setPath(QtGui.QPainterPath())
        self._preview_close_item.setPath(QtGui.QPainterPath())
        self.drawingPolygon.emit(False)
        self.set_shapes(self._shapes)
        self._apply_selection([finished], emit_signal=True)
        self.newShape.emit()

    def setLastLabel(self, text, flags):
        if not text or not self._shapes:
            return []
        self._shapes[-1].label = text
        self._shapes[-1].flags = flags
        self.set_shapes(self._shapes)
        return [self._shapes[-1]]

    def undoLastLine(self):
        self._clearSharedBoundaryReshape()
        if self.current is not None:
            self.current = None
            self._adjoining_default_point_pending = False
            self._clear_adjoining_source()
            self._preview_item.setPath(QtGui.QPainterPath())
            self._preview_vertices_item.setPath(QtGui.QPainterPath())
            self._preview_close_item.setPath(QtGui.QPainterPath())
            self.drawingPolygon.emit(False)
            return
        if not self._shapes:
            return
        if hasattr(self._shapes[-1], "is_locked") and self._shapes[-1].is_locked():
            return
        self._shapes.pop()
        self.set_shapes(self._shapes)

    def undoLastPoint(self):
        self._clearSharedBoundaryReshape()
        if self.current is None:
            return
        if self._adjoining_default_point_pending and len(self.current.points) >= 3:
            self.current.popPoint()
            self._adjoining_default_point_pending = False
            self._update_drawing_preview(self.current.points[-1])
            return
        if getattr(self.current, "points", None):
            self.current.popPoint()
        if not getattr(self.current, "points", None):
            self.current = None
            self._adjoining_default_point_pending = False
            self._clear_adjoining_source()
            self._preview_item.setPath(QtGui.QPainterPath())
            self._preview_vertices_item.setPath(QtGui.QPainterPath())
            self._preview_close_item.setPath(QtGui.QPainterPath())
            self.drawingPolygon.emit(False)
            return
        self._update_drawing_preview(self.current.points[-1])

    def _show_context_menu(self, global_pos) -> bool:
        host = getattr(self, "_host_window", None)
        if host is not None:
            canvas = getattr(host, "canvas", None)
            builder = getattr(canvas, "_build_context_menu", None)
            if callable(builder):
                try:
                    menu = builder(host)
                except Exception as exc:
                    logger.debug("Failed building tiled view context menu: %s", exc)
                    return False
                if menu is None:
                    return False
                exec_fn = getattr(menu, "exec_", None) or getattr(menu, "exec", None)
                if callable(exec_fn):
                    exec_fn(global_pos)
                return True
        seen = set()
        queue = [self, self.parentWidget(), self.parent(), self.window()]
        while queue:
            candidate = queue.pop(0)
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            canvas = getattr(candidate, "canvas", None)
            builder = getattr(canvas, "_build_context_menu", None)
            if callable(builder):
                try:
                    menu = builder(candidate)
                except Exception as exc:
                    logger.debug(
                        "Failed building tiled view context menu via ancestor: %s", exc
                    )
                    return False
                if menu is None:
                    return False
                exec_fn = getattr(menu, "exec_", None) or getattr(menu, "exec", None)
                if callable(exec_fn):
                    exec_fn(global_pos)
                return True
            queue.append(getattr(candidate, "parentWidget", lambda: None)())
            queue.append(getattr(candidate, "parent", lambda: None)())
        return False

    def set_selected_shapes(self, shapes) -> None:
        incoming_ids = {id(shape) for shape in list(shapes or [])}
        current_ids = {id(shape) for shape in (self.selectedShapes or [])}
        if incoming_ids == current_ids:
            return
        self._apply_selection(shapes, emit_signal=False)

    @staticmethod
    def _is_editable_shape(shape) -> bool:
        return is_editable_shape(shape)

    @staticmethod
    def _is_selectable_shape(shape) -> bool:
        return is_selectable_shape(shape)

    def _shape_hit_test(self, scene_pos: QtCore.QPointF):
        return hit_test_shapes(
            self._shapes,
            scene_pos,
            content_size=self._content_size,
            scale=self.current_scale(),
        )

    def _clamp_scene_point(self, point: QtCore.QPointF) -> QtCore.QPointF:
        return clamp_scene_point(
            point,
            self.sceneRect(),
            allow_outside=bool(self._allow_points_outside_image),
        )

    def _bounded_move_selected_shapes(self, delta: QtCore.QPointF) -> bool:
        movable = [
            s
            for s in list(self.selectedShapes or [])
            if not (hasattr(s, "is_locked") and s.is_locked())
        ]
        if not movable:
            return False
        bounded = clamp_move_delta_to_scene(
            movable,
            delta,
            self.sceneRect(),
            allow_outside=bool(self._allow_points_outside_image),
        )
        if bounded is None:
            return False
        return self._shared_move_selected_shapes(movable, bounded)

    def _pair_item_at_view_pos(self, pos) -> _LandmarkPairItem | None:
        query = self.mapToScene(pos)
        threshold = max(6.0, 10.0 / max(self.current_scale(), 0.01))
        best_item = None
        best_distance = None
        for item in self._pair_items:
            if not isinstance(item, _LandmarkPairItem):
                continue
            line = item.line()
            length = line.length()
            if length <= 1e-9:
                closest = line.p1()
            else:
                dx = line.dx()
                dy = line.dy()
                t = (
                    ((query.x() - line.x1()) * dx) + ((query.y() - line.y1()) * dy)
                ) / (length * length)
                t = max(0.0, min(1.0, t))
                closest = QtCore.QPointF(line.x1() + (dx * t), line.y1() + (dy * t))
            distance = QtCore.QLineF(query, closest).length()
            if distance > threshold:
                continue
            if best_distance is None or distance < best_distance:
                best_item = item
                best_distance = distance
        return best_item

    @staticmethod
    def _collect_visible_landmark_pairs(
        shapes,
    ) -> list[tuple[str, QtCore.QPointF, QtCore.QPointF]]:
        overlay_points: dict[str, QtCore.QPointF] = {}
        image_points: dict[str, QtCore.QPointF] = {}
        pair_visible: dict[str, bool] = {}
        for shape in list(shapes or []):
            if str(getattr(shape, "shape_type", "") or "").lower() != "point":
                continue
            points = getattr(shape, "points", None) or []
            if not points:
                continue
            other = getattr(shape, "other_data", None)
            if not isinstance(other, dict):
                continue
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if not pair_id:
                continue
            shape_vis = bool(getattr(shape, "visible", True)) and bool(
                other.get("overlay_visible", True)
            )
            pt = QtCore.QPointF(float(points[0].x()), float(points[0].y()))
            if "overlay_id" in other:
                overlay_points[pair_id] = pt
                pair_visible[pair_id] = shape_vis and bool(
                    other.get("overlay_landmarks_visible", True)
                )
            elif shape_vis:
                image_points[pair_id] = pt
        pairs: list[tuple[str, QtCore.QPointF, QtCore.QPointF]] = []
        for pair_id, src in overlay_points.items():
            dst = image_points.get(pair_id)
            if dst is None or not bool(pair_visible.get(pair_id, True)):
                continue
            pairs.append((pair_id, src, dst))
        return pairs

    def _make_pair_overlay_items(self, shapes) -> list[QtWidgets.QGraphicsItem]:
        items = []
        for pair_id, src, dst in self._collect_visible_landmark_pairs(shapes):
            line_item = _LandmarkPairItem(pair_id, src.x(), src.y(), dst.x(), dst.y())
            line_item.set_selected(pair_id == self._selected_overlay_landmark_pair_id)
            items.append(line_item)
        return items

    def _make_pair_endpoint_items(self, shapes) -> list[QtWidgets.QGraphicsItem]:
        items = []
        for pair_id, src, dst in self._collect_visible_landmark_pairs(shapes):
            for point in (src, dst):
                endpoint_item = _LandmarkPairEndpointItem(pair_id, point)
                endpoint_item.set_selected(
                    pair_id == self._selected_overlay_landmark_pair_id
                )
                items.append(endpoint_item)
        return items

    def _make_overlay_item(self, shape):
        other = dict(getattr(shape, "other_data", {}) or {})
        if not getattr(shape, "visible", True) or not bool(
            other.get("overlay_visible", True)
        ):
            return None
        if not getattr(shape, "points", []):
            return None
        item = _ShapeGraphicsItem(
            shape,
            content_size=self._content_size,
            current_scale=self.current_scale(),
        )
        item.setOpacity(max(0.0, min(1.0, float(other.get("overlay_opacity", 1.0)))))
        item.setZValue(100.0 + float(other.get("overlay_z_order", 0)))
        return item

    def selectAllVisibleShapes(self) -> list[Shape]:
        visible = [s for s in list(self._shapes or []) if self._is_selectable_shape(s)]
        self._apply_selection(visible, emit_signal=True)
        return visible

    def selectNeighborShape(self, direction: str) -> Shape | None:
        current = self.selectedShapes[0] if self.selectedShapes else None
        neighbor = find_neighbor_shape(
            list(self._shapes or []),
            current,
            direction,
            is_visible=self._is_selectable_shape,
        )
        if neighbor is not None:
            self._apply_selection([neighbor], emit_signal=True)
        return neighbor

    def _handle_shared_boundary_press(self, scene_pos: QtCore.QPointF) -> None:
        shape, vertex_index, hit_kind = self._shape_hit_test(scene_pos)
        if (
            shape is not None
            and hit_kind == "edge"
            and self._shared_boundary_shape is not None
            and shape is self._shared_boundary_shape
        ):
            registry = getattr(self, "_shared_topology_registry", None)
            edge_id = None
            try:
                edge_id = shape.shared_edge_id(int(vertex_index))
            except Exception as exc:
                logger.debug(
                    "Failed reading shared_edge_id at %s during press: %s",
                    vertex_index,
                    exc,
                )
                edge_id = None
            if (
                edge_id
                and isinstance(registry, SharedTopologyRegistry)
                and len(registry.edge_occurrences(edge_id)) >= 2
            ):
                self._shared_boundary_shape = shape
                self._shared_boundary_edge_index = int(vertex_index)
                self._dragging_shared_boundary = True
                self._shared_boundary_last_pos = QtCore.QPointF(scene_pos)
                self._shape_moved_during_drag = False
                self.overrideCursor(CURSOR_MOVE)

    def _handle_drawing_mouse_press(self, event, scene_pos: QtCore.QPointF) -> None:
        if not self._supports_create_mode(self.createMode) or not self._scene_contains(
            scene_pos
        ):
            return
        mode = str(self.createMode or "").lower()
        clamped_scene_pos = self._clamp_scene_point(scene_pos)
        adjoining_source, adjoining_feature = self._adjoining_boundary_feature(
            clamped_scene_pos
        )
        snapped_scene_pos = self._drawing_snap_target(clamped_scene_pos)
        if self.current is None:
            shape_type_for_new = "circle" if mode == "circle_3p" else mode
            self.current = Shape(shape_type=shape_type_for_new)
            self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
            if mode == "point":
                self.finalise()
            else:
                self.drawingPolygon.emit(True)
                self._update_drawing_preview(snapped_scene_pos)
            return
        if mode == "polygon":
            if self._polygon_close_target(snapped_scene_pos) is not None:
                self.finalise()
            else:
                if self._adjoining_default_point_pending and self.current.points:
                    self.current.points[-1] = QtCore.QPointF(snapped_scene_pos)
                    current_index = len(self.current.points) - 1
                    self._adjoining_default_point_pending = False
                else:
                    if self.current.points and (
                        snapped_scene_pos == self.current.points[-1]
                        or (
                            len(self.current.points) < 3
                            and snapped_scene_pos == self.current.points[0]
                        )
                    ):
                        return
                    before_count = len(self.current.points)
                    self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
                    if len(self.current.points) <= before_count:
                        return
                    current_index = len(self.current.points) - 1
                if adjoining_feature is not None and adjoining_source is not None:
                    self._shared_link_adjoining_point(
                        self.current,
                        current_index,
                        snapped_scene_pos,
                        adjoining_source,
                        adjoining_feature,
                    )
                self._update_drawing_preview(snapped_scene_pos)
        elif mode == "linestrip":
            self._adjoining_default_point_pending = False
            self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
            self._update_drawing_preview(snapped_scene_pos)
            if event.modifiers() & QtCore.Qt.ControlModifier:
                self.finalise()
        elif mode in {"line", "rectangle", "circle"}:
            self._adjoining_default_point_pending = False
            if len(self.current.points) == 1:
                self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
            else:
                self.current.points[1] = QtCore.QPointF(snapped_scene_pos)
            self.finalise()
        elif mode == "oriented_rectangle":
            self._adjoining_default_point_pending = False
            if len(self.current.points) == 1:
                if (
                    QtCore.QLineF(self.current.points[0], snapped_scene_pos).length()
                    > 1e-3
                ):
                    self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
                    self._update_drawing_preview(snapped_scene_pos)
            elif len(self.current.points) == 2:
                corners = oriented_rect_from_three_points(
                    self.current.points[0],
                    self.current.points[1],
                    snapped_scene_pos,
                )
                if corners is not None:
                    qcorners = [QtCore.QPointF(cx, cy) for cx, cy in corners]
                    scene_rect = self.sceneRect()
                    if not self._allow_points_outside_image and not scene_rect.isNull():
                        if not all(scene_rect.contains(pt) for pt in qcorners):
                            return
                    self.current.points = qcorners
                    self.current.point_labels = [1] * len(self.current.points)
                    self.finalise()
        elif mode == "circle_3p":
            self._adjoining_default_point_pending = False
            if len(self.current.points) == 1:
                if (
                    QtCore.QLineF(self.current.points[0], snapped_scene_pos).length()
                    > 1e-3
                ):
                    self.current.addPoint(QtCore.QPointF(snapped_scene_pos))
                    self._update_drawing_preview(snapped_scene_pos)
            elif len(self.current.points) == 2:
                circle = circle_from_three_points(
                    self.current.points[0],
                    self.current.points[1],
                    snapped_scene_pos,
                )
                if circle is not None:
                    (cx, cy), (ex, ey) = circle
                    self.current.shape_type = "circle"
                    self.current.points = [
                        QtCore.QPointF(cx, cy),
                        QtCore.QPointF(ex, ey),
                    ]
                    self.current.point_labels = [1, 1]
                    self.finalise()

    def _handle_editing_left_press(self, event, scene_pos: QtCore.QPointF) -> bool:
        shape, vertex_index, hit_kind = self._shape_hit_test(scene_pos)
        if shape is not None:
            if hit_kind == "edge" and bool(
                getattr(shape, "canAddPoint", lambda: False)()
            ):
                insert_index = int(vertex_index)
                target_point = self._clamp_scene_point(scene_pos)
                inserted = self._shared_insert_vertex_on_edge(
                    shape,
                    insert_index,
                    QtCore.QPointF(target_point),
                )
                if not inserted and (
                    str(getattr(shape, "shape_type", "") or "").lower() != "polygon"
                ):
                    insert_fn = getattr(shape, "insertPoint", None)
                    before_len = len(getattr(shape, "points", []) or [])
                    if callable(insert_fn):
                        insert_fn(insert_index, QtCore.QPointF(target_point))
                        inserted = len(getattr(shape, "points", []) or []) > before_len
                if not inserted:
                    return True
                try:
                    shape.highlightVertex(insert_index, shape.MOVE_VERTEX)
                except (
                    AttributeError,
                    IndexError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    logger.debug(
                        "Failed highlighting inserted vertex %s: %s",
                        insert_index,
                        exc,
                    )
                self._active_shape = shape
                self._active_vertex_index = insert_index
                self._set_selected_vertex(shape, insert_index)
                self._dragging_shape = True
                self._shape_moved_during_drag = True
                self._last_scene_pos = QtCore.QPointF(target_point)
                self._apply_selection([shape], emit_signal=True)
                self._refresh_overlay_geometry()
                return True
            multi = bool(
                event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
            )
            current = list(self.selectedShapes or [])
            current_ids = {id(item) for item in current}
            deselected = False
            if multi:
                if id(shape) in current_ids:
                    selected = [item for item in current if id(item) != id(shape)]
                    deselected = True
                else:
                    selected = current + [shape]
            elif hit_kind == "shape" and len(current) > 1 and id(shape) in current_ids:
                # Keep multi-selection intact when clicking inside one of the selected shapes to drag.
                selected = current
            else:
                selected = [shape]
            is_locked_hit = hit_kind == "locked_shape" or (
                hasattr(shape, "is_locked") and shape.is_locked()
            )
            if deselected:
                self._active_shape = None
                self._active_vertex_index = None
                self._active_edge_index = None
                self._dragging_shape = False
                self._shape_moved_during_drag = False
                self._last_scene_pos = None
                self._set_selected_vertex(None, None)
                try:
                    shape.highlightClear()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed clearing highlight on deselect: %s", exc)
                self._apply_selection(selected, emit_signal=True)
                return True
            self._active_shape = shape
            self._active_vertex_index = (
                vertex_index if (hit_kind == "vertex" and not is_locked_hit) else None
            )
            self._active_edge_index = (
                int(vertex_index)
                if (hit_kind == "edge" and not is_locked_hit)
                else None
            )
            if hit_kind == "vertex" and not is_locked_hit:
                self._set_selected_vertex(shape, int(vertex_index))
            else:
                self._set_selected_vertex(None, None)
            self._dragging_shape = not is_locked_hit
            self._shape_moved_during_drag = False
            self._last_scene_pos = QtCore.QPointF(scene_pos)
            try:
                if self._active_vertex_index is not None:
                    shape.highlightVertex(self._active_vertex_index, shape.MOVE_VERTEX)
                else:
                    shape.highlightClear()
            except (
                AttributeError,
                IndexError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.debug("Failed updating shape vertex highlight on press: %s", exc)
            self._apply_selection(selected, emit_signal=True)
            return True
        label_value = self.label_value_at(scene_pos)
        if label_value is not None and int(label_value) > 0:
            self.set_selected_label_value(label_value)
            self._update_label_hover_status(scene_pos)
        self._set_selected_vertex(None, None)
        self._active_edge_index = None
        self._apply_selection([], emit_signal=True)
        return False

    def _handle_editing_right_press(self, scene_pos: QtCore.QPointF) -> None:
        shape, vertex_index, hit_kind = self._shape_hit_test(scene_pos)
        if shape is not None:
            self._active_shape = shape
            self._active_vertex_index = (
                int(vertex_index) if hit_kind == "vertex" else None
            )
            self._active_edge_index = int(vertex_index) if hit_kind == "edge" else None
        else:
            self._active_shape = None
            self._active_vertex_index = None
            self._active_edge_index = None

    def _handle_drawing_mouse_move(self, scene_pos: QtCore.QPointF) -> None:
        mode = str(self.createMode or "").lower()
        snapped_scene_pos = self._drawing_snap_target(
            self._clamp_scene_point(scene_pos)
        )
        if (
            mode == "polygon"
            and self._adjoining_default_point_pending
            and self.current is not None
            and self.current.points
        ):
            self.current.points[-1] = QtCore.QPointF(snapped_scene_pos)
        if mode == "polygon":
            close_target = self._polygon_close_target(snapped_scene_pos)
            vertex_target = self._nearest_shape_vertex(
                snapped_scene_pos, exclude_shape=self.current
            )
            self.overrideCursor(
                CURSOR_POINT if close_target is not None else CURSOR_DRAW
            )
            if close_target is not None:
                self._set_hover_feedback(
                    self.tr("Click to close polygon"),
                    status=self.tr("Close polygon"),
                )
            elif vertex_target is not None:
                self.overrideCursor(CURSOR_POINT)
                self._set_hover_feedback(
                    self.tr("Click to create point"),
                    status=self.tr("Snap to shared vertex"),
                )
            else:
                self._set_hover_feedback(
                    self.tr("Click to create point"),
                    status=self.tr("Add polygon point"),
                )
        else:
            self.overrideCursor(CURSOR_DRAW)
            self._set_hover_feedback(self.tr("Click to create point"))
        if self.current is not None:
            self._update_drawing_preview(snapped_scene_pos, pre_snapped=True)

    def _handle_dragging_shape_mouse_move(
        self, event, scene_pos: QtCore.QPointF
    ) -> bool:
        delta = QtCore.QPointF(
            float(scene_pos.x()) - float(self._last_scene_pos.x()),
            float(scene_pos.y()) - float(self._last_scene_pos.y()),
        )
        moved = False
        if self._active_vertex_index is not None:
            if (
                hasattr(self._active_shape, "is_locked")
                and self._active_shape.is_locked()
            ):
                return True
            self.overrideCursor(CURSOR_POINT)
            old_point = QtCore.QPointF(
                self._active_shape.points[self._active_vertex_index]
            )
            target = self._clamp_scene_point(old_point + delta)
            if (
                str(getattr(self._active_shape, "shape_type", "") or "").lower()
                == "oriented_rectangle"
                and len(self._active_shape.points) == 4
            ):
                rotate_obb = bool(event.modifiers() & QtCore.Qt.ShiftModifier)
                updated_pts = (
                    rotate_oriented_rect_by_vertex(
                        self._active_shape.points,
                        self._active_vertex_index,
                        target,
                    )
                    if rotate_obb
                    else move_oriented_rect_vertex(
                        self._active_shape.points,
                        self._active_vertex_index,
                        target,
                    )
                )
                updated_qpts = [QtCore.QPointF(px, py) for px, py in updated_pts]
                scene_rect = self.sceneRect()
                in_bounds = (
                    self._allow_points_outside_image
                    or scene_rect.isNull()
                    or all(scene_rect.contains(pt) for pt in updated_qpts)
                )
                if in_bounds and any(
                    abs(float(a.x()) - float(b.x())) > 1e-8
                    or abs(float(a.y()) - float(b.y())) > 1e-8
                    for a, b in zip(self._active_shape.points, updated_qpts)
                ):
                    self._active_shape.points = updated_qpts
                    moved = True
            else:
                bounded = target - old_point
                if abs(bounded.x()) > 1e-8 or abs(bounded.y()) > 1e-8:
                    self._active_shape.moveVertexBy(self._active_vertex_index, bounded)
                    self._sync_shared_vertex(
                        self._active_shape,
                        self._active_vertex_index,
                        self._active_shape.points[self._active_vertex_index],
                    )
                    moved = True
        else:
            self.overrideCursor(CURSOR_MOVE)
            moved = self._bounded_move_selected_shapes(delta)
        if moved:
            self._shape_moved_during_drag = True
            self._last_scene_pos = QtCore.QPointF(scene_pos)
            self._refresh_overlay_geometry()
            return True
        return False

    def _handle_editing_shape_hover(self, scene_pos: QtCore.QPointF) -> None:
        shape, _vertex_index, hit_kind = self._shape_hit_test(scene_pos)
        if shape is not None:
            label = str(getattr(shape, "label", "") or "")
            if hit_kind == "locked_shape":
                self.overrideCursor(CURSOR_DEFAULT)
                status_label = f"{label} [Locked]" if label else "[Locked]"
                self._set_hover_feedback(
                    self.tr("Shape '%s' is locked (Ctrl+Shift+L to unlock)") % label
                    if label
                    else self.tr("Shape is locked (Ctrl+Shift+L to unlock)"),
                    status=f"{status_label},{self._scene_xy_text(scene_pos)}",
                )
            elif hit_kind == "vertex":
                self.overrideCursor(CURSOR_POINT)
                if (
                    str(getattr(shape, "shape_type", "") or "").lower()
                    == "oriented_rectangle"
                ):
                    tip = (
                        self.tr("Drag corner to resize (Shift+Drag to rotate) '%s'")
                        % label
                        if label
                        else self.tr("Drag corner to resize (Shift+Drag to rotate)")
                    )
                else:
                    tip = self.tr("Click & drag to move point")
                self._set_hover_feedback(
                    tip,
                    status=(
                        f"{label},{self._scene_xy_text(scene_pos)}"
                        if label
                        else self._scene_xy_text(scene_pos)
                    ),
                )
            elif hit_kind == "edge":
                self.overrideCursor(CURSOR_POINT)
                self._set_hover_feedback(
                    self.tr("Click to create point"),
                    status=(
                        f"{label},{self._scene_xy_text(scene_pos)}"
                        if label
                        else self._scene_xy_text(scene_pos)
                    ),
                )
            else:
                self.overrideCursor(CURSOR_GRAB)
                self._set_hover_feedback(
                    self.tr("Click & drag to move shape '%s'") % label
                    if label
                    else self.tr("Click & drag to move shape"),
                    status=(
                        f"{label},{self._scene_xy_text(scene_pos)}"
                        if label
                        else self._scene_xy_text(scene_pos)
                    ),
                )
        else:
            self.restoreCursor()
            self._set_hover_feedback(
                self.tr("Image"),
                status=self._scene_xy_text(scene_pos),
            )


__all__ = [
    "CURSOR_DEFAULT",
    "CURSOR_DRAW",
    "CURSOR_GRAB",
    "CURSOR_MOVE",
    "CURSOR_POINT",
    "TiledPolygonInteractionMixin",
]
