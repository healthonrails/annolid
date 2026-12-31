"""Mouse, keyboard, wheel, vertex, and shared-topology interaction mixin for Canvas."""

from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtWidgets

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    set_keypoint_visibility_on_shape_object,
)
from annolid.annotation.polygon_constraints import DEFAULT_POLYGON_CLEARANCE_PX
from annolid.gui.qt_compat import event_pos_f, event_pos_i
from annolid.gui.shape import MultipoinstShape, Shape
from annolid.gui.shape_geometry import (
    circle_from_three_points,
    clamp_point_to_bounds,
    intersect_segment_with_bounds,
    move_oriented_rect_vertex,
    oriented_rect_from_three_points,
    rotate_oriented_rect_by_vertex,
    shape_bounds,
)
from annolid.gui.shared_vertices import SharedTopologyRegistry
from annolid.utils.annotation_compat import utils as _default_utils
from annolid.utils.logger import logger

__all__ = [
    "CURSOR_DEFAULT",
    "CURSOR_DRAW",
    "CURSOR_GRAB",
    "CURSOR_MOVE",
    "CURSOR_POINT",
    "CanvasInteractionMixin",
    "MOVE_SPEED",
]

CURSOR_DEFAULT = QtCore.Qt.ArrowCursor
CURSOR_POINT = QtCore.Qt.PointingHandCursor
CURSOR_DRAW = QtCore.Qt.CrossCursor
CURSOR_MOVE = QtCore.Qt.ClosedHandCursor
CURSOR_GRAB = QtCore.Qt.OpenHandCursor

MOVE_SPEED = 5.0


class CanvasInteractionMixin:
    """Mouse/wheel/keyboard events, vertex edits, bounds clamping, and shared-boundary tools."""

    @staticmethod
    def _mark_vlm_draft_shapes_manually_verified(shapes) -> int:
        """Clear draft review flags & confidence when a user manually moves VLM keypoints."""
        if not shapes:
            return 0
        from annolid.services.vlm_keypoint_draft import mark_shape_manually_verified

        updated = 0
        seen: set[int] = set()
        for shape in shapes:
            if shape is None or id(shape) in seen:
                continue
            seen.add(id(shape))
            if mark_shape_manually_verified(shape):
                updated += 1
        return updated

    def _canvas_utils_module(self):
        return _default_utils

    # ------------------------------------------------------------------
    # Shared polygon topology & vertex separation helpers
    # ------------------------------------------------------------------
    def _selected_polygon_source(self):
        for shape in self.selectedShapes or []:
            if (
                str(getattr(shape, "shape_type", "") or "").lower() == "polygon"
                and len(getattr(shape, "points", []) or []) >= 2
            ):
                return shape
        return None

    def _adjoining_boundary_source(self):
        if not self._allow_shared_polygon_topology:
            return None
        source = getattr(self, "_adjoining_source_shape", None)
        if source is not None and any(s is source for s in (self.shapes or [])):
            return source
        return self._selected_polygon_source()

    def _shared_boundary_source(self):
        if not self._allow_shared_polygon_topology:
            return None, None
        shape = self.hShape if self.hEdge is not None else None
        edge_index = self.hEdge if self.hEdge is not None else None
        if shape is None or edge_index is None or shape.is_locked():
            return None, None
        if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
            return None, None
        try:
            edge_id = shape.shared_edge_id(int(edge_index))
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            logger.debug("Failed reading shared_edge_id on shape: %s", exc)
            edge_id = None
        if not edge_id:
            return None, None
        try:
            registry = getattr(self, "_shared_topology_registry", None)
            if isinstance(registry, SharedTopologyRegistry):
                if len(registry.edge_occurrences(edge_id)) < 2:
                    return None, None
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            logger.debug("Failed querying shared topology edge occurrences: %s", exc)
            return None, None
        return shape, int(edge_index)

    def _clear_adjoining_source(self):
        self._adjoining_source_shape = None

    @staticmethod
    def _detach_canvas_polygon_topology(shape) -> None:
        if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
            return
        point_count = len(getattr(shape, "points", []) or [])
        shape.shared_vertex_ids = [""] * point_count
        shape.shared_edge_ids = [""] * point_count

    def _shared_finalize_topology_edit(self):
        if not getattr(self, "_allow_shared_polygon_topology", False):
            self._shared_topology_registry = SharedTopologyRegistry.from_shapes([])
            return self._shared_topology_registry
        return super()._shared_finalize_topology_edit()

    def _separate_canvas_polygon_vertices(self, shape) -> bool:
        """Move exact cross-polygon vertex matches by a sub-pixel clearance."""
        if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
            return False
        points = list(getattr(shape, "points", []) or [])
        if not points:
            return False

        occupied: list[tuple[float, float]] = []
        for existing in self.shapes or []:
            if str(getattr(existing, "shape_type", "") or "").lower() != "polygon":
                continue
            occupied.extend(
                (float(point.x()), float(point.y()))
                for point in (getattr(existing, "points", []) or [])
            )

        clearance = float(DEFAULT_POLYGON_CLEARANCE_PX)
        equality_tolerance = 1e-9
        has_pixmap = self.pixmap is not None and not self.pixmap.isNull()
        pixmap_width = int(self.pixmap.width()) if has_pixmap else 0
        pixmap_height = int(self.pixmap.height()) if has_pixmap else 0

        def _is_available(x: float, y: float) -> bool:
            if not self._allow_points_outside_image:
                if pixmap_width > 0 and not (0.0 <= x <= float(pixmap_width - 1)):
                    return False
                if pixmap_height > 0 and not (0.0 <= y <= float(pixmap_height - 1)):
                    return False
            return all(
                abs(x - other_x) > equality_tolerance
                or abs(y - other_y) > equality_tolerance
                for other_x, other_y in occupied
            )

        changed = False
        offsets = (
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
        )
        for index, point in enumerate(points):
            x, y = float(point.x()), float(point.y())
            if _is_available(x, y):
                occupied.append((x, y))
                continue
            replacement = None
            for radius in range(1, 65):
                for dx, dy in offsets:
                    candidate_x = x + dx * clearance * radius
                    candidate_y = y + dy * clearance * radius
                    if _is_available(candidate_x, candidate_y):
                        replacement = (candidate_x, candidate_y)
                        break
                if replacement is not None:
                    break
            if replacement is None:
                logger.warning(
                    "Could not separate Canvas polygon vertex %s at (%s, %s).",
                    index,
                    x,
                    y,
                )
                occupied.append((x, y))
                continue
            shape.points[index] = QtCore.QPointF(*replacement)
            occupied.append(replacement)
            changed = True

        self._detach_canvas_polygon_topology(shape)
        return changed

    def _sync_shared_vertex(self, shape, index, point=None):
        if not self._allow_shared_polygon_topology:
            return None
        try:
            return self._shared_sync_vertex(shape, index, point=point)
        except Exception:
            logger.debug("Failed to synchronize shared vertex.", exc_info=True)
            return None

    def _snap_to_adjoining_boundary(self, pos):
        if not self._allow_shared_polygon_topology:
            return QtCore.QPointF(pos), None
        source = self._adjoining_boundary_source()
        if source is None or str(self.createMode or "").lower() != "polygon":
            return QtCore.QPointF(pos), None
        epsilon = max(1.0, float(self.epsilon) / max(self.scale, 1e-6))
        feature = getattr(source, "nearest_boundary_feature", None)
        if callable(feature):
            try:
                boundary = feature(QtCore.QPointF(pos), epsilon)
            except Exception:
                logger.debug(
                    "Failed computing nearest adjoining boundary feature.",
                    exc_info=True,
                )
                boundary = None
            if boundary is not None:
                return QtCore.QPointF(boundary["point"]), boundary
        return QtCore.QPointF(pos), None

    def _selected_shared_boundary_candidate(self):
        shape = self._selected_polygon_source()
        if shape is None or shape.is_locked():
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
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                logger.debug("Failed checking shared boundary candidate edge: %s", exc)
                continue
        return None

    def canStartAdjoiningPolygon(self) -> bool:
        if not self._allow_shared_polygon_topology:
            return False
        return self._selected_polygon_source() is not None

    def canStartSharedBoundaryReshape(self) -> bool:
        if not self._allow_shared_polygon_topology:
            return False
        if not self.editing():
            return False
        return self._selected_shared_boundary_candidate() is not None

    def startSharedBoundaryReshape(self) -> bool:
        if not self.canStartSharedBoundaryReshape():
            return False
        shape = self._selected_shared_boundary_candidate()
        if shape is None:
            return False
        self._shared_boundary_reshape_mode = True
        self._shared_boundary_shape = shape
        self._shared_boundary_edge_index = None
        self._dragging_shared_boundary = False
        self._shared_boundary_last_pos = None
        self.selectShapes([shape])
        self.overrideCursor(CURSOR_POINT)
        self.setToolTip(self.tr("Drag a highlighted shared boundary edge to reshape"))
        self.setStatusTip(self.toolTip())
        self.update()
        return True

    def _clearSharedBoundaryReshape(self) -> None:
        self._shared_boundary_reshape_mode = False
        self._shared_boundary_shape = None
        self._shared_boundary_edge_index = None
        self._dragging_shared_boundary = False
        self._shared_boundary_last_pos = None

    def _reshapeSharedBoundaryBy(self, delta) -> bool:
        if (
            self._shared_boundary_shape is None
            or self._shared_boundary_edge_index is None
            or self._shared_boundary_shape.is_locked()
        ):
            return False
        return bool(
            self._shared_reshape_boundary(
                self._shared_boundary_shape,
                int(self._shared_boundary_edge_index),
                delta,
            )
        )

    def beginAdjoiningPolygonFromSeed(self, seed_shape) -> bool:
        if not self._allow_shared_polygon_topology or seed_shape is None:
            return False
        points = list(getattr(seed_shape, "points", []) or [])
        if len(points) < 2:
            return False
        self.setEditing(False)
        self.createMode = "polygon"
        self.current = seed_shape
        self.line.points = [QtCore.QPointF(points[-1]), QtCore.QPointF(points[-1])]
        self.line.point_labels = [1, 1]
        self.setHiding()
        self.drawingPolygon.emit(True)
        self.update()
        return True

    def startAdjoiningPolygonFromSelection(self, edge_index=None) -> bool:
        _ = edge_index
        if not self._allow_shared_polygon_topology:
            return False
        source = self._selected_polygon_source()
        if source is None:
            return False
        self._adjoining_source_shape = source
        self.setEditing(False)
        self.createMode = "polygon"
        self.current = None
        self._clear_preview_line()
        self.update()
        return True

    # ------------------------------------------------------------------
    # Live drawing geometry & mouse interaction
    # ------------------------------------------------------------------
    def _shape_points_for_preview(self, pos: QtCore.QPointF) -> None:
        """Update ``self.line`` geometry for the active drawing mode."""
        is_shift_pressed = bool(
            QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier
        )
        if self.createMode in ["polygon", "linestrip"]:
            self.line.points = [self.current[-1], pos]
            self.line.point_labels = [1, 1]
        elif self.createMode in ["ai_polygon", "ai_mask"]:
            self.line.points = [self.current.points[-1], pos]
            self.line.point_labels = [
                self.current.point_labels[-1],
                0 if is_shift_pressed else 1,
            ]
        elif self.createMode == "rectangle":
            self.line.points = [self.current[0], pos]
            self.line.close()
        elif self.createMode == "oriented_rectangle":
            if len(self.current.points) == 1:
                self.line.shape_type = "line"
                self.line.points = [self.current[0], pos]
            elif len(self.current.points) >= 2:
                corners = oriented_rect_from_three_points(
                    self.current.points[0], self.current.points[1], pos
                )
                if corners is not None:
                    self.line.shape_type = "oriented_rectangle"
                    self.line.points = [QtCore.QPointF(x, y) for x, y in corners]
                    self.line.close()
                else:
                    self.line.shape_type = "line"
                    self.line.points = [self.current.points[0], self.current.points[1]]
        elif self.createMode == "circle":
            self.line.points = [self.current[0], pos]
            self.line.shape_type = "circle"
        elif self.createMode == "circle_3p":
            if len(self.current.points) == 1:
                self.line.shape_type = "line"
                self.line.points = [self.current[0], pos]
            elif len(self.current.points) >= 2:
                fitted = circle_from_three_points(
                    self.current.points[0], self.current.points[1], pos
                )
                if fitted is not None:
                    (cx, cy), (ex, ey) = fitted
                    self.line.shape_type = "circle"
                    self.line.points = [
                        QtCore.QPointF(cx, cy),
                        QtCore.QPointF(ex, ey),
                    ]
                else:
                    self.line.shape_type = "linestrip"
                    self.line.points = [
                        self.current.points[0],
                        self.current.points[1],
                        pos,
                    ]
        elif self.createMode == "line":
            self.line.points = [self.current[0], pos]
            self.line.close()
        elif self.createMode == "point":
            self.line.points = [self.current[0]]
            self.line.close()
        elif self.createMode == "polygonSAM":
            self.line.points = [pos, pos]

    def _clamp_drawing_pos(
        self, pos: QtCore.QPointF, anchor: QtCore.QPointF | None = None
    ) -> QtCore.QPointF:
        if (
            self._allow_points_outside_image
            or self.pixmap is None
            or self.pixmap.isNull()
        ):
            return QtCore.QPointF(pos)
        if not self.outOfPixmap(pos):
            return QtCore.QPointF(pos)
        if anchor is not None:
            return self.intersectionPoint(anchor, pos)
        cx, cy = clamp_point_to_bounds(
            pos.x(), pos.y(), self.pixmap.width(), self.pixmap.height()
        )
        return QtCore.QPointF(cx, cy)

    def mouseMoveEvent(self, ev):
        """Update live drawing preview, shape drag, or hover highlight."""
        try:
            raw_pos = event_pos_f(ev)
            pos = self.transformPos(raw_pos)
        except AttributeError:
            return

        x, y = raw_pos.x(), raw_pos.y()
        self.mouse_xy_text = f"x:{pos.x():.1f},y:{pos.y():.1f}"
        self.label.setText(self.mouse_xy_text)
        self.label.adjustSize()
        label_width = self.label.width()
        label_height = self.label.height()
        self.label.move(int(x - label_width / 2), int(y + label_height))
        self.prevMovePoint = pos
        self.restoreCursor()

        frame_edit_move = getattr(self, "_handle_frame_edit_mouse_move", None)
        if callable(frame_edit_move) and frame_edit_move(ev, pos):
            return

        # Drawing mode.
        if self.drawing():
            if self.createMode in ["ai_polygon", "ai_mask", "grounding_sam"]:
                self.line.shape_type = "points"
            elif self.createMode == "polygonSAM":
                self.line.shape_type = "polygon"
            elif self.createMode == "circle_3p":
                self.line.shape_type = "circle"
            else:
                self.line.shape_type = self.createMode

            self.overrideCursor(CURSOR_DRAW)
            adjoining_pos, adjoining_feature = self._snap_to_adjoining_boundary(pos)
            if not self.current:
                if self.createMode == "polygonSAM":
                    points = np.array([[pos.x(), pos.y()]])
                    labels = np.array([1])
                    self.samPrompt(points, labels)
                self.repaint()
                return

            if not self._allow_points_outside_image and self.outOfPixmap(adjoining_pos):
                pos = self.intersectionPoint(self.current[-1], adjoining_pos)
            elif (
                self.snapping
                and len(self.current) > 2
                and Shape._distinct_point_count(self.current.points) >= 3
                and self.createMode == "polygon"
                and self.closeEnough(adjoining_pos, self.current[0])
            ):
                pos = self.current[0]
                self.overrideCursor(CURSOR_POINT)
                self.current.highlightVertex(0, Shape.NEAR_VERTEX)
            elif self.createMode == "polygon" and adjoining_feature is not None:
                pos = adjoining_pos
            elif self.createMode == "polygon":
                close_target = self._polygon_close_target(adjoining_pos)
                if close_target is not None:
                    pos = close_target
            self._shape_points_for_preview(pos)
            self.repaint()
            self.current.highlightClear()
            return

        # Right-button copy/move drag.
        if QtCore.Qt.RightButton & ev.buttons():
            if self.selectedShapesCopy and self.prevPoint is not None:
                self.overrideCursor(CURSOR_MOVE)
                self.boundedMoveShapes(self.selectedShapesCopy, pos, ignore_locked=True)
                self.repaint()
            elif self.selectedShapes:
                self.selectedShapesCopy = [s.copy() for s in self.selectedShapes]
                for copied in self.selectedShapesCopy:
                    copied.locked = False
                self.repaint()
            return

        # Left-button vertex / shape drag.
        if QtCore.Qt.LeftButton & ev.buttons():
            if self._dragging_shared_boundary and self._shared_boundary_last_pos:
                delta = QtCore.QPointF(
                    float(pos.x()) - float(self._shared_boundary_last_pos.x()),
                    float(pos.y()) - float(self._shared_boundary_last_pos.y()),
                )
                if self._reshapeSharedBoundaryBy(delta):
                    self._shared_boundary_last_pos = QtCore.QPointF(pos)
                    self.movingShape = True
                    self.repaint()
                return
            if self.selectedVertex():
                if self.hShape is not None and not self.hShape.is_locked():
                    rotate_obb = bool(ev.modifiers() & QtCore.Qt.ShiftModifier)
                    self.boundedMoveVertex(pos, rotate_obb=rotate_obb)
                    self.repaint()
                    self.movingShape = True
            elif self.selectedShapes and self.prevPoint is not None:
                unlocked = [s for s in self.selectedShapes if not s.is_locked()]
                if unlocked:
                    self.overrideCursor(CURSOR_MOVE)
                    if self.boundedMoveShapes(unlocked, pos):
                        self.repaint()
                        self.movingShape = True
            return

        # Hover hit-testing.
        self.setToolTip(self.tr("Image"))
        for shape in reversed([s for s in self.shapes if self.isVisible(s)]):
            index = shape.nearestVertex(pos, self.epsilon / max(self.scale, 1e-6))
            index_edge = shape.nearestEdge(pos, self.epsilon / max(self.scale, 1e-6))
            is_locked = shape.is_locked()
            if index is not None and not is_locked:
                if self.selectedVertex():
                    self.hShape.highlightClear()
                self.prevhVertex = self.hVertex = index
                self.prevhShape = self.hShape = shape
                self.prevhEdge = self.hEdge
                self.hEdge = None
                shape.highlightVertex(index, shape.MOVE_VERTEX)
                self.overrideCursor(CURSOR_POINT)
                if shape.shape_type == "oriented_rectangle":
                    self.setToolTip(
                        self.tr("Drag corner to resize (Shift+Drag to rotate) '%s'")
                        % shape.label
                    )
                else:
                    self.setToolTip(self.tr("Click & drag to move point"))
                self.label.setText(f"{shape.label},{self.mouse_xy_text}")
                self.label.adjustSize()
                self.setStatusTip(self.toolTip())
                self.update()
                break
            elif index_edge is not None and shape.canAddPoint() and not is_locked:
                if self.selectedVertex():
                    self.hShape.highlightClear()
                self.prevhVertex = self.hVertex
                self.hVertex = None
                self.prevhShape = self.hShape = shape
                self.prevhEdge = self.hEdge = index_edge
                self.overrideCursor(CURSOR_POINT)
                self.setToolTip(self.tr("Click to create point"))
                self.label.setText(f"{shape.label},{self.mouse_xy_text}")
                self.label.adjustSize()
                self.setStatusTip(self.toolTip())
                self.update()
                break
            elif shape.containsPoint(pos) or (index is not None and is_locked):
                if self.selectedVertex():
                    self.hShape.highlightClear()
                self.prevhVertex = self.hVertex
                self.hVertex = None
                self.prevhShape = self.hShape = shape
                self.prevhEdge = self.hEdge
                self.hEdge = None
                suffix = " [Locked]" if is_locked else ""
                self.label.setText(f"{shape.label}{suffix},{self.mouse_xy_text}")
                self.label.adjustSize()
                if is_locked:
                    self.setToolTip(
                        self.tr("Shape '%s' is locked (Ctrl+Shift+L to unlock)")
                        % shape.label
                    )
                    self.overrideCursor(CURSOR_DEFAULT)
                else:
                    self.setToolTip(
                        self.tr("Click & drag to move shape '%s'") % shape.label
                    )
                    self.overrideCursor(CURSOR_GRAB)
                self.setStatusTip(self.toolTip())
                self.update()
                break
        else:
            self.unHighlight()
        self.vertexSelected.emit(self.hVertex is not None)
        self.edgeSelected.emit(self.hEdge is not None)

    def addPointToEdge(self):
        shape = self.hShape if self.hShape is not None else self.prevhShape
        index = self.hEdge if self.hEdge is not None else self.prevhEdge
        point = self.prevMovePoint
        if shape is None or index is None or point is None or shape.is_locked():
            return False
        if not shape.canAddPoint():
            return False
        if self._allow_shared_polygon_topology:
            self._shared_insert_vertex_on_edge(shape, index, point)
        else:
            self._detach_canvas_polygon_topology(shape)
            shape.insertPoint(index, QtCore.QPointF(point))
        shape.highlightVertex(index, shape.MOVE_VERTEX)
        self.hShape = shape
        self.hVertex = index
        self.hEdge = None
        self.movingShape = True
        self.update()
        return True

    def removeSelectedPoint(self):
        shape = self.hShape if self.hShape is not None else self.prevhShape
        index = self.hVertex if self.hVertex is not None else self.prevhVertex
        if shape is None or index is None or shape.is_locked():
            return False
        if index < 0 or index >= len(shape.points):
            return False
        if self._allow_shared_polygon_topology:
            if not self._shared_remove_vertex(shape, index):
                return False
        else:
            self._detach_canvas_polygon_topology(shape)
            previous_count = len(shape.points)
            shape.removePoint(index)
            if len(shape.points) == previous_count:
                return False
        shape.highlightClear()
        self.hShape = shape
        if shape.points:
            new_index = min(index, len(shape.points) - 1)
            self.hVertex = new_index
            self.prevhVertex = new_index
            shape.highlightVertex(new_index, shape.MOVE_VERTEX)
        else:
            self.hVertex = None
            self.prevhVertex = None
        self.hEdge = None
        self.prevhEdge = None
        self.movingShape = True
        self.vertexSelected.emit(self.hVertex is not None)
        self.edgeSelected.emit(self.hEdge is not None)
        self.update()
        return True

    def mousePressEvent(self, ev):
        pos = self.transformPos(event_pos_f(ev))
        frame_edit_press = getattr(self, "_handle_frame_edit_mouse_press", None)
        if callable(frame_edit_press) and frame_edit_press(ev, pos):
            return
        if self._patch_similarity_active and ev.button() == QtCore.Qt.LeftButton:
            if not self.outOfPixmap(pos) and self._patch_similarity_callback:
                try:
                    self._patch_similarity_callback(float(pos.x()), float(pos.y()))
                except Exception as exc:
                    logger.error(f"Patch similarity callback failed: {exc}")
            return
        is_shift_pressed = bool(ev.modifiers() & QtCore.Qt.ShiftModifier)
        is_ctrl_pressed = bool(ev.modifiers() & QtCore.Qt.ControlModifier)

        if ev.button() == QtCore.Qt.LeftButton:
            if self.drawing():
                snapped_pos, adjoining_feature = self._snap_to_adjoining_boundary(pos)
                if self.current:
                    clamped_pos = self._clamp_drawing_pos(
                        snapped_pos, anchor=self.current[-1]
                    )
                    if self.createMode == "polygon":
                        close_target = self._polygon_close_target(clamped_pos)
                        if close_target is not None:
                            clamped_pos = close_target
                        elif self.current.points and (
                            clamped_pos == self.current[-1]
                            or (
                                len(self.current.points) < 3
                                and clamped_pos == self.current[0]
                            )
                        ):
                            return
                        before_count = len(self.current.points)
                        self.current.addPoint(clamped_pos)
                        if (
                            close_target is None
                            and adjoining_feature is not None
                            and len(self.current.points) > before_count
                        ):
                            self._shared_link_adjoining_point(
                                self.current,
                                len(self.current.points) - 1,
                                clamped_pos,
                                self._adjoining_boundary_source(),
                                adjoining_feature,
                            )
                        self.line[0] = self.current[-1]
                        if self.current.isClosed():
                            self.finalise()
                    elif self.createMode in ["rectangle", "circle", "line"]:
                        if len(self.current.points) == 1:
                            end_pt = (
                                self.line.points[1]
                                if len(self.line.points) >= 2
                                else clamped_pos
                            )
                            self.current.points = [self.current.points[0], end_pt]
                            self.current.point_labels = [1, 1]
                            self.finalise()
                    elif self.createMode == "oriented_rectangle":
                        if len(self.current.points) == 1:
                            self.current.addPoint(clamped_pos)
                            self.line.points = [self.current[0], clamped_pos]
                            self.update()
                        elif len(self.current.points) >= 2:
                            corners = oriented_rect_from_three_points(
                                self.current.points[0],
                                self.current.points[1],
                                clamped_pos,
                            )
                            if corners is not None:
                                self.current.points = [
                                    QtCore.QPointF(x, y) for x, y in corners
                                ]
                                self.current.point_labels = [1] * 4
                                self.finalise()
                    elif self.createMode == "circle_3p":
                        if len(self.current.points) == 1:
                            self.current.addPoint(clamped_pos)
                            self.line.points = [self.current[0], clamped_pos]
                            self.update()
                        elif len(self.current.points) >= 2:
                            fitted = circle_from_three_points(
                                self.current.points[0],
                                self.current.points[1],
                                clamped_pos,
                            )
                            if fitted is not None:
                                (cx, cy), (ex, ey) = fitted
                                self.current.shape_type = "circle"
                                self.current.points = [
                                    QtCore.QPointF(cx, cy),
                                    QtCore.QPointF(ex, ey),
                                ]
                                self.current.point_labels = [1, 1]
                                self.finalise()
                            else:
                                logger.warning(
                                    "3-point circle points are collinear; pick a third non-collinear point."
                                )
                    elif self.createMode == "linestrip":
                        end_pt = (
                            self.line[1] if len(self.line.points) >= 2 else clamped_pos
                        )
                        self.current.addPoint(end_pt)
                        self.line[0] = self.current[-1]
                        if is_ctrl_pressed:
                            self.finalise()
                    elif self.createMode in ["ai_polygon", "ai_mask"]:
                        click_label = 0 if is_shift_pressed else 1
                        self.current.addPoint(clamped_pos, label=click_label)
                        self._ai_polygon_preview_cache = None
                        self.line.points = [self.current.points[-1], clamped_pos]
                        self.line.point_labels = [
                            self.current.point_labels[-1],
                            click_label,
                        ]
                        if is_ctrl_pressed:
                            self.finalise()
                    elif self.createMode == "polygonSAM":
                        target_pt = (
                            self.line[1] if len(self.line.points) >= 2 else clamped_pos
                        )
                        self.current.addPoint(target_pt, True)
                        points = [
                            [point.x(), point.y()] for point in self.current.points
                        ]
                        labels = [int(label) for label in self.current.labels]
                        self.samPrompt(np.array(points), np.array(labels))
                        if is_ctrl_pressed:
                            self.finalise()
                elif self._allow_points_outside_image or not self.outOfPixmap(pos):
                    start_pos = self._clamp_drawing_pos(snapped_pos)
                    if self.createMode != "polygonSAM":
                        if self.createMode in [
                            "ai_polygon",
                            "ai_mask",
                            "grounding_sam",
                        ]:
                            initial_shape_type = "points"
                        elif self.createMode == "circle_3p":
                            initial_shape_type = "linestrip"
                        else:
                            initial_shape_type = self.createMode
                        self.current = Shape(shape_type=initial_shape_type)
                        self.current.addPoint(
                            start_pos, label=0 if is_shift_pressed else 1
                        )
                        self._ai_polygon_preview_cache = None
                        if self.createMode == "point":
                            if is_shift_pressed:
                                set_keypoint_visibility_on_shape_object(
                                    self.current, KeypointVisibility.OCCLUDED
                                )
                            self.finalise()
                        elif (
                            self.createMode
                            in ["ai_polygon", "ai_mask", "grounding_sam"]
                            and is_ctrl_pressed
                        ):
                            self.finalise()
                        else:
                            if self.createMode == "circle":
                                self.current.shape_type = "circle"
                            self.line.points = [start_pos, start_pos]
                            if (
                                self.createMode
                                in ["ai_polygon", "ai_mask", "grounding_sam"]
                                and is_shift_pressed
                            ):
                                self.line.point_labels = [0, 0]
                            else:
                                self.line.point_labels = [1, 1]
                            self.setHiding()
                            self.drawingPolygon.emit(True)
                            self.update()
                    else:
                        self.current = MultipoinstShape()
                        self.current.addPoint(start_pos, True)
                        self.line.points = [start_pos, start_pos]
                        self.samPrompt(
                            np.array([[start_pos.x(), start_pos.y()]]),
                            np.array([1]),
                        )
                        self.setHiding()
                        self.drawingPolygon.emit(True)
                        self.update()
            elif self.editing():
                if self._shared_boundary_reshape_mode:
                    shape, edge_index = self._shared_boundary_source()
                    if shape is not None and edge_index is not None:
                        self._shared_boundary_shape = shape
                        self._shared_boundary_edge_index = edge_index
                        self._dragging_shared_boundary = True
                        self._shared_boundary_last_pos = QtCore.QPointF(pos)
                        self.overrideCursor(CURSOR_MOVE)
                        self.repaint()
                        return
                    ev.accept()
                    return
                if self.selectedEdge():
                    self.addPointToEdge()
                elif self.selectedVertex() and is_shift_pressed:
                    self.removeSelectedPoint()

                group_mode = is_ctrl_pressed
                if (
                    not group_mode
                    and not self.selectedEdge()
                    and not self.selectedVertex()
                    and self.hShape is None
                ):
                    pair_id = self._nearest_explicit_landmark_pair(pos)
                    if pair_id:
                        self.overlayLandmarkPairSelected.emit(str(pair_id))
                        ev.accept()
                        return
                self.selectShapePoint(pos, multiple_selection_mode=group_mode)
                self.prevPoint = QtCore.QPointF(pos)
                self.repaint()
        elif ev.button() == QtCore.Qt.RightButton:
            if self.drawing() and self.createMode == "polygonSAM":
                if self.current:
                    target_pt = self.line[1] if len(self.line.points) >= 2 else pos
                    self.current.addPoint(target_pt, False)
                    points = [[point.x(), point.y()] for point in self.current.points]
                    labels = [int(label) for label in self.current.labels]
                    self.samPrompt(np.array(points), np.array(labels))
                    if is_ctrl_pressed:
                        self.finalise()
                elif self._allow_points_outside_image or not self.outOfPixmap(pos):
                    self.current = MultipoinstShape()
                    self.current.addPoint(pos, False)
                    self.line.points = [pos, pos]
                    self.setHiding()
                    self.drawingPolygon.emit(True)
                    self.update()
            elif self.editing():
                group_mode = is_ctrl_pressed
                selected_ids = {id(s) for s in (self.selectedShapes or [])}
                if not self.selectedShapes or (
                    self.hShape is not None and id(self.hShape) not in selected_ids
                ):
                    self.selectShapePoint(pos, multiple_selection_mode=group_mode)
                    self.repaint()
                self.prevPoint = QtCore.QPointF(pos)

    def mouseReleaseEvent(self, ev):
        frame_edit_release = getattr(self, "_handle_frame_edit_mouse_release", None)
        if callable(frame_edit_release) and frame_edit_release(ev):
            return
        if ev.button() == QtCore.Qt.RightButton:
            if self.createMode != "polygonSAM":
                main_window = self.window()
                menu = self._build_context_menu(main_window)
                self.restoreCursor()
                menu.exec_(self.mapToGlobal(event_pos_i(ev)))
                if self.selectedShapesCopy:
                    self.selectedShapesCopy = []
                    self.repaint()
        elif ev.button() == QtCore.Qt.LeftButton:
            if self.editing():
                if self._dragging_shared_boundary:
                    self._dragging_shared_boundary = False
                    self._shared_boundary_last_pos = None
                    self._clearSharedBoundaryReshape()
                    self._shared_finalize_topology_edit()
                    if self.movingShape:
                        self.storeShapes()
                        self.shapeMoved.emit()
                    self.movingShape = False
                    self.repaint()
                    ev.accept()
                    return
                if (
                    self.hShape is not None
                    and self.hShapeIsSelected
                    and not self.movingShape
                ):
                    self.selectionChanged.emit(
                        [
                            x
                            for x in self.selectedShapes
                            if self.hShape is None or id(x) != id(self.hShape)
                        ]
                    )

        if self.movingShape:
            candidates = []
            if self.hShape is not None:
                candidates.append(self.hShape)
            for shape in list(self.selectedShapes or ()):
                if not any(existing is shape for existing in candidates):
                    candidates.append(shape)
            moved_shapes = [
                shape
                for shape in candidates
                if self._has_shape_moved_since_backup(shape)
            ]
            if moved_shapes:
                self._mark_vlm_draft_shapes_manually_verified(moved_shapes)
                self._shared_finalize_topology_edit()
                self.storeShapes()
                self.shapeMoved.emit()
            self.movingShape = False

    def endMove(self, copy):
        if not (self.selectedShapes and self.selectedShapesCopy):
            return False
        if len(self.selectedShapesCopy) != len(self.selectedShapes):
            self.selectedShapesCopy = []
            return False
        if copy:
            for i, shape in enumerate(self.selectedShapesCopy):
                shape.locked = False
                self.shapes.append(shape)
                self.selectedShapes[i].selected = False
                self.selectedShapes[i] = shape
                shape.selected = True
        else:
            moved_shapes = []
            for i, shape in enumerate(self.selectedShapesCopy):
                if self.selectedShapes[i].is_locked():
                    continue
                self.selectedShapes[i].points = shape.points
                moved_shapes.append(self.selectedShapes[i])
            self._mark_vlm_draft_shapes_manually_verified(moved_shapes)
        self.selectedShapesCopy = []
        self.repaint()
        self._shared_finalize_topology_edit()
        self.storeShapes()
        return True

    def canCloseShape(self):
        if not self.drawing() or self.current is None:
            return False
        if self.createMode == "polygonSAM":
            return len(self.current) > 0
        if self.createMode == "polygon":
            return (
                len(self.current) > 2
                and Shape._distinct_point_count(self.current.points) >= 3
            )
        if self.createMode in [
            "linestrip",
            "ai_polygon",
            "ai_mask",
            "grounding_sam",
        ]:
            return len(self.current) > 2
        return False

    def _trim_double_click_tail_point(self) -> None:
        """Remove redundant trailing point introduced by double-click press flow."""
        if self.current is None or len(self.current) <= 1:
            return
        if self.createMode == "polygon":
            if len(self.current) > 3:
                self.current.popPoint()
                return
            if len(self.current) >= 2 and self.closeEnough(
                self.current[-1], self.current[-2]
            ):
                self.current.popPoint()
            return
        if self.createMode in ["linestrip", "ai_polygon", "ai_mask", "grounding_sam"]:
            last_point = self.current[-1]
            prev_point = self.current[-2]
            if self.closeEnough(last_point, prev_point):
                self.current.popPoint()
                self._ai_polygon_preview_cache = None

    def mouseDoubleClickEvent(self, ev):
        _ = ev
        if self.double_click != "close":
            return
        if not self.drawing() or self.current is None:
            return
        self._trim_double_click_tail_point()
        if self.canCloseShape():
            self.finalise()

    # ------------------------------------------------------------------
    # Point hit-testing, bounded movement & snapping geometry
    # ------------------------------------------------------------------
    def selectShapePoint(self, point, multiple_selection_mode):
        """Select the topmost visible shape containing ``point``."""
        if self.selectedVertex():
            index, shape = self.hVertex, self.hShape
            shape.highlightVertex(index, shape.MOVE_VERTEX)
        else:
            selected_ids = {id(s) for s in (self.selectedShapes or [])}
            for shape in reversed(self.shapes):
                if self.isVisible(shape) and shape.containsPoint(point):
                    self.setHiding()
                    if id(shape) not in selected_ids:
                        if multiple_selection_mode:
                            self.selectionChanged.emit(self.selectedShapes + [shape])
                        else:
                            self.selectionChanged.emit([shape])
                        self.hShapeIsSelected = False
                    else:
                        self.hShapeIsSelected = True
                    self.calculateOffsets(point)
                    return
        self.deSelectShape()

    def calculateOffsets(self, point, shapes=None):
        target_shapes = self.selectedShapes if shapes is None else list(shapes)
        has_pixmap = self.pixmap is not None and not self.pixmap.isNull()
        left = float(self.pixmap.width() - 1) if has_pixmap else float("inf")
        right = 0.0 if has_pixmap else float("-inf")
        top = float(self.pixmap.height() - 1) if has_pixmap else float("inf")
        bottom = 0.0 if has_pixmap else float("-inf")
        found = False
        for s in target_shapes:
            bounds = shape_bounds(s)
            if bounds is None:
                continue
            bx0, by0, bx1, by1 = bounds
            if not found:
                left, top, right, bottom = bx0, by0, bx1, by1
                found = True
            else:
                left = min(left, bx0)
                top = min(top, by0)
                right = max(right, bx1)
                bottom = max(bottom, by1)

        if not found:
            self.offsets = QtCore.QPointF(0.0, 0.0), QtCore.QPointF(0.0, 0.0)
            return

        x1 = left - float(point.x())
        y1 = top - float(point.y())
        x2 = right - float(point.x())
        y2 = bottom - float(point.y())
        self.offsets = QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2)

    def boundedMoveVertex(self, pos, *, rotate_obb: bool = False):
        index, shape = self.hVertex, self.hShape
        if shape is None or index is None or shape.is_locked():
            return
        try:
            point = shape[index]
        except IndexError as e:
            logger.info(e)
            return
        if not self._allow_points_outside_image and self.outOfPixmap(pos):
            pos = self.intersectionPoint(point, pos)
        if shape.shape_type == "oriented_rectangle" and len(shape.points) == 4:
            if rotate_obb:
                updated = rotate_oriented_rect_by_vertex(shape.points, index, pos)
            else:
                updated = move_oriented_rect_vertex(shape.points, index, pos)
            if (
                not self._allow_points_outside_image
                and self.pixmap
                and not self.pixmap.isNull()
            ):
                w, h = float(self.pixmap.width()), float(self.pixmap.height())
                if any(
                    not (0.0 <= ux <= w - 1.0 and 0.0 <= uy <= h - 1.0)
                    for ux, uy in updated
                ):
                    return
            shape.points = [QtCore.QPointF(ux, uy) for ux, uy in updated]
            return
        if not self._allow_shared_polygon_topology:
            self._detach_canvas_polygon_topology(shape)
        shape.moveVertexBy(index, pos - point)
        self._sync_shared_vertex(shape, index, shape[index])

    def boundedMoveShapes(self, shapes, pos, *, ignore_locked: bool = False):
        movable = [
            s
            for s in list(shapes or [])
            if s is not None and (ignore_locked or not s.is_locked())
        ]
        if not movable:
            return False
        pos_f = QtCore.QPointF(pos)
        if not self._allow_points_outside_image:
            if self.outOfPixmap(pos_f):
                return False
            o1 = pos_f + self.offsets[0]
            if self.outOfPixmap(o1):
                pos_f = QtCore.QPointF(
                    pos_f.x() - min(0.0, o1.x()),
                    pos_f.y() - min(0.0, o1.y()),
                )
            o2 = pos_f + self.offsets[1]
            if self.outOfPixmap(o2):
                max_x = float(max(0, self.pixmap.width() - 1))
                max_y = float(max(0, self.pixmap.height() - 1))
                pos_f = QtCore.QPointF(
                    pos_f.x() + min(0.0, max_x - o2.x()),
                    pos_f.y() + min(0.0, max_y - o2.y()),
                )
        dp = pos_f - QtCore.QPointF(self.prevPoint)
        if abs(dp.x()) > 1e-9 or abs(dp.y()) > 1e-9:
            if not self._allow_shared_polygon_topology:
                for shape in movable:
                    self._detach_canvas_polygon_topology(shape)
                    shape.moveBy(dp)
            else:
                registry = getattr(self, "_shared_topology_registry", None)
                if isinstance(registry, SharedTopologyRegistry):
                    registry.translate_shapes(movable, dp)
                else:
                    self._shared_move_selected_shapes(movable, dp)
            self.prevPoint = pos_f
            return True
        return False

    def boundedShiftShapes(self, shapes):
        valid = [s for s in list(shapes or []) if getattr(s, "points", None)]
        if not valid:
            return
        point = QtCore.QPointF(valid[0][0])
        offset = QtCore.QPointF(2.0, 2.0)
        self.calculateOffsets(point, shapes=valid)
        self.prevPoint = point
        if not self.boundedMoveShapes(valid, point - offset, ignore_locked=True):
            self.boundedMoveShapes(valid, point + offset, ignore_locked=True)

    def closeEnough(self, p1, p2):
        return self._canvas_utils_module().distance(p1 - p2) < (
            self.epsilon / max(self.scale, 1e-6)
        )

    def _polygon_close_target(self, pos):
        if self.current is None or self.createMode != "polygon":
            return None
        points = getattr(self.current, "points", []) or []
        if len(points) < 3 or Shape._distinct_point_count(points) < 3:
            return None
        if pos is None:
            return None
        return self.current[0] if self.closeEnough(pos, self.current[0]) else None

    def intersectionPoint(self, p1, p2):
        if self.pixmap is None or self.pixmap.isNull():
            return QtCore.QPointF(p2)
        size = self.pixmap.size()
        x, y = intersect_segment_with_bounds(
            p1, p2, width=float(size.width()), height=float(size.height())
        )
        return QtCore.QPointF(x, y)

    def intersectingEdges(self, point1, point2, points):
        (x1, y1) = point1
        (x2, y2) = point2
        canvas_utils = self._canvas_utils_module()
        for i in range(4):
            x3, y3 = points[i]
            x4, y4 = points[(i + 1) % 4]
            denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
            nua = (x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)
            nub = (x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)
            if denom == 0:
                continue
            ua, ub = nua / denom, nub / denom
            if 0 <= ua <= 1 and 0 <= ub <= 1:
                x = x1 + ua * (x2 - x1)
                y = y1 + ua * (y2 - y1)
                m = QtCore.QPointF((x3 + x4) / 2, (y3 + y4) / 2)
                d = canvas_utils.distance(m - QtCore.QPointF(x2, y2))
                yield d, i, (x, y)

    # ------------------------------------------------------------------
    # Wheel & keyboard navigation
    # ------------------------------------------------------------------
    def wheelEvent(self, ev):
        mods = ev.modifiers()
        delta = ev.angleDelta()
        if mods & QtCore.Qt.ControlModifier:
            self.zoomRequest.emit(delta.y(), event_pos_i(ev))
        else:
            self.scrollRequest.emit(delta.x(), QtCore.Qt.Horizontal)
            self.scrollRequest.emit(delta.y(), QtCore.Qt.Vertical)
        ev.accept()

    def moveByKeyboard(self, offset):
        unlocked = [s for s in (self.selectedShapes or []) if not s.is_locked()]
        if not unlocked:
            return
        bounds = shape_bounds(unlocked[0])
        if bounds is not None:
            anchor = QtCore.QPointF(
                0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])
            )
            self.prevPoint = anchor
            self.calculateOffsets(anchor, shapes=unlocked)
        if self.boundedMoveShapes(unlocked, self.prevPoint + offset):
            self.repaint()
            self.movingShape = True

    def keyPressEvent(self, ev):
        if callable(
            getattr(self, "_handle_frame_edit_key_press", None)
        ) and self._handle_frame_edit_key_press(ev):
            ev.accept()
            return
        modifiers = ev.modifiers()
        key = ev.key()
        handled = False
        ctrl_pressed = bool(modifiers & QtCore.Qt.ControlModifier)

        if self.drawing():
            if key == QtCore.Qt.Key_Escape and self.current:
                self.cancelCurrentDrawing(clear_sam_mask=True)
                self.update()
                handled = True
            elif (
                key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)
                and self.canCloseShape()
            ):
                self.finalise()
                handled = True
            elif (
                key in (QtCore.Qt.Key_Backspace, QtCore.Qt.Key_Delete) and self.current
            ):
                self.undoLastPoint()
                handled = True
            elif modifiers & QtCore.Qt.AltModifier:
                self.snapping = False
                handled = True
        elif self.editing():
            if ctrl_pressed and key == QtCore.Qt.Key_A:
                self.selectAllVisibleShapes()
                handled = True
            elif ctrl_pressed and key in (
                QtCore.Qt.Key_Up,
                QtCore.Qt.Key_Down,
                QtCore.Qt.Key_Left,
                QtCore.Qt.Key_Right,
            ):
                dir_map = {
                    QtCore.Qt.Key_Up: "up",
                    QtCore.Qt.Key_Down: "down",
                    QtCore.Qt.Key_Left: "left",
                    QtCore.Qt.Key_Right: "right",
                }
                self.selectNeighborShape(dir_map[key])
                handled = True
            elif key in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                if self.selectedVertex() and self.removeSelectedPoint():
                    self.storeShapes()
                    self.shapeMoved.emit()
                    self.movingShape = False
                    self.update()
                    handled = True
                elif self._trigger_delete_selected_shapes():
                    handled = True
            elif key == QtCore.Qt.Key_Up:
                self.moveByKeyboard(QtCore.QPointF(0.0, -MOVE_SPEED))
                handled = True
            elif key == QtCore.Qt.Key_Down:
                self.moveByKeyboard(QtCore.QPointF(0.0, MOVE_SPEED))
                handled = True
            elif key == QtCore.Qt.Key_Left:
                self.moveByKeyboard(QtCore.QPointF(-MOVE_SPEED, 0.0))
                handled = True
            elif key == QtCore.Qt.Key_Right:
                self.moveByKeyboard(QtCore.QPointF(MOVE_SPEED, 0.0))
                handled = True
            elif key == QtCore.Qt.Key_Escape and self._shared_boundary_reshape_mode:
                self._clearSharedBoundaryReshape()
                self.restoreCursor()
                self.update()
                handled = True
        if handled:
            ev.accept()
            return
        super().keyPressEvent(ev)

    def _trigger_delete_selected_shapes(self) -> bool:
        if not self.selectedShapes:
            fallback_shape = self.hShape if self.hShape is not None else self.prevhShape
            if fallback_shape is not None and any(
                shape is fallback_shape for shape in self.shapes
            ):
                try:
                    self.selectShapes([fallback_shape])
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed selecting fallback hover shape before deletion: %s",
                        exc,
                    )
        if not self.selectedShapes:
            return False
        if all(s.is_locked() for s in self.selectedShapes):
            return False
        host = self.window()
        if host is None:
            return False
        try:
            actions = getattr(host, "actions", None)
            delete_action = (
                getattr(actions, "deleteShapes", None) if actions is not None else None
            )
            if delete_action is not None and delete_action.isEnabled():
                delete_action.trigger()
                return True
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed triggering host deleteShapes action: %s", exc)
        try:
            delete_fn = getattr(host, "deleteSelectedShapes", None)
            if callable(delete_fn):
                delete_fn()
                return True
        except Exception as exc:
            logger.debug("Failed invoking host deleteSelectedShapes: %s", exc)
            return False
        return False

    def keyReleaseEvent(self, ev):
        modifiers = ev.modifiers()
        if self.drawing():
            if not (modifiers & QtCore.Qt.AltModifier):
                self.snapping = True
        elif self.editing():
            if self.movingShape and self.selectedShapes:
                moved_shapes = [
                    shape
                    for shape in self.selectedShapes
                    if self._has_shape_moved_since_backup(shape)
                ]
                if moved_shapes:
                    self._mark_vlm_draft_shapes_manually_verified(moved_shapes)
                    self._shared_finalize_topology_edit()
                    self.storeShapes()
                    self.shapeMoved.emit()
                self.movingShape = False
