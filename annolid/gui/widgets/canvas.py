"""Interactive 2D annotation canvas widget for Annolid."""

from __future__ import annotations

import copy
from pathlib import Path
import threading
from typing import Callable

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtWidgets import QLabel

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    keypoint_visibility_from_shape_object,
)
from annolid.annotation.polygon_constraints import (
    make_instance_masks_exclusive as make_instance_masks_exclusive,
    resolve_polygon_shape_conflicts as resolve_polygon_shape_conflicts,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.gui.mixins.shared_polygon_edit_mixin import SharedPolygonEditMixin
from annolid.gui.shape import MaskShape, Shape
from annolid.gui.shape_geometry import find_neighbor_shape
from annolid.gui.shared_vertices import SharedTopologyRegistry
from annolid.gui.widgets.canvas_ai_prompts import (
    CanvasAiPromptMixin,
    TextPromptComputationResult,
    _ANCHORED_QT_WORKERS,
    _ANCHORED_QT_WORKERS_LOCK,
    _PROMPT_WORKER_STACK_SIZE,
    _anchor_qt_worker,
    _release_anchored_qt_worker,
)
from annolid.gui.widgets.canvas_context_menu import build_canvas_context_menu
from annolid.gui.widgets.canvas_frame_edit_mixin import CanvasFrameEditMixin
from annolid.gui.widgets.canvas_interaction import (
    CURSOR_DEFAULT,
    CURSOR_DRAW,
    CURSOR_GRAB,
    CURSOR_MOVE,
    CURSOR_POINT,
    MOVE_SPEED,
    CanvasInteractionMixin,
)
from annolid.gui.widgets.canvas_overlays import CanvasOverlayMixin
from annolid.gui.widgets.canvas_painting import CanvasPaintingMixin
from annolid.gui.workers import FlexibleWorker
from annolid.utils.annotation_compat import (
    AI_MODELS as AI_MODELS,
    utils as utils,
)
from annolid.utils.logger import logger

__all__ = [
    "AI_MODELS",
    "CURSOR_DEFAULT",
    "CURSOR_DRAW",
    "CURSOR_GRAB",
    "CURSOR_MOVE",
    "CURSOR_POINT",
    "Canvas",
    "CanvasInteractionMixin",
    "CanvasPaintingMixin",
    "MOVE_SPEED",
    "TextPromptComputationResult",
    "_ANCHORED_QT_WORKERS",
    "_ANCHORED_QT_WORKERS_LOCK",
    "_PROMPT_WORKER_STACK_SIZE",
    "_anchor_qt_worker",
    "_release_anchored_qt_worker",
    "make_instance_masks_exclusive",
    "resolve_polygon_shape_conflicts",
    "utils",
]

_VALID_CREATE_MODES = frozenset(
    {
        "polygon",
        "rectangle",
        "oriented_rectangle",
        "circle",
        "circle_3p",
        "line",
        "point",
        "linestrip",
        "polygonSAM",
        "ai_polygon",
        "grounding_sam",
        "ai_mask",
    }
)


class Canvas(
    CanvasInteractionMixin,
    CanvasPaintingMixin,
    CanvasFrameEditMixin,
    CanvasAiPromptMixin,
    CanvasOverlayMixin,
    SharedPolygonEditMixin,
    QtWidgets.QWidget,
):
    zoomRequest = QtCore.Signal(int, QtCore.QPoint)
    scrollRequest = QtCore.Signal(int, object)
    newShape = QtCore.Signal()
    selectionChanged = QtCore.Signal(list)
    shapeMoved = QtCore.Signal()
    drawingPolygon = QtCore.Signal(bool)
    vertexSelected = QtCore.Signal(bool)
    edgeSelected = QtCore.Signal(bool)
    overlayLandmarkPairSelected = QtCore.Signal(str)
    behaviorOverlayChanged = QtCore.Signal()
    editMaskChanged = QtCore.Signal()
    editMaskToolChanged = QtCore.Signal(object)
    editMaskBrushRadiusChanged = QtCore.Signal(int)
    frameCompareSplitChanged = QtCore.Signal(float)

    CREATE, EDIT = 0, 1

    _createMode = "polygon"
    _fill_drawing = False

    def __init__(self, *args, **kwargs):
        self.epsilon = kwargs.pop("epsilon", 10.0)
        self.double_click = kwargs.pop("double_click", "close")
        if self.double_click not in [None, "close"]:
            raise ValueError(
                "Unexpected value for double_click event: {}".format(self.double_click)
            )
        self.num_backups = max(1, int(kwargs.pop("num_backups", 10)))
        self._allow_points_outside_image = bool(
            kwargs.pop("allow_points_outside_image", False)
        )
        self._show_label_names = bool(kwargs.pop("show_label_names", True))
        show_behavior_overlay = bool(kwargs.pop("show_behavior_overlay", True))
        behavior_overlay_position = str(
            kwargs.pop("behavior_overlay_position", "top_left") or "top_left"
        )
        default_crosshair = {
            "polygon": False,
            "rectangle": True,
            "oriented_rectangle": True,
            "grounding_sam": False,
            "circle": False,
            "circle_3p": False,
            "line": False,
            "point": False,
            "linestrip": False,
            "ai_polygon": False,
            "ai_mask": False,
            "polygonSAM": False,
        }
        provided_crosshair = kwargs.pop("crosshair", None)
        if isinstance(provided_crosshair, dict):
            default_crosshair.update(provided_crosshair)
        self._crosshair = default_crosshair
        self.sam_config = kwargs.pop(
            "sam",
            {
                "maxside": 2048,
                "approxpoly_epsilon": 0.5,
                "weights": "vit_h",
                "device": "cuda",
            },
        )
        super().__init__(*args, **kwargs)

        # Local annotation state.
        self.mode = self.EDIT
        self.shapes: list[Shape] = []
        self.shapesBackups: list[list[Shape]] = [[]]
        self.shapesRedoBackups: list[list[Shape]] = []
        self._restoring_history: bool = False
        self.current: Shape | None = None
        self.selectedShapes: list[Shape] = []
        self.selectedShapesCopy: list[Shape] = []
        self.line = Shape()
        self.prevPoint = QtCore.QPointF()
        self.prevMovePoint = QtCore.QPointF()
        self.offsets = QtCore.QPointF(), QtCore.QPointF()
        self.scale = 1.0
        self.pixmap = QtGui.QPixmap()
        self.visible: dict[int, bool] = {}
        self._hideBackround = False
        self.hideBackround = False
        self.hShape: Shape | None = None
        self.prevhShape: Shape | None = None
        self.hVertex: int | None = None
        self.prevhVertex: int | None = None
        self.hEdge: int | None = None
        self.prevhEdge: int | None = None
        self.movingShape = False
        self.snapping = True
        self.hShapeIsSelected = False
        self._adjoining_source_shape = None
        self._cursor = CURSOR_DEFAULT
        self.mouse_xy_text = ""
        self._caption_text = ""
        self._icons_dir = Path(__file__).resolve().parents[1] / "icons"
        self._ai_polygon_preview_cache = None

        self.label = QLabel(self)
        self.label.setAlignment(QtCore.Qt.AlignCenter)

        # Compatibility placeholder for legacy callers referencing canvas.menus.
        self.menus = (QtWidgets.QMenu(), QtWidgets.QMenu())

        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.WheelFocus)

        # AI prompt & background worker state (used by CanvasAiPromptMixin).
        self._ai_model = None
        self._ai_model_pixmap_key = None
        self._ai_model_image_signature = None
        self._ai_model_signature_cache_token = None
        self._ai_model_signature_cache_value = None
        self._ai_model_image_dirty = True
        self._ai_model_rgb_digest: str | None = None
        self._ai_model_rect = None
        self._countgd_counter = None
        self._batch_finalising_prompt_shapes = False
        self._prompt_inference_lock = threading.RLock()
        self._prompt_lifecycle_lock = threading.Lock()
        self._prompt_request_seq = 0
        self._active_prompt_request_id: int | None = None
        self._active_prompt_task_ids: set[int] = set()
        self._inflight_prompt_workers: dict[
            int, tuple[QtCore.QThread, FlexibleWorker, threading.Event, int]
        ] = {}
        self._prompt_callbacks: dict[
            int,
            tuple[
                object,
                bool,
                float,
                Callable[[str, int, float, str | None], None] | None,
            ],
        ] = {}
        self._pending_close_model_release = False
        self._canvas_closing = False
        self.sam_predictor = None
        self.sam_hq_model = None
        self.sam_mask = MaskShape()
        self._sam_predictor_missing_logged = False
        self._sam_last_load_error = None

        # Shared polygon topology (large-TIFF mode opt-in).
        self._shared_topology_registry = SharedTopologyRegistry.from_shapes([])
        self._allow_shared_polygon_topology = False
        self._shared_boundary_reshape_mode = False
        self._shared_boundary_shape = None
        self._shared_boundary_edge_index = None
        self._dragging_shared_boundary = False
        self._shared_boundary_last_pos = None

        # Overlays & behavior banner (used by CanvasOverlayMixin).
        self._init_behavior_overlay_state(
            show_behavior_overlay=show_behavior_overlay,
            behavior_overlay_position=behavior_overlay_position,
        )
        self._init_frame_edit_state()
        self._patch_similarity_active = False
        self._patch_similarity_callback = None
        self._patch_similarity_pixmap = None
        self._pca_map_pixmap = None
        self._depth_preview_pixmap = None
        self._flow_preview_pixmap = None
        self._diff_ghost_shapes: list[dict] = []
        self._diff_ghost_source_label: str = "Run B"
        self._pose_schema: PoseSchema | None = None
        self._show_pose_edges: bool = False
        self._show_pose_bboxes: bool = True
        self._pose_color_mode: str = "instance"
        self._pose_confidence_threshold: float = 0.0
        self._show_pose_labels: bool = False
        self._show_occluded_keypoints: bool = True
        self._instance_focus_mode: str = "manual"
        self._is_negative_frame: bool = False
        self._show_pose_trails: bool = False
        self._pose_trail_length: int = 15
        self._pose_trail_node: str = "centroid"
        self._pose_trail_alpha: float = 0.75
        self._pose_trail_history: dict = {}
        self._pose_trail_current_frame: int | None = None
        self._paint_candidate_labels: set[str] | None = None
        self._paint_known_kps_lower: dict[str, str] | None = None
        self._paint_focus_bucket: tuple[str, str | None] | None = None
        self._pose_edge_color = QtGui.QColor(0, 255, 255, 190)
        self._pose_edge_shadow = QtGui.QColor(0, 0, 0, 160)
        self._selected_overlay_landmark_pair_id = None

        try:
            self.selectionChanged.connect(self._on_selection_changed)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed connecting canvas selectionChanged signal: %s", exc)

    # ------------------------------------------------------------------
    # Configuration & basic accessors
    # ------------------------------------------------------------------
    def _on_selection_changed(self, shapes):
        """Update internal selection state from a newly selected shapes list."""
        selected = list(shapes or [])
        selected_ids = {id(s) for s in selected}
        self.selectedShapes = [s for s in self.shapes if id(s) in selected_ids]
        for s in self.shapes:
            try:
                s.selected = id(s) in selected_ids
            except (AttributeError, RuntimeError):
                pass
        if self.hShape is None or id(self.hShape) not in selected_ids:
            self.hShapeIsSelected = False
        self.update()

    def fillDrawing(self):
        return self._fill_drawing

    def setFillDrawing(self, value):
        self._fill_drawing = bool(value)

    def allowPointsOutsideImage(self) -> bool:
        return bool(self._allow_points_outside_image)

    def setAllowPointsOutsideImage(self, enabled: bool) -> None:
        self._allow_points_outside_image = bool(enabled)
        self.update()

    def showLabelNames(self) -> bool:
        return bool(self._show_label_names)

    def setShowLabelNames(self, enabled: bool) -> None:
        self._show_label_names = bool(enabled)
        Shape.show_label_names = self._show_label_names
        self.update()

    def setCaption(self, text):
        self._caption_text = str(text or "")

    def getCaption(self):
        return self._caption_text

    @property
    def createMode(self):
        return self._createMode

    @createMode.setter
    def createMode(self, value):
        if value not in _VALID_CREATE_MODES:
            raise ValueError("Unsupported createMode: %s" % value)
        self._createMode = value
        self.sam_mask = MaskShape()
        self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None

    # ------------------------------------------------------------------
    # Undo / Redo backup stacks
    # ------------------------------------------------------------------
    def storeShapes(self):
        shapesBackup = [shape.copy() for shape in self.shapes]
        # Keep up to num_backups prior snapshots plus the new current snapshot.
        if len(self.shapesBackups) > self.num_backups:
            self.shapesBackups = self.shapesBackups[-self.num_backups :]
        self.shapesBackups.append(shapesBackup)
        if not getattr(self, "_restoring_history", False):
            self.shapesRedoBackups = []

    @property
    def isShapeRestorable(self):
        # We save the state AFTER each edit (with an initial baseline snapshot),
        # so an edit is undoable whenever >= 2 snapshots exist.
        return len(self.shapesBackups) >= 2

    @property
    def isShapeRedoable(self):
        return bool(getattr(self, "shapesRedoBackups", None))

    def _apply_history_snapshot(self, shapes_snapshot: list[Shape]) -> None:
        self.shapes = shapes_snapshot
        self._shared_finalize_topology_edit()
        self.selectedShapes = []
        self.selectedShapesCopy = []
        self.visible = {id(s): bool(getattr(s, "visible", True)) for s in self.shapes}
        self.unHighlight()
        self.prevhShape = None
        self.prevhVertex = None
        self.prevhEdge = None
        for shape in self.shapes:
            shape.selected = False
        try:
            self.selectionChanged.emit([])
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "Failed emitting selectionChanged after history snapshot: %s", exc
            )
        self.update()

    def restoreShape(self):
        if not self.isShapeRestorable:
            return
        current_state = self.shapesBackups.pop()
        redo_stack = getattr(self, "shapesRedoBackups", None)
        if redo_stack is None:
            redo_stack = []
            self.shapesRedoBackups = redo_stack
        if len(redo_stack) >= self.num_backups:
            redo_stack[:] = redo_stack[-(self.num_backups - 1) :]
        redo_stack.append(current_state)
        # Caller (undoShapeEdit -> loadShapes) will push the restored state back.
        shapesBackup = self.shapesBackups.pop()
        self._apply_history_snapshot(shapesBackup)

    def redoShape(self):
        if not self.isShapeRedoable:
            return
        next_shapes = self.shapesRedoBackups.pop()
        # Caller (redoShapeEdit -> loadShapes) will push the restored state onto shapesBackups.
        self._apply_history_snapshot([shape.copy() for shape in next_shapes])

    def _shape_index_by_identity(self, target) -> int | None:
        for idx, shape in enumerate(self.shapes):
            if shape is target:
                return idx
        return None

    def _has_shape_moved_since_backup(self, shape) -> bool:
        idx = self._shape_index_by_identity(shape)
        if idx is None:
            return False
        if not self.shapesBackups or idx >= len(self.shapesBackups[-1]):
            return True
        prev_pts = self.shapesBackups[-1][idx].points
        cur_pts = self.shapes[idx].points
        if len(prev_pts) != len(cur_pts):
            return True
        return any(
            abs(float(a.x()) - float(b.x())) > 1e-6
            or abs(float(a.y()) - float(b.y())) > 1e-6
            for a, b in zip(prev_pts, cur_pts)
        )

    # ------------------------------------------------------------------
    # Visibility, mode & highlight state
    # ------------------------------------------------------------------
    def enterEvent(self, ev):
        _ = ev
        self.overrideCursor(self._cursor)

    def leaveEvent(self, ev):
        _ = ev
        self.unHighlight()
        self._clearSharedBoundaryReshape()
        self.restoreCursor()

    def focusOutEvent(self, ev):
        _ = ev
        self.snapping = True
        self._clearSharedBoundaryReshape()
        self.restoreCursor()

    def isVisible(self, shape):
        if not self._show_pose_bboxes and self._is_pose_bbox_shape(shape):
            return False
        is_point = str(getattr(shape, "shape_type", "")).lower() == "point"
        conf_thr = float(getattr(self, "_pose_confidence_threshold", 0.0) or 0.0)
        if conf_thr > 0.0 and is_point:
            other = getattr(shape, "other_data", None)
            if isinstance(other, dict):
                raw_score = other.get("score")
                if raw_score is not None:
                    try:
                        sc = float(raw_score)
                        if sc == sc and sc < conf_thr:
                            return False
                    except (TypeError, ValueError):
                        pass
        if not bool(getattr(shape, "visible", True)):
            return False
        if not self.visible.get(id(shape), True):
            return False
        if is_point:
            vis = keypoint_visibility_from_shape_object(shape)
            is_occluded = int(vis) == int(KeypointVisibility.OCCLUDED)
            if is_occluded and not bool(
                getattr(self, "_show_occluded_keypoints", True)
            ):
                return False
            focus_mode = str(
                getattr(self, "_instance_focus_mode", "manual") or "manual"
            )
            if focus_mode != "manual":
                cand = getattr(self, "_paint_candidate_labels", None)
                known = getattr(self, "_paint_known_kps_lower", None)
                if cand is None:
                    cand = {
                        str(getattr(s, "label", "") or "").strip()
                        for s in self.shapes
                        if str(getattr(s, "shape_type", "") or "").lower() != "point"
                    }
                    cand.discard("")
                if known is None:
                    known = self._known_pose_keypoints_lower()
                focus_bucket = (
                    self._paint_focus_bucket
                    if getattr(self, "_paint_candidate_labels", None) is not None
                    else self._focused_pose_bucket_key(cand, known)
                )
                if focus_bucket is not None:
                    resolved = self._resolve_pose_point_shape(
                        shape, cand, known, check_visible=False
                    )
                    if resolved is not None and resolved[0] != focus_bucket:
                        if focus_mode == "selected_only":
                            return False
                        if (
                            focus_mode == "all_visible_selected_occluded"
                            and is_occluded
                        ):
                            return False
        return True

    def drawing(self):
        return self.mode == self.CREATE

    def editing(self):
        return self.mode == self.EDIT

    def setEditing(self, value=True):
        if self.isEditMaskModeActive():
            self.setEditMaskTool(None)
        self.mode = self.EDIT if value else self.CREATE
        if self.mode == self.EDIT:
            self.repaint()
        else:
            self.unHighlight()
            self.deSelectShape()
        self._clearSharedBoundaryReshape()

    def unHighlight(self):
        if self.hShape:
            self.hShape.highlightClear()
            self.update()
        self.prevhShape = self.hShape
        self.prevhVertex = self.hVertex
        self.prevhEdge = self.hEdge
        self.hShape = self.hVertex = self.hEdge = None

    def selectedVertex(self):
        return self.hVertex is not None

    def selectedEdge(self):
        return self.hEdge is not None

    def hideBackroundShapes(self, value):
        self.hideBackround = value
        if self.selectedShapes:
            self.setHiding(True)
            self.update()

    def setHiding(self, enable=True):
        self._hideBackround = self.hideBackround if enable else False

    # ------------------------------------------------------------------
    # Context menu & host actions
    # ------------------------------------------------------------------
    def _icon(self, filename: str) -> QtGui.QIcon:
        path = self._icons_dir / filename
        if path.exists():
            return QtGui.QIcon(str(path))
        return QtGui.QIcon()

    def _ensure_action_icon(
        self,
        action: QtWidgets.QAction | None,
        *,
        icon_filename: str | None = None,
        fallback_standard: QtWidgets.QStyle.StandardPixmap | None = None,
    ) -> QtWidgets.QAction | None:
        if action is None:
            return None
        if action.icon().isNull() and icon_filename:
            icon = self._icon(icon_filename)
            if not icon.isNull():
                action.setIcon(icon)
        if action.icon().isNull() and fallback_standard is not None:
            action.setIcon(self.style().standardIcon(fallback_standard))
        return action

    def _build_context_menu(self, main_window) -> QtWidgets.QMenu:
        return build_canvas_context_menu(self, main_window)

    def completeRightDragMove(self, *, copy: bool) -> bool:
        """Finalize right-drag Copy Here / Move Here and sync host label list."""
        if not (self.selectedShapes and self.selectedShapesCopy):
            return False
        copied_shapes = list(self.selectedShapesCopy) if copy else []
        ok = self.endMove(copy=copy)
        if not ok:
            return False
        host = self.window()
        if copy and host is not None and hasattr(host, "addLabel"):
            for shape in copied_shapes:
                try:
                    host.addLabel(shape, rebuild_unique=False)
                except TypeError:
                    host.addLabel(shape)
            rebuild = getattr(host, "_rebuild_unique_label_list", None)
            if callable(rebuild):
                rebuild()
        self.shapeMoved.emit()
        try:
            self.selectionChanged.emit(list(self.selectedShapes))
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "Failed emitting selectionChanged after right-drag move: %s", exc
            )
        return True

    def contextMenuEvent(self, event):
        # Right mouse button release already presents the context menu; avoid double popup.
        if event.reason() == QtGui.QContextMenuEvent.Mouse:
            event.accept()
            return
        main_window = self.window()
        menu = self._build_context_menu(main_window)
        menu.exec_(event.globalPos())

    def propagateSelectedShapeFromCanvas(self):
        main_window = self.window()
        if main_window is not None and hasattr(main_window, "propagateSelectedShape"):
            main_window.propagateSelectedShape()
        else:
            logger.warning("Main window does not have propagateSelectedShape method.")

    def switchSelectedShapeLabelsFromCanvas(self):
        main_window = self.window()
        if main_window is not None and hasattr(
            main_window, "switchSelectedShapeLabels"
        ):
            main_window.switchSelectedShapeLabels()

    # ------------------------------------------------------------------
    # Selection, deletion & duplication
    # ------------------------------------------------------------------
    def selectShapes(self, shapes):
        self.setHiding()
        self.selectionChanged.emit(list(shapes or []))
        self.update()

    def selectAllVisibleShapes(self) -> list[Shape]:
        visible = [s for s in self.shapes if self.isVisible(s)]
        self.selectShapes(visible)
        return visible

    def selectNeighborShape(self, direction: str) -> Shape | None:
        current = self.selectedShapes[0] if self.selectedShapes else None
        neighbor = find_neighbor_shape(
            self.shapes,
            current,
            direction,
            is_visible=self.isVisible,
        )
        if neighbor is None:
            return None
        self.selectShapes([neighbor])
        return neighbor

    def deSelectShape(self):
        if self.selectedShapes:
            self.setHiding(False)
            self.selectionChanged.emit([])
            self.hShapeIsSelected = False
            self.update()

    def deleteSelected(self):
        deleted_shapes = []
        if self.selectedShapes:
            remaining_locked = [s for s in self.selectedShapes if s.is_locked()]
            deletable = [s for s in self.selectedShapes if not s.is_locked()]
            if not deletable:
                return []
            deleted_ids = {id(s) for s in deletable}
            if self.hShape is not None and id(self.hShape) in deleted_ids:
                self.unHighlight()
            if self.prevhShape is not None and id(self.prevhShape) in deleted_ids:
                self.prevhShape = self.prevhVertex = self.prevhEdge = None
            for shape in deletable:
                for idx, s in enumerate(list(self.shapes)):
                    if s is shape:
                        del self.shapes[idx]
                        break
                deleted_shapes.append(shape)
            self._shared_finalize_topology_edit()
            self.storeShapes()
            self.selectedShapes = remaining_locked
            self.hShapeIsSelected = False
            try:
                self.selectionChanged.emit(list(remaining_locked))
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed emitting selectionChanged after deleteSelected: %s", exc
                )
            self.update()
        return deleted_shapes

    def deleteShape(self, shape):
        if shape is None or shape.is_locked():
            return False
        if self.hShape is shape:
            self.unHighlight()
        if self.prevhShape is shape:
            self.prevhShape = self.prevhVertex = self.prevhEdge = None
        if self.selectedShapes:
            shape_id = id(shape)
            self.selectedShapes = [s for s in self.selectedShapes if id(s) != shape_id]
        if self.shapes:
            for idx, s in enumerate(list(self.shapes)):
                if s is shape:
                    del self.shapes[idx]
                    break
        self._shared_finalize_topology_edit()
        self.storeShapes()
        if not self.selectedShapes:
            self.hShapeIsSelected = False
            try:
                self.selectionChanged.emit([])
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed emitting selectionChanged after deleteShape: %s", exc
                )
        self.update()
        return True

    def duplicateSelectedShapes(self):
        if self.selectedShapes:
            self.selectedShapesCopy = [s.copy() for s in self.selectedShapes]
            for copied in self.selectedShapesCopy:
                copied.locked = False
                if isinstance(getattr(copied, "other_data", None), dict):
                    copied.other_data.pop("overlay_locked", None)
                copied.shared_vertex_ids = []
                copied.shared_edge_ids = []
            self.boundedShiftShapes(self.selectedShapesCopy)
            self.endMove(copy=True)
        return self.selectedShapes

    # ------------------------------------------------------------------
    # Shape finalisation & transient drawing cleanup
    # ------------------------------------------------------------------
    @staticmethod
    def _materialize_polygon_shape(source_shape, points):
        """Create a stable polygon shape detached from transient AI prompt state."""
        polygon = Shape(
            label=getattr(source_shape, "label", None),
            line_color=getattr(source_shape, "line_color", None),
            shape_type="polygon",
            flags=copy.deepcopy(getattr(source_shape, "flags", None)),
            group_id=getattr(source_shape, "group_id", None),
            description=getattr(source_shape, "description", None),
            visible=bool(getattr(source_shape, "visible", True)),
        )
        polygon.other_data = copy.deepcopy(
            dict(getattr(source_shape, "other_data", {}) or {})
        )
        polygon.fill = bool(getattr(source_shape, "fill", False))
        polygon.selected = bool(getattr(source_shape, "selected", False))
        polygon.points = [QtCore.QPointF(point) for point in points]
        polygon.point_labels = [1] * len(polygon.points)
        polygon.close()
        return polygon

    def _clear_preview_line(self):
        self.line = Shape()

    def cancelCurrentDrawing(self, *, clear_sam_mask: bool = False) -> None:
        self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        if clear_sam_mask:
            self.sam_mask = MaskShape()
        self._clear_preview_line()
        self._clear_adjoining_source()
        self._clearSharedBoundaryReshape()
        self.setHiding(False)
        self.drawingPolygon.emit(False)

    def _clear_ai_prompt_state(self) -> None:
        self.cancelCurrentDrawing(clear_sam_mask=True)
        try:
            if hasattr(self, "sam_image_scale"):
                delattr(self, "sam_image_scale")
        except AttributeError:
            pass

    def finalise(self):
        if self.current is None:
            logger.warning("finalise called without an active shape; ignoring.")
            return
        if self.createMode == "polygon" and (
            len(getattr(self.current, "points", []) or []) < 3
            or Shape._distinct_point_count(self.current.points) < 3
        ):
            logger.warning(
                "Polygon requires at least 3 distinct points before closing; "
                "keep adding points or press Esc to cancel."
            )
            if getattr(self.current, "isClosed", lambda: False)():
                self.current.setOpen()
            return
        if self.createMode == "rectangle":
            self.current.close()
            rect_shape = self.current
            self.shapes.append(rect_shape)
            self.storeShapes()
            self.current = None
            self._clear_adjoining_source()
            self._clear_preview_line()
            self.setHiding(False)
            self.newShape.emit()
            self.update()

            rect_label = rect_shape.label
            description_text = rect_shape.description
            description_flagged = False
            if isinstance(description_text, str):
                lowered = description_text.lower()
                description_flagged = (
                    "exemplar" in lowered
                    or "count" in lowered
                    or description_text.startswith("0")
                )

            checkbox_flagged = False
            try:
                main_window = self.window()
                ai_rect = getattr(main_window, "aiRectangle", None)
                if ai_rect is not None and callable(
                    getattr(ai_rect, "use_countgd", None)
                ):
                    checkbox_flagged = bool(ai_rect.use_countgd())
                else:
                    checkbox = getattr(ai_rect, "_useCountGDCheckbox", None)
                    checkbox_flagged = bool(checkbox and checkbox.isChecked())
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed reading CountGD checkbox state: %s", exc)
                checkbox_flagged = False

            if description_flagged or checkbox_flagged:
                if description_text:
                    if not description_text.startswith("used_"):
                        rect_shape.description = f"used_{description_text}"
                else:
                    rect_shape.description = "used_countgd"
                # Collect additional selected same-label rectangles for multi-exemplar counting
                exemplar_shapes = [rect_shape]
                rect_label_key = str(rect_label or "").strip().casefold()
                for sel_shape in getattr(self, "selectedShapes", None) or []:
                    if (
                        sel_shape is rect_shape
                        or getattr(sel_shape, "shape_type", None) != "rectangle"
                    ):
                        continue
                    sel_label_key = (
                        str(getattr(sel_shape, "label", "") or "").strip().casefold()
                    )
                    if not rect_label_key or sel_label_key == rect_label_key:
                        exemplar_shapes.append(sel_shape)
                self.createMode = "grounding_sam"
                async_starter = getattr(
                    self.window(), "_start_exemplar_countgd_async", None
                )
                if callable(async_starter):
                    async_starter(rect_label, exemplar_shapes)
                else:
                    self.predictAiRectangle(
                        rect_label,
                        exemplar_shapes,
                        is_polygon_output=True,
                        use_countgd=True,
                    )
            return

        if self.createMode == "ai_polygon":
            if self.current.shape_type != "points":
                return
            if not self._ensure_ai_model_initialized():
                logger.error(
                    "AI polygon model is not initialized; skipping finalisation."
                )
                return
            try:
                prompt_points = [
                    [point.x(), point.y()] for point in self.current.points
                ]
                point_labels = list(self.current.point_labels or [])
            except Exception as exc:
                logger.warning(
                    "AI polygon finalisation failed; keep editing prompts. Error: %s",
                    exc,
                )
                return
            normalized_points = self._predict_ai_polygon_points(
                prompt_points=prompt_points,
                point_labels=point_labels,
            )
            if len(normalized_points) < 3:
                logger.warning(
                    "AI polygon prediction returned an invalid polygon; keep editing prompts."
                )
                return
            self.current = self._materialize_polygon_shape(
                self.current,
                normalized_points,
            )
        elif self.createMode == "ai_mask":
            if self.current.shape_type != "points":
                return
            if not self._ensure_ai_model_initialized():
                logger.error("AI mask model is not initialized; skipping finalisation.")
                return
            try:
                mask = self._ai_model.predict_mask_from_points(
                    points=[[point.x(), point.y()] for point in self.current.points],
                    point_labels=self.current.point_labels,
                )
            except Exception as exc:
                logger.warning(
                    "AI mask finalisation failed; keep editing prompts. Error: %s",
                    exc,
                )
                return
            bbox = self._mask_bbox(mask)
            if bbox is None:
                logger.error("AI mask prediction returned an empty mask.")
                return
            y1, x1, y2, x2 = bbox
            self.current.setShapeRefined(
                shape_type="mask",
                points=[QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2)],
                point_labels=[1, 1],
                mask=mask[y1:y2, x1:x2],
            )

        if self.createMode != "grounding_sam":
            self.current.close()
        elif getattr(self.current, "shape_type", None) == "rectangle":
            self.current.close()
        if self.createMode != "polygonSAM":
            self._separate_canvas_polygon_vertices(self.current)
        if self.createMode == "polygonSAM":
            self.shapes.append(self.sam_mask)
        else:
            self.shapes.append(self.current)
        if not getattr(self, "_batch_finalising_prompt_shapes", False):
            self._shared_finalize_topology_edit()
            self.storeShapes()
        self.sam_mask = MaskShape()
        self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        self._clear_adjoining_source()
        self._clear_preview_line()
        self.setHiding(False)
        self.newShape.emit()
        if not getattr(self, "_batch_finalising_prompt_shapes", False):
            self.update()

    # ------------------------------------------------------------------
    # Label assignment, line undo, pixmap & shape loading, lifecycle
    # ------------------------------------------------------------------
    def setLastLabel(self, text, flags):
        assert text
        self.shapes[-1].label = text
        self.shapes[-1].flags = flags
        polygons = None
        if isinstance(self.shapes[-1], MaskShape):
            mask_shape = self.shapes.pop()
            polygons = mask_shape.toPolygons(self.sam_config["approxpoly_epsilon"])
            self.shapes.extend(polygons)
        if self.shapesBackups:
            self.shapesBackups.pop()
        self.storeShapes()

        if isinstance(polygons, list):
            return polygons
        return self.shapes[-1:]

    def undoLastLine(self):
        if not self.shapes:
            return
        if self.shapes[-1].is_locked():
            return
        self._clearSharedBoundaryReshape()
        self.current = self.shapes.pop()
        if self.createMode != "polygonSAM":
            self.current.setOpen()
        if self.createMode in ["polygon", "linestrip"]:
            if len(self.current) > 0:
                self.line.points = [self.current[-1], self.current[0]]
            else:
                self._clear_preview_line()
        elif self.createMode in ["rectangle", "line", "circle"]:
            self.current.points = self.current.points[0:1]
        elif self.createMode in ["oriented_rectangle", "circle_3p"]:
            self.current.points = self.current.points[:2]
        elif self.createMode in ["point", "polygonSAM", "ai_polygon", "ai_mask"]:
            self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        self.drawingPolygon.emit(self.current is not None)
        self.update()

    def undoLastPoint(self):
        if not self.current or self.current.isClosed():
            return
        self._clearSharedBoundaryReshape()
        self.current.popPoint()
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        if len(self.current) > 0:
            if len(self.line.points) >= 1:
                self.line[0] = self.current[-1]
            else:
                self.line.points = [self.current[-1], self.current[-1]]
        else:
            self.current = None
            self._clear_adjoining_source()
            self._clear_preview_line()
            self.drawingPolygon.emit(False)
        self.update()

    def _has_active_ai_prompt_state(self) -> bool:
        """Return True when frame change may need to cancel/clear AI prompt state."""
        if self.is_text_prompt_running():
            return True
        if self.current is not None or hasattr(self, "sam_image_scale"):
            return True
        sam_mask = getattr(self, "sam_mask", None)
        if sam_mask is not None and (
            bool(getattr(sam_mask, "points", None))
            or getattr(sam_mask, "mask", None) is not None
        ):
            return True
        if getattr(self, "_adjoining_source_shape", None) is not None:
            return True
        return False

    def loadPixmap(self, pixmap, clear_shapes=True, *, defer_ai_sync: bool = False):
        guard_prompt_state = self._has_active_ai_prompt_state()
        previous_signature = (
            self._ai_model_image_signature_value() if guard_prompt_state else None
        )
        try:
            previous_pixmap_key = (
                int(self.pixmap.cacheKey())
                if self.pixmap is not None and not self.pixmap.isNull()
                else None
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed reading previous pixmap cacheKey: %s", exc)
            previous_pixmap_key = None
        self.pixmap = pixmap if pixmap is not None else QtGui.QPixmap()
        try:
            current_pixmap_key = (
                int(self.pixmap.cacheKey()) if not self.pixmap.isNull() else None
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed reading current pixmap cacheKey: %s", exc)
            current_pixmap_key = None
        self._invalidate_ai_model_image_signature_cache()
        self._ai_polygon_preview_cache = None
        self._ai_model_image_dirty = previous_pixmap_key != current_pixmap_key
        if guard_prompt_state:
            current_signature = self._ai_model_image_signature_value()
            if (
                previous_signature != current_signature
                and self.is_text_prompt_running()
            ):
                self.cancel_async_text_prompt(wait_ms=0, reason="frame_changed")
            if (
                previous_signature is not None
                and current_signature is not None
                and previous_signature != current_signature
            ):
                self._clear_ai_prompt_state()
        if self._ai_model is not None and not self.pixmap.isNull():
            if defer_ai_sync or self._inflight_prompt_workers:
                self._ai_model_image_dirty = True
            else:
                self._sync_ai_model_image(force=bool(self._ai_model_image_dirty))
        if clear_shapes:
            self.shapes = []
            # Seed empty baseline so the very first created shape is immediately undoable.
            self.shapesBackups = [[]]
            self.shapesRedoBackups = []
            self.selectedShapes = []
            self.selectedShapesCopy = []
            self.visible = {}
            self._is_negative_frame = False
            self.sam_mask = MaskShape()
            self.current = None
            self._clear_preview_line()

        if (
            self.createMode == "polygonSAM"
            and not self.pixmap.isNull()
            and self.sam_predictor
        ):
            if defer_ai_sync:
                self._sam_embedding_dirty = True
            else:
                self.samEmbedding()
        self.update()

    def closeEvent(self, event):
        with self._prompt_lifecycle_lock:
            self._canvas_closing = True
            self._pending_close_model_release = True
        self.cancel_async_text_prompt(
            wait_ms=250,
            reason="closing",
            notify_callback=False,
        )
        if not self._try_release_prompt_models_if_idle(timeout=0.5):
            logger.warning(
                "Canvas closing while prompt inference lock is still busy; deferring model release."
            )
        super().closeEvent(event)

    def loadShapes(self, shapes, replace=True):
        self._clearSharedBoundaryReshape()
        if replace:
            self.shapes = list(shapes)
            self.visible = {}
        else:
            self.shapes.extend(shapes)
        self._shared_finalize_topology_edit()
        self.storeShapes()
        self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        self._clear_preview_line()
        self.sam_mask = MaskShape()
        self.hShape = None
        self.hVertex = None
        self.hEdge = None
        self.update()

    def setRealtimeShapes(self, shapes):
        """Replace shapes without touching the undo stack."""
        self._clearSharedBoundaryReshape()
        self.shapes = list(shapes or [])
        self._shared_finalize_topology_edit()
        self.current = None
        self._clear_preview_line()
        self.hShape = None
        self.hVertex = None
        self.hEdge = None
        self.selectedShapes = []
        self.selectedShapesCopy = []
        self.update()

    def setShapeVisible(self, shape, value, *, emit_selection=True):
        _ = emit_selection
        try:
            shape.visible = bool(value)
        except (AttributeError, RuntimeError):
            pass
        self.visible[id(shape)] = bool(value)
        self.update()

    def overrideCursor(self, cursor):
        self._cursor = cursor
        try:
            self.setCursor(cursor)
        except (AttributeError, RuntimeError, TypeError):
            pass
        viewport = getattr(self, "viewport", None)
        if callable(viewport):
            try:
                vp = viewport()
                if vp is not None:
                    vp.setCursor(cursor)
            except (AttributeError, RuntimeError, TypeError):
                pass

    def restoreCursor(self):
        if self.is_text_prompt_running():
            set_widget_busy_cursor(self, True)
            return
        try:
            self.unsetCursor()
        except (AttributeError, RuntimeError):
            pass
        viewport = getattr(self, "viewport", None)
        if callable(viewport):
            try:
                vp = viewport()
                if vp is not None:
                    vp.unsetCursor()
            except (AttributeError, RuntimeError):
                pass

    def resetState(self, *, clear_trails: bool = True):
        if self.is_text_prompt_running():
            self.cancel_async_text_prompt(wait_ms=0, reason="reset")
        self.restoreCursor()
        self.pixmap = QtGui.QPixmap()
        self.shapesBackups = [[]]
        self.shapesRedoBackups = []
        self.shapes = []
        self.selectedShapes = []
        self.selectedShapesCopy = []
        self.visible = {}
        self.current = None
        self._ai_polygon_preview_cache = None
        self._ai_mask_preview_cache = None
        self._clear_preview_line()
        self.hShape = None
        self.prevhShape = None
        self.hVertex = None
        self.prevhVertex = None
        self.hEdge = None
        self.prevhEdge = None
        self.movingShape = False
        self.hShapeIsSelected = False
        self._clear_adjoining_source()
        self._clearSharedBoundaryReshape()
        self._patch_similarity_pixmap = None
        self._reset_frame_edit_state()
        self._pca_map_pixmap = None
        self._depth_preview_pixmap = None
        self._flow_preview_pixmap = None
        self._diff_ghost_shapes = []
        self._is_negative_frame = False
        if clear_trails:
            self._pose_trail_history = {}
            self._pose_trail_current_frame = None
        self.sam_mask = MaskShape()
        self.update()

    # Collaborator hooks allowing Canvas mixins to resolve module-level
    # dependencies cleanly without sys.modules back-patching.
    def _canvas_ai_models(self):
        return AI_MODELS

    def _canvas_utils_module(self):
        return utils

    def _make_instance_masks_exclusive_fn(self):
        return make_instance_masks_exclusive

    def _resolve_polygon_shape_conflicts_fn(self):
        return resolve_polygon_shape_conflicts

    def setDiffGhostShapes(
        self,
        shapes,
        *,
        source_label: str = "Run B",
    ) -> None:
        """Render non-destructive candidate-run shapes without mutating ``self.shapes``."""
        normalized: list[dict] = []
        for item in shapes or ():
            if isinstance(item, dict):
                pts = item.get("points")
                if isinstance(pts, list) and pts:
                    normalized.append(
                        {
                            "label": str(item.get("label") or ""),
                            "shape_type": str(
                                item.get("shape_type") or "polygon"
                            ).lower(),
                            "points": [list(pt) for pt in pts if len(pt) >= 2],
                        }
                    )
        self._diff_ghost_shapes = normalized
        self._diff_ghost_source_label = str(source_label or "Run B")
        self.update()

    def clearDiffGhostShapes(self) -> None:
        """Clear any non-destructive diff ghost overlay shapes."""
        if self._diff_ghost_shapes:
            self._diff_ghost_shapes = []
            self.update()

    def diffGhostShapes(self) -> list[dict]:
        """Return a shallow copy of the current non-destructive diff ghost shapes."""
        return [dict(item) for item in self._diff_ghost_shapes]
