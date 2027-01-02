from __future__ import annotations

from collections import OrderedDict
from time import perf_counter

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_threads import safe_single_shot

from annolid.gui.mixins.shared_polygon_edit_mixin import SharedPolygonEditMixin
from annolid.gui.shape import Shape
from annolid.gui.shared_vertices import SharedTopologyRegistry
from annolid.gui.tile_scheduler import TileRequestScheduler
from annolid.gui.widgets.canvas_overlays import BehaviorOverlayMixin
from annolid.gui.widgets.large_image_status_overlay import LargeImageStatusOverlay
from annolid.gui.widgets.tiled_graphics_items import (
    _LandmarkPairEndpointItem as _LandmarkPairEndpointItem,
    _LandmarkPairItem as _LandmarkPairItem,
    _RasterOverlayRuntime as _RasterOverlayRuntime,
    _ShapeGraphicsItem as _ShapeGraphicsItem,
)
from annolid.gui.widgets.tiled_overlay_geometry import (
    RASTER_OVERLAY_ARROW_HANDLES as RASTER_OVERLAY_ARROW_HANDLES,
    TileCache as TileCache,
    TileKey as TileKey,
    clamp_move_delta_to_scene as clamp_move_delta_to_scene,
    clamp_scene_point as clamp_scene_point,
    compute_raster_overlay_arrow_drag_transform as compute_raster_overlay_arrow_drag_transform,
    compute_raster_overlay_handles as compute_raster_overlay_handles,
    compute_shape_hit_epsilon as compute_shape_hit_epsilon,
    hit_test_shapes as hit_test_shapes,
    is_editable_shape as is_editable_shape,
    is_selectable_shape as is_selectable_shape,
    label_scene_to_level0 as label_scene_to_level0,
    nearest_shape_vertex as nearest_shape_vertex,
    normalize_angle_deg as normalize_angle_deg,
    opt_float as opt_float,
    opt_int as opt_int,
    overlay_affine_matrix as overlay_affine_matrix,
    overlay_level_affine_components as overlay_level_affine_components,
    overlay_scene_from_local as overlay_scene_from_local,
    prefetch_tile_keys as prefetch_tile_keys,
    prioritize_tile_keys as prioritize_tile_keys,
    raster_overlay_axis_scene_vectors as raster_overlay_axis_scene_vectors,
    raster_overlay_scene_bounds as raster_overlay_scene_bounds,
    raster_overlay_scene_center as raster_overlay_scene_center,
    raster_overlay_scene_corners as raster_overlay_scene_corners,
    rotation_angle_deg as rotation_angle_deg,
    select_pyramid_level as select_pyramid_level,
    tile_scene_metrics as tile_scene_metrics,
    visible_tile_keys_for_rect as visible_tile_keys_for_rect,
)
from annolid.gui.widgets.tiled_polygon_interaction import (
    CURSOR_DEFAULT as CURSOR_DEFAULT,
    CURSOR_DRAW as CURSOR_DRAW,
    CURSOR_GRAB as CURSOR_GRAB,
    CURSOR_MOVE as CURSOR_MOVE,
    CURSOR_POINT as CURSOR_POINT,
    TiledPolygonInteractionMixin as TiledPolygonInteractionMixin,
)
from annolid.gui.widgets.tiled_raster_overlay import (
    TiledRasterOverlayMixin as TiledRasterOverlayMixin,
)
from annolid.gui.widgets.tiled_viewport_tiles import (
    TiledViewportTilesMixin as TiledViewportTilesMixin,
)
from annolid.io.large_image import LargeImageBackend
from annolid.io.large_image.common import array_to_qimage
from annolid.utils.logger import logger

_opt_float = opt_float
_opt_int = opt_int


class TiledImageView(
    TiledRasterOverlayMixin,
    TiledPolygonInteractionMixin,
    TiledViewportTilesMixin,
    BehaviorOverlayMixin,
    SharedPolygonEditMixin,
    QtWidgets.QGraphicsView,
):
    """Foundation widget for large-image tile rendering."""

    overlayLandmarkPairSelected = QtCore.Signal(str)
    selectionChanged = QtCore.Signal(list)
    vertexSelected = QtCore.Signal(bool)
    shapeMoved = QtCore.Signal()
    newShape = QtCore.Signal()
    drawingPolygon = QtCore.Signal(bool)

    CREATE, EDIT = 0, 1

    def __init__(self, parent=None, tile_size: int = 512):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.tile_size = max(128, int(tile_size))
        self.tile_cache = TileCache()
        self._tile_scheduler = TileRequestScheduler(
            cache_get=self.tile_cache.get,
            cache_put=self.tile_cache.put,
            load_tile=self._load_raster_tile,
            async_load=True,
        )
        self.backend: LargeImageBackend | None = None
        self._pixmap_item = QtWidgets.QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self._preview_item = QtWidgets.QGraphicsPathItem()
        self._preview_item.setZValue(130.0)
        self._scene.addItem(self._preview_item)
        self._preview_vertices_item = QtWidgets.QGraphicsPathItem()
        self._preview_vertices_item.setZValue(131.0)
        self._scene.addItem(self._preview_vertices_item)
        self._preview_close_item = QtWidgets.QGraphicsPathItem()
        self._preview_close_item.setZValue(132.0)
        self._scene.addItem(self._preview_close_item)
        self._tile_items: dict[TileKey, QtWidgets.QGraphicsPixmapItem] = {}
        self._label_tile_items: dict[TileKey, QtWidgets.QGraphicsPixmapItem] = {}
        self._overlay_items: list[QtWidgets.QGraphicsItem] = []
        self._pair_items: list[QtWidgets.QGraphicsItem] = []
        self._pair_endpoint_items: list[QtWidgets.QGraphicsItem] = []
        self._selected_overlay_landmark_pair_id: str | None = None
        self._last_raster_level: int = 0
        self._last_visible_tile_count: int = 0
        self._shapes = []
        self.selectedShapes = []
        self._active_shape = None
        self._active_vertex_index: int | None = None
        self._active_edge_index: int | None = None
        self._selected_vertex_shape = None
        self._selected_vertex_index: int | None = None
        self._dragging_shape = False
        self._shape_moved_during_drag = False
        self._last_scene_pos: QtCore.QPointF | None = None
        self._dragging_raster_overlay = False
        self._raster_overlay_drag_layer_id: str | None = None
        self._raster_overlay_drag_start_pos: QtCore.QPointF | None = None
        self._raster_overlay_drag_start_tx: float = 0.0
        self._raster_overlay_drag_start_ty: float = 0.0
        self._raster_overlay_arrow_mode: bool = False
        self._raster_overlay_arrow_dragging: bool = False
        self._raster_overlay_arrow_handle: str | None = None
        self._raster_overlay_arrow_layer_id: str | None = None
        self._raster_overlay_arrow_start_pos: QtCore.QPointF | None = None
        self._raster_overlay_arrow_start_tx: float = 0.0
        self._raster_overlay_arrow_start_ty: float = 0.0
        self._raster_overlay_arrow_start_sx: float = 1.0
        self._raster_overlay_arrow_start_sy: float = 1.0
        self._raster_overlay_arrow_start_rotation: float = 0.0
        self._raster_overlay_arrow_start_angle_deg: float | None = None
        self._host_window = None
        self._content_size: tuple[int, int] = (0, 0)
        self._fit_mode: str = "fit_window"
        self._label_backend: LargeImageBackend | None = None
        self._label_tile_cache = TileCache()
        self._last_label_level: int = 0
        self._last_label_visible_tile_count: int = 0
        self._label_tile_scheduler = TileRequestScheduler(
            cache_get=self._label_tile_cache.get,
            cache_put=self._label_tile_cache.put,
            load_tile=self._load_label_tile,
            async_load=True,
        )
        self._label_value_tile_cache: OrderedDict[tuple[int, int], np.ndarray] = (
            OrderedDict()
        )
        self._label_mapping: dict[int, dict] = {}
        self._label_overlay_opacity: float = 0.45
        self._label_overlay_visible: bool = True
        self._selected_label_value: int | None = None
        self._label_source_path: str | None = None
        self._label_mapping_path: str | None = None
        self._label_page_index: int = 0
        self._raster_overlay_layers: dict[str, _RasterOverlayRuntime] = {}
        self._base_raster_visible: bool = True
        self._label_transform: dict[str, float] = {
            "tx": 0.0,
            "ty": 0.0,
            "sx": 1.0,
            "sy": 1.0,
        }
        self._last_hovered_label_value: int | None = None
        self._shared_topology_registry = SharedTopologyRegistry.from_shapes([])
        self.mode = self.EDIT
        self.createMode = "polygon"
        self.current = None
        self.epsilon = 10.0
        self._allow_points_outside_image = False
        self._show_label_names = True
        self._init_behavior_overlay_state()
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        self.setMouseTracking(True)
        self._status_overlay = LargeImageStatusOverlay(self.viewport())
        self._status_overlay.raise_()
        self._tile_result_timer = QtCore.QTimer(self)
        self._tile_result_timer.setInterval(30)
        self._tile_result_timer.timeout.connect(self._poll_pending_tile_results)
        self._visible_tiles_refresh_timer = QtCore.QTimer(self)
        self._visible_tiles_refresh_timer.setSingleShot(True)
        self._visible_tiles_refresh_timer.setInterval(40)
        self._visible_tiles_refresh_timer.timeout.connect(
            self._refresh_visible_tiles_now
        )
        self._current_visible_raster_keys: tuple[TileKey, ...] = ()
        self._current_visible_label_keys: tuple[TileKey, ...] = ()
        self._adjoining_source_shape: Shape | None = None
        self._adjoining_default_point_pending: bool = False
        self._shared_boundary_reshape_mode: bool = False
        self._shared_boundary_shape: Shape | None = None
        self._shared_boundary_edge_index: int | None = None
        self._dragging_shared_boundary: bool = False
        self._shared_boundary_last_pos: QtCore.QPointF | None = None
        self._cursor = CURSOR_DEFAULT
        self._host_document_sync_pending = False

    def set_host_window(self, window) -> None:
        self._host_window = window

    def allowPointsOutsideImage(self) -> bool:
        return bool(self._allow_points_outside_image)

    def setAllowPointsOutsideImage(self, enabled: bool) -> None:
        self._allow_points_outside_image = bool(enabled)

    def showLabelNames(self) -> bool:
        return bool(self._show_label_names)

    def setShowLabelNames(self, enabled: bool) -> None:
        self._show_label_names = bool(enabled)
        Shape.show_label_names = self._show_label_names
        self._refresh_overlay_geometry()
        try:
            self.viewport().update()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating tiled view viewport: %s", exc)

    def _request_behavior_overlay_repaint(self) -> None:
        try:
            vp = self.viewport()
            if vp is not None:
                vp.update()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed requesting tiled behavior overlay repaint: %s", exc)

    def _behavior_overlay_anchor_rect(self, painter: QtGui.QPainter) -> QtCore.QRectF:
        """Anchor behavior pills inside the QGraphicsView viewport, avoiding status HUD overlap."""
        device = painter.device()
        vp_rect = painter.viewport()
        if isinstance(device, (QtGui.QImage, QtGui.QPixmap)) and hasattr(
            device, "devicePixelRatioF"
        ):
            try:
                dpr = max(1.0, float(device.devicePixelRatioF()))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed reading paint device pixel ratio: %s", exc)
                dpr = 1.0
            vp_w = float(vp_rect.width()) / dpr
            vp_h = float(vp_rect.height()) / dpr
        else:
            viewport = self.viewport()
            if viewport is not None and viewport.width() > 0 and viewport.height() > 0:
                vp_w = float(viewport.width())
                vp_h = float(viewport.height())
            else:
                vp_w = float(max(vp_rect.width(), self.width(), 1))
                vp_h = float(max(vp_rect.height(), self.height(), 1))

        anchor = QtCore.QRectF(0.0, 0.0, max(1.0, vp_w), max(1.0, vp_h))
        if self.behaviorOverlayPosition() == "top_left":
            status_overlay = getattr(self, "_status_overlay", None)
            if status_overlay is not None and status_overlay.isVisible():
                try:
                    status_bottom = float(status_overlay.geometry().bottom()) + 4.0
                    if 0.0 < status_bottom < anchor.height() - 40.0:
                        anchor.setTop(status_bottom)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed adjusting behavior overlay anchor below status bar: %s",
                        exc,
                    )
        return anchor

    def _notify_host_large_image_document_changed(self) -> None:
        host = self._host_window
        if host is None:
            return
        sync = getattr(host, "_syncLargeImageDocument", None)
        if callable(sync):
            try:
                sync()
            except Exception as exc:
                logger.debug(
                    "Failed notifying host of large-image document change: %s", exc
                )
        self._refresh_status_overlay()

    def _defer_host_large_image_document_changed(self) -> None:
        if self._host_document_sync_pending:
            return
        self._host_document_sync_pending = True

        def _flush() -> None:
            self._host_document_sync_pending = False
            self._notify_host_large_image_document_changed()

        safe_single_shot(self, 0, _flush)

    def overrideCursor(self, cursor) -> None:
        self._cursor = cursor
        try:
            self.setCursor(cursor)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed setting tiled view cursor: %s", exc)
        viewport = getattr(self, "viewport", None)
        if callable(viewport):
            try:
                vp = viewport()
                if vp is not None:
                    vp.setCursor(cursor)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed setting tiled viewport cursor: %s", exc)

    def restoreCursor(self) -> None:
        if self.drawing():
            self.overrideCursor(CURSOR_DRAW)
            return
        self._cursor = CURSOR_DEFAULT
        try:
            self.unsetCursor()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed unsetting tiled view cursor: %s", exc)
        viewport = getattr(self, "viewport", None)
        if callable(viewport):
            try:
                vp = viewport()
                if vp is not None:
                    vp.unsetCursor()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed unsetting tiled viewport cursor: %s", exc)

    def enterEvent(self, event):
        self.overrideCursor(self._cursor)
        super().enterEvent(event)

    def focusOutEvent(self, event):
        self._clearSharedBoundaryReshape()
        self.restoreCursor()
        super().focusOutEvent(event)

    def set_backend(
        self,
        backend: LargeImageBackend,
        *,
        initial_thumbnail: QtGui.QImage | np.ndarray | None = None,
        initial_content_size: tuple[int, int] | None = None,
    ) -> None:
        started_at = perf_counter()
        thumbnail_ms = 0.0
        convert_ms = 0.0
        shape_ms = 0.0
        tiles_ms = 0.0
        self._tile_result_timer.stop()
        self._visible_tiles_refresh_timer.stop()
        try:
            self._tile_scheduler.shutdown()
        except Exception as exc:
            logger.debug(
                "Failed shutting down tile scheduler during set_backend: %s", exc
            )
        prev_content_size = self._content_size
        self.clear_raster_overlay_layers(notify=False)
        self.backend = backend
        self.tile_cache = TileCache()
        self._tile_scheduler = TileRequestScheduler(
            cache_get=self.tile_cache.get,
            cache_put=self.tile_cache.put,
            load_tile=lambda key, _backend=backend: self._load_raster_tile(
                key, backend=_backend
            ),
            async_load=True,
        )
        self._base_raster_visible = True
        self._pixmap_item.setVisible(True)
        self._clear_tile_items()
        self._clear_label_value_cache()
        thumbnail_started = perf_counter()
        thumbnail = initial_thumbnail
        if thumbnail is None:
            thumbnail = backend.get_thumbnail(max_size=2048)
        thumbnail_ms = (perf_counter() - thumbnail_started) * 1000.0
        convert_started = perf_counter()
        if isinstance(thumbnail, QtGui.QImage):
            image = thumbnail
        else:
            image = array_to_qimage(thumbnail)
        convert_ms = (perf_counter() - convert_started) * 1000.0
        shape_started = perf_counter()
        if (
            isinstance(initial_content_size, tuple)
            and len(initial_content_size) == 2
            and int(initial_content_size[0]) > 0
            and int(initial_content_size[1]) > 0
        ):
            full_w, full_h = int(initial_content_size[0]), int(initial_content_size[1])
        else:
            full_w, full_h = backend.get_level_shape(0)
        shape_ms = (perf_counter() - shape_started) * 1000.0
        self._content_size = (int(full_w), int(full_h))
        if self._content_size != prev_content_size:
            self._clear_label_tile_items()
        pixmap = QtGui.QPixmap.fromImage(image)
        self._pixmap_item.setPixmap(pixmap)
        self._pixmap_item.setOffset(0, 0)
        self._pixmap_item.setScale(1.0)
        if pixmap.width() > 0 and pixmap.height() > 0:
            self._pixmap_item.setTransform(
                QtGui.QTransform.fromScale(
                    float(full_w) / float(pixmap.width()),
                    float(full_h) / float(pixmap.height()),
                )
            )
        else:
            self._pixmap_item.setTransform(QtGui.QTransform())
        self._pixmap_item.setZValue(-100.0)
        self._scene.setSceneRect(0.0, 0.0, float(full_w), float(full_h))
        tiles_started = perf_counter()
        self.fit_to_window()
        self._visible_tiles_refresh_timer.stop()
        self._refresh_visible_tiles_now()
        tiles_ms = (perf_counter() - tiles_started) * 1000.0
        self._notify_host_large_image_document_changed()
        total_ms = (perf_counter() - started_at) * 1000.0
        logger.info(
            "tiled_image_view:set_backend: backend=%s size=%dx%d thumbnail=%0.1fms "
            "convert=%0.1fms shape=%0.1fms tiles=%0.1fms total=%0.1fms reused_preview=%s",
            str(getattr(backend, "name", "unknown") or "unknown"),
            int(full_w),
            int(full_h),
            float(thumbnail_ms),
            float(convert_ms),
            float(shape_ms),
            float(tiles_ms),
            float(total_ms),
            "yes" if initial_thumbnail is not None else "no",
        )

    def content_size(self) -> tuple[int, int]:
        return self._content_size

    def clear(self) -> None:
        try:
            self._tile_scheduler.shutdown()
        except Exception as exc:
            logger.debug("Failed shutting down tile scheduler during clear: %s", exc)
        try:
            self._label_tile_scheduler.shutdown()
        except Exception as exc:
            logger.debug(
                "Failed shutting down label tile scheduler during clear: %s", exc
            )
        self._tile_result_timer.stop()
        self._visible_tiles_refresh_timer.stop()
        self._raster_overlay_arrow_mode = False
        self._end_raster_overlay_arrow_drag()
        self._end_raster_overlay_drag()
        self.backend = None
        self._content_size = (0, 0)
        self.tile_cache = TileCache()
        self._tile_scheduler = TileRequestScheduler(
            cache_get=self.tile_cache.get,
            cache_put=self.tile_cache.put,
            load_tile=self._load_raster_tile,
            async_load=True,
        )
        self._selected_overlay_landmark_pair_id = None
        self._shapes = []
        self.selectedShapes = []
        self._active_shape = None
        self._active_vertex_index = None
        self._selected_vertex_shape = None
        self._selected_vertex_index = None
        self._dragging_shape = False
        self._shape_moved_during_drag = False
        self._last_scene_pos = None
        self._adjoining_default_point_pending = False
        self._clear_adjoining_source()
        self.current = None
        self.mode = self.EDIT
        self._pixmap_item.setPixmap(QtGui.QPixmap())
        self._preview_item.setPath(QtGui.QPainterPath())
        self._preview_vertices_item.setPath(QtGui.QPainterPath())
        self._preview_close_item.setPath(QtGui.QPainterPath())
        self._clear_tile_items()
        self._base_raster_visible = True
        self.clear_raster_overlay_layers(notify=False)
        self.clear_label_layer()
        self.set_shapes([])
        self._scene.setSceneRect(QtCore.QRectF())
        self.resetTransform()
        self._last_raster_level = 0
        self._last_visible_tile_count = 0
        self._last_label_level = 0
        self._last_label_visible_tile_count = 0
        self._current_visible_raster_keys = ()
        self._current_visible_label_keys = ()
        self.current_behavior_text = None
        self._behavior_overlay_items = None
        self._last_behavior_overlay_rects = []
        self._refresh_status_overlay()
        self._notify_host_large_image_document_changed()

    def _scene_xy_text(self, scene_pos: QtCore.QPointF) -> str:
        return f"x:{float(scene_pos.x()):.1f},y:{float(scene_pos.y()):.1f}"

    def _set_hover_feedback(self, tooltip: str, *, status: str | None = None) -> None:
        self.setToolTip(str(tooltip or ""))
        try:
            self.setStatusTip(str(tooltip or ""))
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed setting tiled view status tip: %s", exc)
        if status is None:
            status = tooltip
        host = getattr(self, "_host_window", None)
        post_status = getattr(host, "_post_window_status", None) if host else None
        if callable(post_status) and status:
            post_status(str(status), 1500)

    def drawForeground(self, painter, rect):  # pragma: no cover - paint path
        super().drawForeground(painter, rect)
        if bool(self._raster_overlay_arrow_mode):
            selected = self._selected_raster_overlay_runtime()
            if selected is not None:
                _layer_id, runtime = selected
                if bool(getattr(runtime, "visible", True)):
                    self._draw_raster_overlay_arrow_handles(painter, runtime)
        self._draw_behavior_text_banner(painter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode == "fit_window":
            self.fit_to_window()
        elif self._fit_mode == "fit_width":
            self.fit_to_width()
        else:
            self._queue_visible_tiles_refresh()
            self._notify_host_large_image_document_changed()
        self._position_status_overlay()
        if self.hasBehaviorOverlay():
            self._request_behavior_overlay_repaint()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self._queue_visible_tiles_refresh()
        self._defer_host_large_image_document_changed()
        if self.hasBehaviorOverlay():
            self._request_behavior_overlay_repaint()

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self._refresh_overlay_render_metrics()
        self._queue_visible_tiles_refresh()
        self._defer_host_large_image_document_changed()

    def mousePressEvent(self, event):
        pos = event.pos() if hasattr(event, "pos") else event.position().toPoint()
        scene_pos = self.mapToScene(pos)
        if (
            event.button() == QtCore.Qt.LeftButton
            and self._shared_boundary_reshape_mode
        ):
            self._handle_shared_boundary_press(scene_pos)
            event.accept()
            return
        if (
            event.button() == QtCore.Qt.LeftButton
            and not self.drawing()
            and self._selected_raster_overlay_layer_id() is not None
        ):
            if bool(self._raster_overlay_arrow_mode):
                handle = self._hit_raster_overlay_arrow_handle(scene_pos)
                if handle and self._start_raster_overlay_arrow_drag(handle, scene_pos):
                    event.accept()
                    return
            layer_id = self._selected_raster_overlay_layer_id()
            if (
                not bool(self._raster_overlay_arrow_mode)
                and layer_id
                and self._start_raster_overlay_drag(layer_id, scene_pos)
            ):
                event.accept()
                return
        if event.button() == QtCore.Qt.LeftButton and self.drawing():
            self._handle_drawing_mouse_press(event, scene_pos)
            event.accept()
            return
        if event.button() == QtCore.Qt.LeftButton:
            if self._handle_editing_left_press(event, scene_pos):
                event.accept()
                return
        elif event.button() == QtCore.Qt.RightButton:
            self._handle_editing_right_press(scene_pos)
        item = self._pair_item_at_view_pos(pos)
        if isinstance(item, _LandmarkPairItem):
            self.set_selected_landmark_pair(item.pair_id)
            self.overlayLandmarkPairSelected.emit(item.pair_id)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.pos() if hasattr(event, "pos") else event.position().toPoint()
        scene_pos = self.mapToScene(pos)
        if (
            self._raster_overlay_arrow_dragging
            and self._raster_overlay_arrow_layer_id is not None
            and (event.buttons() & QtCore.Qt.LeftButton)
        ):
            if self._apply_raster_overlay_arrow_drag(scene_pos):
                event.accept()
                return
        if (
            self._dragging_raster_overlay
            and self._raster_overlay_drag_layer_id is not None
            and (event.buttons() & QtCore.Qt.LeftButton)
        ):
            if self._apply_raster_overlay_drag(scene_pos):
                event.accept()
                return
        if self.drawing():
            self._handle_drawing_mouse_move(scene_pos)
            event.accept()
            return
        if (
            self._dragging_shape
            and self._active_shape is not None
            and self._last_scene_pos is not None
            and (event.buttons() & QtCore.Qt.LeftButton)
        ):
            if self._handle_dragging_shape_mouse_move(event, scene_pos):
                event.accept()
                return
        if (
            self._dragging_shared_boundary
            and self._shared_boundary_last_pos is not None
            and (event.buttons() & QtCore.Qt.LeftButton)
        ):
            delta = QtCore.QPointF(
                float(scene_pos.x()) - float(self._shared_boundary_last_pos.x()),
                float(scene_pos.y()) - float(self._shared_boundary_last_pos.y()),
            )
            if self._reshapeSharedBoundaryBy(delta):
                self._shared_boundary_last_pos = QtCore.QPointF(scene_pos)
                self._shape_moved_during_drag = True
                self._refresh_overlay_geometry()
                self.update()
                event.accept()
                return
        if self.editing():
            if self._handle_raster_overlay_arrow_hover(scene_pos):
                event.accept()
                return
            self._handle_editing_shape_hover(scene_pos)
        self._update_label_hover_status(scene_pos)
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.drawing() and str(self.createMode or "").lower() in {
            "polygon",
            "linestrip",
        }:
            self.finalise()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._dragging_raster_overlay:
            self._end_raster_overlay_drag()
            event.accept()
            return
        if (
            event.button() == QtCore.Qt.LeftButton
            and self._raster_overlay_arrow_dragging
        ):
            self._end_raster_overlay_arrow_drag()
            event.accept()
            return
        if event.button() == QtCore.Qt.LeftButton and self._dragging_shared_boundary:
            moved = bool(self._shape_moved_during_drag)
            self._dragging_shared_boundary = False
            self._shared_boundary_last_pos = None
            self._clearSharedBoundaryReshape()
            self._shared_finalize_topology_edit()
            self._refresh_overlay_geometry()
            if moved:
                self.shapeMoved.emit()
            event.accept()
            return
        if event.button() == QtCore.Qt.LeftButton and self._dragging_shape:
            moved = bool(self._shape_moved_during_drag)
            released_shape = self._active_shape
            released_vertex = self._active_vertex_index
            if self._active_shape is not None:
                try:
                    self._active_shape.highlightClear()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed clearing active shape highlight on release: %s", exc
                    )
            self._dragging_shape = False
            self._active_shape = None
            self._active_vertex_index = None
            self._active_edge_index = None
            self._last_scene_pos = None
            self._shape_moved_during_drag = False
            if released_shape is not None and released_vertex is not None:
                self._set_selected_vertex(
                    released_shape, int(released_vertex), apply_highlight=False
                )
            if moved:
                self._shared_finalize_topology_edit()
            self._refresh_overlay_geometry()
            if moved:
                self.shapeMoved.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self._show_context_menu(event.globalPos()):
            event.accept()
            return
        super().contextMenuEvent(event)

    def keyPressEvent(self, event):
        if self.drawing():
            if event.key() == QtCore.Qt.Key_Escape:
                self.current = None
                self._adjoining_default_point_pending = False
                self._preview_item.setPath(QtGui.QPainterPath())
                self._preview_vertices_item.setPath(QtGui.QPainterPath())
                self._preview_close_item.setPath(QtGui.QPainterPath())
                self.drawingPolygon.emit(False)
                self.restoreCursor()
                self._clear_adjoining_source()
                self._clearSharedBoundaryReshape()
                event.accept()
                return
            if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self.finalise()
                event.accept()
                return
            if event.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                self.undoLastPoint()
                event.accept()
                return
        elif self.editing():
            mods = event.modifiers()
            if (mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)) and (
                event.key()
                in (
                    QtCore.Qt.Key_Left,
                    QtCore.Qt.Key_Right,
                    QtCore.Qt.Key_Up,
                    QtCore.Qt.Key_Down,
                )
            ):
                dir_map = {
                    QtCore.Qt.Key_Left: "left",
                    QtCore.Qt.Key_Right: "right",
                    QtCore.Qt.Key_Up: "up",
                    QtCore.Qt.Key_Down: "down",
                }
                self.selectNeighborShape(dir_map[event.key()])
                event.accept()
                return
            if (
                mods & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier)
            ) and event.key() == QtCore.Qt.Key_A:
                self.selectAllVisibleShapes()
                event.accept()
                return
            if event.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
                if self.selectedVertex() and self.removeSelectedPoint():
                    event.accept()
                    return
                host = getattr(self, "_host_window", None) or self.window()
                delete_fn = getattr(host, "deleteSelectedShapes", None)
                if callable(delete_fn):
                    try:
                        delete_fn()
                        event.accept()
                        return
                    except Exception as exc:
                        logger.debug(
                            "Failed deleting selected shapes from tiled view shortcut: %s",
                            exc,
                        )
        if event.key() == QtCore.Qt.Key_Escape and self._shared_boundary_reshape_mode:
            self._clearSharedBoundaryReshape()
            self.restoreCursor()
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event):
        self._clearSharedBoundaryReshape()
        self.restoreCursor()
        self.setToolTip(self.tr("Image"))
        super().leaveEvent(event)

    def shutdown(self) -> None:
        """Stop timers and shut down all async tile schedulers cleanly."""
        for timer in (
            getattr(self, "_tile_result_timer", None),
            getattr(self, "_visible_tiles_refresh_timer", None),
        ):
            if timer is not None:
                try:
                    timer.stop()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed stopping tiled view timer on shutdown: %s", exc
                    )
        for scheduler in (
            getattr(self, "_tile_scheduler", None),
            getattr(self, "_label_tile_scheduler", None),
        ):
            if scheduler is not None:
                try:
                    scheduler.shutdown()
                except Exception as exc:
                    logger.debug(
                        "Failed shutting down tiled scheduler on shutdown: %s", exc
                    )
        for runtime in list(self._raster_overlay_layers.values()):
            scheduler = runtime.tile_scheduler
            if scheduler is not None:
                try:
                    scheduler.shutdown()
                except Exception as exc:
                    logger.debug(
                        "Failed shutting down raster overlay scheduler on shutdown: %s",
                        exc,
                    )

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
