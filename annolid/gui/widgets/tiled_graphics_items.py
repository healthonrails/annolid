"""Graphics items and runtime layer state for TiledImageView."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.shape import Shape
from annolid.gui.tile_scheduler import TileRequestScheduler
from annolid.gui.widgets.tiled_overlay_geometry import TileCache, TileKey
from annolid.io.large_image import LargeImageBackend
from annolid.utils.logger import logger


@dataclass
class _RasterOverlayRuntime:
    layer_id: str
    name: str
    backend: LargeImageBackend
    source_path: str
    visible: bool = True
    opacity: float = 1.0
    z_index: float = 10.0
    page_index: int = 0
    page_locked: bool = False
    tx: float = 0.0
    ty: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    rotation_deg: float = 0.0
    tile_cache: TileCache = field(default_factory=TileCache)
    tile_scheduler: TileRequestScheduler | None = None
    tile_items: dict[TileKey, QtWidgets.QGraphicsPixmapItem] = field(
        default_factory=dict
    )
    last_level: int = 0
    last_visible_tile_count: int = 0
    current_visible_keys: tuple[TileKey, ...] = ()


class _LandmarkPairItem(QtWidgets.QGraphicsLineItem):
    def __init__(self, pair_id: str, x1: float, y1: float, x2: float, y2: float):
        super().__init__(x1, y1, x2, y2)
        self.pair_id = str(pair_id or "")

    @staticmethod
    def pair_pen(*, selected: bool = False) -> QtGui.QPen:
        color = (
            QtGui.QColor(255, 140, 0, 240)
            if selected
            else QtGui.QColor(255, 215, 0, 220)
        )
        pen = QtGui.QPen(color)
        pen.setWidthF(3.0 if selected else 2.0)
        pen.setStyle(QtCore.Qt.DashLine)
        return pen

    def set_selected(self, selected: bool) -> None:
        self.setPen(self.pair_pen(selected=selected))
        self.setZValue(95.0 if selected else 90.0)


class _LandmarkPairEndpointItem(QtWidgets.QGraphicsEllipseItem):
    def __init__(self, pair_id: str, center: QtCore.QPointF, radius: float = 7.0):
        super().__init__(
            center.x() - radius,
            center.y() - radius,
            radius * 2.0,
            radius * 2.0,
        )
        self.pair_id = str(pair_id or "")
        self._center = QtCore.QPointF(center)
        self._radius = float(radius)
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        fill = (
            QtGui.QColor(255, 140, 0, 180)
            if selected
            else QtGui.QColor(255, 215, 0, 110)
        )
        outline = QtGui.QColor(255, 255, 255, 230)
        pen = QtGui.QPen(outline)
        pen.setWidthF(2.0 if selected else 1.5)
        self.setPen(pen)
        self.setBrush(QtGui.QBrush(fill))
        self.setZValue(96.0 if selected else 91.0)


class _ShapeGraphicsItem(QtWidgets.QGraphicsItem):
    def __init__(
        self,
        shape,
        *,
        content_size: tuple[int, int],
        current_scale: float,
    ):
        super().__init__()
        self._ann_shape = shape
        self.content_size = tuple(content_size or (0, 0))
        self.current_scale = max(0.01, float(current_scale))
        self.setAcceptedMouseButtons(QtCore.Qt.NoButton)

    def set_current_scale(self, current_scale: float) -> None:
        normalized = max(0.01, float(current_scale))
        if abs(normalized - self.current_scale) < 1e-6:
            return
        if self.scene() is not None and self.isVisible():
            self.prepareGeometryChange()
            self.current_scale = normalized
            self.update()
        else:
            self.current_scale = normalized

    def sync_shape_geometry(self) -> None:
        # Shape points are mutated externally while editing. Notify QGraphicsView
        # about geometry changes before repainting to avoid stale cached bounds.
        self.prepareGeometryChange()
        self.update()

    def _visual_metrics(self) -> float:
        width, height = self.content_size
        diagonal = math.hypot(float(width or 0), float(height or 0))
        diagonal_factor = min(
            1.0, max(0.0, (diagonal - 2048.0) / max(1.0, 32768.0 - 2048.0))
        )
        scale = max(0.01, self.current_scale)
        point_pixels = 6.0 + (1.25 * diagonal_factor)
        if scale < 0.2:
            point_pixels += 2.0
        elif scale < 0.5:
            point_pixels += 1.0
        elif scale > 8.0:
            point_pixels -= 3.25
        elif scale > 5.0:
            point_pixels -= 2.5
        elif scale > 4.0:
            point_pixels -= 2.0
        elif scale > 2.0:
            point_pixels -= 1.5
        elif scale > 1.0:
            point_pixels -= 0.75
        point_pixels = min(9.0, max(2.0, point_pixels))
        return point_pixels

    def _effective_highlight_settings(self) -> dict:
        base = dict(getattr(self._ann_shape, "_highlightSettings", {}) or {})
        if not base:
            return base
        scale = max(0.01, self.current_scale)
        if scale >= 8.0:
            near_scale = 1.4
            move_scale = 1.15
        elif scale >= 4.0:
            near_scale = 1.7
            move_scale = 1.2
        elif scale >= 2.0:
            near_scale = 2.2
            move_scale = 1.3
        else:
            near_scale = 2.8
            move_scale = 1.4
        if getattr(Shape, "NEAR_VERTEX", None) in base:
            _, near_shape = base[Shape.NEAR_VERTEX]
            base[Shape.NEAR_VERTEX] = (near_scale, near_shape)
        if getattr(Shape, "MOVE_VERTEX", None) in base:
            _, move_shape = base[Shape.MOVE_VERTEX]
            base[Shape.MOVE_VERTEX] = (move_scale, move_shape)
        return base

    def _effective_vertex_render_overrides(self) -> dict:
        scale = max(0.01, self.current_scale)
        if scale >= 8.0:
            return {
                "highlight_settings": self._effective_highlight_settings(),
                "glow_scale": 1.2,
                "halo_scale": 0.7,
                "glow_alpha_mult": 0.35,
                "halo_alpha_mult": 0.3,
                "inner_alpha_mult": 0.85,
                "highlight_lighter": 112,
            }
        if scale >= 4.0:
            return {
                "highlight_settings": self._effective_highlight_settings(),
                "glow_scale": 1.3,
                "halo_scale": 0.8,
                "glow_alpha_mult": 0.45,
                "halo_alpha_mult": 0.38,
                "inner_alpha_mult": 0.9,
                "highlight_lighter": 116,
            }
        if scale >= 2.0:
            return {
                "highlight_settings": self._effective_highlight_settings(),
                "glow_scale": 1.45,
                "halo_scale": 0.92,
                "glow_alpha_mult": 0.6,
                "halo_alpha_mult": 0.5,
                "inner_alpha_mult": 0.95,
                "highlight_lighter": 122,
            }
        return {"highlight_settings": self._effective_highlight_settings()}

    def boundingRect(self) -> QtCore.QRectF:
        rect = self._ann_shape.boundingRect()
        if rect is None or not rect.isValid():
            points = list(getattr(self._ann_shape, "points", []) or [])
            if not points:
                return QtCore.QRectF()
            point = points[0]
            rect = QtCore.QRectF(float(point.x()), float(point.y()), 0.0, 0.0)
        inv_scale = 1.0 / max(float(self.current_scale or 1.0), 0.01)
        margin = max(8.0, self._visual_metrics() * 3.0 * inv_scale)
        top_margin = margin
        right_margin = margin
        if getattr(self._ann_shape, "label", None) and bool(
            getattr(Shape, "show_label_names", True)
        ):
            top_margin = max(top_margin, 28.0 * inv_scale)
            right_margin = max(right_margin, 140.0 * inv_scale)
        return rect.adjusted(-margin, -top_margin, right_margin, margin)

    def shape(self) -> QtGui.QPainterPath:
        path = QtGui.QPainterPath()
        rect = self.boundingRect()
        if rect.isValid():
            path.addRect(rect)
        return path

    def contains(self, point: QtCore.QPointF) -> bool:
        try:
            return self.shape().contains(point)
        except Exception:
            logger.debug("Failed evaluating _ShapeGraphicsItem.contains", exc_info=True)
            return False

    def paint(self, painter, option, widget=None) -> None:
        _ = option
        _ = widget
        other = dict(getattr(self._ann_shape, "other_data", {}) or {})
        width, height = self.content_size
        original_line = getattr(self._ann_shape, "line_color", None)
        original_fill = getattr(self._ann_shape, "fill_color", None)
        original_fill_flag = bool(getattr(self._ann_shape, "fill", False))
        original_scale = getattr(self._ann_shape, "scale", Shape.scale)
        original_point_size = getattr(self._ann_shape, "point_size", Shape.point_size)
        had_vertex_render_overrides = hasattr(
            self._ann_shape, "_vertex_render_overrides"
        )
        original_vertex_render_overrides = dict(
            getattr(self._ann_shape, "_vertex_render_overrides", {}) or {}
        )
        try:
            point_pixels = self._visual_metrics()
            stroke = QtGui.QColor(
                str(
                    other.get("brain3d_overlay_stroke")
                    or other.get("overlay_stroke")
                    or ""
                )
            )
            fill = QtGui.QColor(
                str(
                    other.get("brain3d_overlay_fill") or other.get("overlay_fill") or ""
                )
            )
            if stroke.isValid():
                stroke.setAlpha(max(stroke.alpha(), 220))
                self._ann_shape.line_color = stroke
            if fill.isValid():
                fill.setAlpha(max(fill.alpha(), 80))
                self._ann_shape.fill_color = fill
                self._ann_shape.fill = True
            elif getattr(self._ann_shape, "selected", False):
                self._ann_shape.fill = True
            self._ann_shape.scale = self.current_scale
            self._ann_shape.point_size = point_pixels
            self._ann_shape._vertex_render_overrides = (
                self._effective_vertex_render_overrides()
            )
            self._ann_shape.paint(painter, width or None, height or None)
        finally:
            self._ann_shape.line_color = original_line
            self._ann_shape.fill_color = original_fill
            self._ann_shape.fill = original_fill_flag
            self._ann_shape.scale = original_scale
            self._ann_shape.point_size = original_point_size
            if had_vertex_render_overrides:
                self._ann_shape._vertex_render_overrides = (
                    original_vertex_render_overrides
                )
            elif hasattr(self._ann_shape, "_vertex_render_overrides"):
                delattr(self._ann_shape, "_vertex_render_overrides")


__all__ = [
    "_LandmarkPairEndpointItem",
    "_LandmarkPairItem",
    "_RasterOverlayRuntime",
    "_ShapeGraphicsItem",
]
