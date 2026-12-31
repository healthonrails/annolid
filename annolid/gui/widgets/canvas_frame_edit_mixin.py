"""Interactive canvas video-frame editing mixin: freehand mask brush & before/after compare."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from qtpy import QtCore, QtGui

try:
    from annolid.utils.annotation_compat import shape_to_mask  # type: ignore
except (ImportError, OSError):
    shape_to_mask = None  # type: ignore

logger = logging.getLogger(__name__)

_MAX_MASK_STROKE_UNDO = 20
_VALID_EDIT_MASK_TOOLS = frozenset({"brush", "eraser"})

__all__ = ["CanvasFrameEditMixin"]


def _point_to_xy(point) -> tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        return (float(point.x()), float(point.y()))
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        return (float(point[0]), float(point[1]))
    raise ValueError(f"Unsupported point type: {point!r}")


class CanvasFrameEditMixin:
    """Provides non-destructive canvas edit-mask painting and before/after split wipe."""

    def _init_frame_edit_state(self) -> None:
        self._edit_mask_tool: Optional[str] = None
        self._edit_mask_brush_radius: int = 24
        self._edit_mask_buffer: Optional[np.ndarray] = None
        self._edit_mask_overlay_pixmap: Optional[QtGui.QPixmap] = None
        self._edit_mask_stroke_history: list[np.ndarray] = []
        self._edit_mask_painting: bool = False
        self._edit_mask_last_pos: Optional[QtCore.QPointF] = None
        self._edit_mask_hover_pos: Optional[QtCore.QPointF] = None

        self._frame_compare_pixmap: Optional[QtGui.QPixmap] = None
        self._frame_compare_enabled: bool = False
        self._frame_compare_split: float = 0.5
        self._dragging_frame_compare: bool = False

    def _reset_frame_edit_state(self) -> None:
        had_mask = self.hasEditMask()
        self._edit_mask_buffer = None
        self._edit_mask_overlay_pixmap = None
        self._edit_mask_stroke_history = []
        self._edit_mask_painting = False
        self._edit_mask_last_pos = None
        self._frame_compare_pixmap = None
        self._dragging_frame_compare = False
        if had_mask:
            self._emit_edit_mask_changed()

    def _emit_edit_mask_changed(self) -> None:
        sig = getattr(self, "editMaskChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit()
            except RuntimeError:
                pass

    def _emit_edit_mask_tool_changed(self, tool: Optional[str]) -> None:
        sig = getattr(self, "editMaskToolChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit(tool)
            except RuntimeError:
                pass

    def _emit_edit_mask_brush_radius_changed(self, radius: int) -> None:
        sig = getattr(self, "editMaskBrushRadiusChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit(int(radius))
            except RuntimeError:
                pass

    def _pixmap_dimensions(self) -> tuple[int, int]:
        pm = getattr(self, "pixmap", None)
        if pm is None or pm.isNull():
            return (0, 0)
        return (int(pm.width()), int(pm.height()))

    # ------------------------------------------------------------------
    # Freehand edit-mask brush & eraser API
    # ------------------------------------------------------------------
    def setEditMaskTool(
        self, mode: Optional[str], *, brush_radius: Optional[int] = None
    ) -> None:
        """Enable ``'brush'`` or ``'eraser'`` edit-mask painting, or ``None`` to exit."""
        cleaned = (mode or "").strip().lower() or None
        if cleaned is not None and cleaned not in _VALID_EDIT_MASK_TOOLS:
            raise ValueError(
                f"Unsupported edit mask tool {mode!r}; expected 'brush', 'eraser', or None."
            )
        if brush_radius is not None:
            self.setEditMaskBrushRadius(brush_radius)
        prev = getattr(self, "_edit_mask_tool", None)
        if (
            cleaned is not None
            and getattr(self, "current", None) is not None
            and callable(getattr(self, "cancelCurrentDrawing", None))
        ):
            self.cancelCurrentDrawing(clear_sam_mask=True)
        self._edit_mask_tool = cleaned
        self._edit_mask_painting = False
        self._edit_mask_last_pos = None
        if cleaned is None:
            self._edit_mask_hover_pos = None
            restore = getattr(self, "restoreCursor", None)
            if callable(restore):
                restore()
        else:
            override = getattr(self, "overrideCursor", None)
            if callable(override):
                override(QtCore.Qt.CrossCursor)
        if cleaned != prev:
            self._emit_edit_mask_tool_changed(cleaned)
        self.update()

    def editMaskTool(self) -> Optional[str]:
        return getattr(self, "_edit_mask_tool", None)

    def isEditMaskModeActive(self) -> bool:
        return getattr(self, "_edit_mask_tool", None) in _VALID_EDIT_MASK_TOOLS

    def setEditMaskBrushRadius(self, radius: int) -> None:
        clamped = max(2, min(256, int(radius)))
        prev = int(getattr(self, "_edit_mask_brush_radius", 24))
        self._edit_mask_brush_radius = clamped
        if clamped != prev:
            self._emit_edit_mask_brush_radius_changed(clamped)
        if self.isEditMaskModeActive():
            self.update()

    def editMaskBrushRadius(self) -> int:
        return int(getattr(self, "_edit_mask_brush_radius", 24))

    def _ensure_edit_mask_buffer(self) -> Optional[np.ndarray]:
        w, h = self._pixmap_dimensions()
        if w <= 0 or h <= 0:
            return None
        buf = getattr(self, "_edit_mask_buffer", None)
        if buf is None or buf.shape != (h, w):
            if buf is not None and buf.size > 0:
                buf = cv2.resize(buf, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                buf = np.zeros((h, w), dtype=np.uint8)
            self._edit_mask_buffer = buf
        return buf

    def _rebuild_edit_mask_overlay(self) -> None:
        buf = getattr(self, "_edit_mask_buffer", None)
        if buf is None or buf.size == 0 or int(buf.max()) == 0:
            self._edit_mask_overlay_pixmap = None
            self.update()
            return

        h, w = buf.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        active = buf > 0
        rgba[active, 0] = 255
        rgba[active, 1] = 74
        rgba[active, 2] = 74
        rgba[active, 3] = 115

        # Crisp bright contour edge around painted mask regions for visibility on dark/bright frames.
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(buf, kernel, iterations=1)
        edge = (buf > 0) & (eroded == 0)
        rgba[edge, 0] = 255
        rgba[edge, 1] = 215
        rgba[edge, 2] = 120
        rgba[edge, 3] = 220

        qimg = QtGui.QImage(rgba.data, w, h, w * 4, QtGui.QImage.Format_RGBA8888).copy()
        self._edit_mask_overlay_pixmap = QtGui.QPixmap.fromImage(qimg)
        self.update()

    def _push_mask_undo_snapshot(self) -> None:
        buf = self._ensure_edit_mask_buffer()
        if buf is None:
            return
        history = self._edit_mask_stroke_history
        history.append(buf.copy())
        if len(history) > _MAX_MASK_STROKE_UNDO:
            del history[:-_MAX_MASK_STROKE_UNDO]

    def _paint_mask_segment(
        self, start: QtCore.QPointF, end: QtCore.QPointF, *, erase: bool
    ) -> None:
        buf = self._ensure_edit_mask_buffer()
        if buf is None:
            return
        radius = self.editMaskBrushRadius()
        color = 0 if erase else 255
        p0 = (int(round(start.x())), int(round(start.y())))
        p1 = (int(round(end.x())), int(round(end.y())))
        if p0 == p1:
            cv2.circle(buf, p0, radius, color, thickness=-1, lineType=cv2.LINE_AA)
        else:
            cv2.line(buf, p0, p1, color, thickness=radius * 2, lineType=cv2.LINE_AA)
            cv2.circle(buf, p1, radius, color, thickness=-1, lineType=cv2.LINE_AA)
        # Keep buffer strictly binary (0 or 255) for clean dilation/feathering downstream.
        buf[:] = np.where(buf > 127, 255, 0).astype(np.uint8)
        self._rebuild_edit_mask_overlay()

    def hasEditMask(self) -> bool:
        buf = getattr(self, "_edit_mask_buffer", None)
        return buf is not None and buf.size > 0 and int(buf.max()) > 0

    def editMaskCoverageRatio(self) -> float:
        buf = getattr(self, "_edit_mask_buffer", None)
        if buf is None or buf.size == 0:
            return 0.0
        return float(np.count_nonzero(buf > 0)) / float(buf.size)

    def getEditMaskArray(self) -> Optional[np.ndarray]:
        buf = getattr(self, "_edit_mask_buffer", None)
        if buf is None or buf.size == 0 or int(buf.max()) == 0:
            return None
        return buf.copy()

    def getEditMaskImage(self) -> Optional[Image.Image]:
        arr = self.getEditMaskArray()
        if arr is None:
            return None
        return Image.fromarray(arr, mode="L")

    def setEditMaskFromArray(
        self, mask_u8: np.ndarray, *, record_undo: bool = True
    ) -> None:
        w, h = self._pixmap_dimensions()
        if w <= 0 or h <= 0:
            return
        if record_undo:
            self._push_mask_undo_snapshot()
        arr = np.asarray(mask_u8, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        self._edit_mask_buffer = np.where(arr > 127, 255, 0).astype(np.uint8)
        self._rebuild_edit_mask_overlay()
        self._emit_edit_mask_changed()

    def importSelectedShapesToEditMask(self) -> bool:
        """Rasterize currently selected canvas shapes into the paintable edit mask."""
        w, h = self._pixmap_dimensions()
        if w <= 0 or h <= 0 or shape_to_mask is None:
            return False
        shapes = list(getattr(self, "selectedShapes", []) or [])
        if not shapes:
            return False
        buf = self._ensure_edit_mask_buffer()
        if buf is None:
            return False
        imported = np.zeros((h, w), dtype=np.uint8)
        any_drawn = False
        for shape in shapes:
            pts = [_point_to_xy(p) for p in getattr(shape, "points", [])]
            shape_type = getattr(shape, "shape_type", None) or "polygon"
            min_pts = 3 if shape_type == "polygon" else 2
            if len(pts) < min_pts:
                continue
            shape_mask = shape_to_mask((h, w), pts, shape_type)
            imported[shape_mask] = 255
            any_drawn = True
        if not any_drawn or int(imported.max()) == 0:
            return False
        self._push_mask_undo_snapshot()
        self._edit_mask_buffer = np.maximum(buf, imported)
        self._rebuild_edit_mask_overlay()
        self._emit_edit_mask_changed()
        return True

    def canUndoEditMaskStroke(self) -> bool:
        return bool(getattr(self, "_edit_mask_stroke_history", None))

    def undoEditMaskStroke(self) -> bool:
        history = getattr(self, "_edit_mask_stroke_history", None)
        if not history:
            return False
        self._edit_mask_buffer = history.pop()
        self._rebuild_edit_mask_overlay()
        self._emit_edit_mask_changed()
        return True

    def invertEditMask(self) -> bool:
        buf = self._ensure_edit_mask_buffer()
        if buf is None:
            return False
        self._push_mask_undo_snapshot()
        self._edit_mask_buffer = np.where(buf > 127, 0, 255).astype(np.uint8)
        self._rebuild_edit_mask_overlay()
        self._emit_edit_mask_changed()
        return True

    def clearEditMask(self, *, keep_tool: bool = True) -> None:
        had_mask = self.hasEditMask()
        if had_mask:
            self._push_mask_undo_snapshot()
        self._edit_mask_buffer = None
        self._edit_mask_overlay_pixmap = None
        self._edit_mask_painting = False
        self._edit_mask_last_pos = None
        if not keep_tool:
            self.setEditMaskTool(None)
        else:
            self.update()
        if had_mask:
            self._emit_edit_mask_changed()

    # ------------------------------------------------------------------
    # Interactive Before / After split-wipe comparison API
    # ------------------------------------------------------------------
    def setFrameComparePixmap(
        self,
        original_pixmap: Optional[QtGui.QPixmap],
        *,
        enabled: Optional[bool] = None,
        split_ratio: Optional[float] = None,
    ) -> None:
        self._frame_compare_pixmap = (
            original_pixmap
            if original_pixmap is not None and not original_pixmap.isNull()
            else None
        )
        if split_ratio is not None:
            self._frame_compare_split = max(0.0, min(1.0, float(split_ratio)))
        if enabled is not None:
            self._frame_compare_enabled = bool(enabled)
        if self._frame_compare_pixmap is None:
            self._dragging_frame_compare = False
        self.update()

    def setFrameCompareEnabled(self, enabled: bool) -> None:
        self._frame_compare_enabled = bool(enabled)
        if not self._frame_compare_enabled:
            self._dragging_frame_compare = False
        self.update()

    def isFrameCompareEnabled(self) -> bool:
        return bool(
            getattr(self, "_frame_compare_enabled", False)
            and getattr(self, "_frame_compare_pixmap", None) is not None
        )

    def setFrameCompareSplit(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        if abs(clamped - float(getattr(self, "_frame_compare_split", 0.5))) < 1e-4:
            return
        self._frame_compare_split = clamped
        self.update()
        sig = getattr(self, "frameCompareSplitChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit(clamped)
            except RuntimeError:
                pass

    def frameCompareSplit(self) -> float:
        return float(getattr(self, "_frame_compare_split", 0.5))

    def clearFrameCompare(self) -> None:
        self._frame_compare_pixmap = None
        self._frame_compare_enabled = False
        self._dragging_frame_compare = False
        self.update()

    def _is_near_compare_divider(self, pos: QtCore.QPointF) -> bool:
        if not self.isFrameCompareEnabled():
            return False
        w, h = self._pixmap_dimensions()
        if w <= 0 or h <= 0:
            return False
        if not (0.0 <= pos.y() <= float(h)):
            return False
        split_x = self.frameCompareSplit() * float(w)
        scale = max(0.1, float(getattr(self, "scale", 1.0) or 1.0))
        hit_margin = max(10.0, 14.0 / scale)
        return abs(float(pos.x()) - split_x) <= hit_margin

    # ------------------------------------------------------------------
    # Mouse interaction hooks called from CanvasInteractionMixin
    # ------------------------------------------------------------------
    def _handle_frame_edit_mouse_press(
        self, ev: QtGui.QMouseEvent, pos: QtCore.QPointF
    ) -> bool:
        if ev.button() == QtCore.Qt.LeftButton:
            if self.isEditMaskModeActive():
                if not self.outOfPixmap(pos):
                    self._push_mask_undo_snapshot()
                    self._edit_mask_painting = True
                    self._edit_mask_last_pos = QtCore.QPointF(pos)
                    self._edit_mask_hover_pos = QtCore.QPointF(pos)
                    self._paint_mask_segment(
                        pos, pos, erase=(self._edit_mask_tool == "eraser")
                    )
                    self._emit_edit_mask_changed()
                ev.accept()
                return True
            if self._is_near_compare_divider(pos):
                self._dragging_frame_compare = True
                self.overrideCursor(QtCore.Qt.SplitHCursor)
                ev.accept()
                return True
        return False

    def _handle_frame_edit_mouse_move(
        self, ev: QtGui.QMouseEvent, pos: QtCore.QPointF
    ) -> bool:
        if getattr(self, "_dragging_frame_compare", False):
            w, _h = self._pixmap_dimensions()
            if w > 0:
                self.setFrameCompareSplit(float(pos.x()) / float(w))
            self.overrideCursor(QtCore.Qt.SplitHCursor)
            ev.accept()
            return True

        if self.isEditMaskModeActive():
            self._edit_mask_hover_pos = QtCore.QPointF(pos)
            self.overrideCursor(QtCore.Qt.CrossCursor)
            if self._edit_mask_painting and self._edit_mask_last_pos is not None:
                if not self.outOfPixmap(pos):
                    self._paint_mask_segment(
                        self._edit_mask_last_pos,
                        pos,
                        erase=(self._edit_mask_tool == "eraser"),
                    )
                    self._edit_mask_last_pos = QtCore.QPointF(pos)
            else:
                self.update()
            ev.accept()
            return True

        if self._is_near_compare_divider(pos):
            self.overrideCursor(QtCore.Qt.SplitHCursor)
            return False

        return False

    def _handle_frame_edit_mouse_release(self, ev: QtGui.QMouseEvent) -> bool:
        if ev.button() == QtCore.Qt.LeftButton:
            if getattr(self, "_dragging_frame_compare", False):
                self._dragging_frame_compare = False
                self.restoreCursor()
                ev.accept()
                return True
            if getattr(self, "_edit_mask_painting", False):
                self._edit_mask_painting = False
                self._edit_mask_last_pos = None
                self._emit_edit_mask_changed()
                ev.accept()
                return True
        return False

    def _handle_frame_edit_key_press(self, ev: QtGui.QKeyEvent) -> bool:
        """Handle Esc (exit mask tool) and [ / ] (resize brush) while mask mode is active."""
        if not self.isEditMaskModeActive():
            return False
        modifiers = ev.modifiers()
        if modifiers & (QtCore.Qt.ControlModifier | QtCore.Qt.MetaModifier):
            return False
        key = ev.key()
        if key == QtCore.Qt.Key_Escape:
            self.setEditMaskTool(None)
            return True
        if key == QtCore.Qt.Key_BracketLeft:
            radius = self.editMaskBrushRadius()
            step = max(2, int(round(radius * 0.2)))
            self.setEditMaskBrushRadius(max(2, radius - step))
            return True
        if key == QtCore.Qt.Key_BracketRight:
            radius = self.editMaskBrushRadius()
            step = max(2, int(round(radius * 0.25)))
            self.setEditMaskBrushRadius(min(256, radius + step))
            return True
        return False

    # ------------------------------------------------------------------
    # Painting hooks called from CanvasPaintingMixin.paintEvent
    # ------------------------------------------------------------------
    def _draw_frame_compare_before_overlays(self, painter: QtGui.QPainter) -> None:
        """Draw the left-side original frame behind annotations when Before/After is enabled."""
        if not self.isFrameCompareEnabled():
            return
        orig_pm = self._frame_compare_pixmap
        w, h = self._pixmap_dimensions()
        if orig_pm is None or orig_pm.isNull() or w <= 0 or h <= 0:
            return
        split_x = max(0.0, min(float(w), self.frameCompareSplit() * float(w)))
        if split_x <= 0.5:
            return
        painter.save()
        try:
            painter.setClipRect(QtCore.QRectF(0.0, 0.0, split_x, float(h)))
            painter.drawPixmap(
                QtCore.QRectF(0.0, 0.0, float(w), float(h)),
                orig_pm,
                QtCore.QRectF(orig_pm.rect()),
            )
        finally:
            painter.restore()

    def _draw_frame_edit_overlays(self, painter: QtGui.QPainter) -> None:
        """Draw painted edit-mask overlay, brush cursor preview, and compare split handle."""
        w, h = self._pixmap_dimensions()
        if w <= 0 or h <= 0:
            return

        overlay = getattr(self, "_edit_mask_overlay_pixmap", None)
        if overlay is not None and not overlay.isNull():
            painter.drawPixmap(
                QtCore.QRectF(0.0, 0.0, float(w), float(h)),
                overlay,
                QtCore.QRectF(overlay.rect()),
            )

        scale = max(0.05, float(getattr(self, "scale", 1.0) or 1.0))

        # Live circular brush cursor preview.
        if self.isEditMaskModeActive() and self._edit_mask_hover_pos is not None:
            pos = self._edit_mask_hover_pos
            if not self.outOfPixmap(pos):
                radius = float(self.editMaskBrushRadius())
                is_eraser = self._edit_mask_tool == "eraser"
                painter.save()
                try:
                    pen_w = max(1.0, 2.0 / scale)
                    ring_color = (
                        QtGui.QColor(90, 225, 255, 235)
                        if is_eraser
                        else QtGui.QColor(255, 95, 95, 235)
                    )
                    fill_color = (
                        QtGui.QColor(90, 225, 255, 35)
                        if is_eraser
                        else QtGui.QColor(255, 75, 75, 45)
                    )
                    style = QtCore.Qt.DashLine if is_eraser else QtCore.Qt.SolidLine
                    painter.setPen(QtGui.QPen(ring_color, pen_w, style))
                    painter.setBrush(QtGui.QBrush(fill_color))
                    painter.drawEllipse(pos, radius, radius)
                finally:
                    painter.restore()

        # Before/After vertical split divider + pill labels.
        if self.isFrameCompareEnabled():
            split_x = max(0.0, min(float(w), self.frameCompareSplit() * float(w)))
            painter.save()
            try:
                line_w = max(1.5, 2.2 / scale)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 240), line_w))
                painter.drawLine(
                    QtCore.QPointF(split_x, 0.0),
                    QtCore.QPointF(split_x, float(h)),
                )
                handle_r = max(7.0, 12.0 / scale)
                handle_center = QtCore.QPointF(split_x, float(h) * 0.5)
                painter.setBrush(QtGui.QBrush(QtGui.QColor(20, 24, 34, 215)))
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 240), line_w))
                painter.drawEllipse(handle_center, handle_r, handle_r)

                font = QtGui.QFont(painter.font())
                font.setPointSizeF(max(7.5, 10.0 / scale))
                painter.setFont(font)
                fm = QtGui.QFontMetricsF(font)
                pad = max(3.0, 5.0 / scale)
                margin = max(6.0, 10.0 / scale)

                def _draw_pill(label: str, left_x: float) -> None:
                    tw = fm.horizontalAdvance(label) + 2.0 * pad
                    th = fm.height() + pad
                    box = QtCore.QRectF(left_x, margin, tw, th)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QBrush(QtGui.QColor(15, 20, 30, 190)))
                    painter.drawRoundedRect(box, 3.0 / scale, 3.0 / scale)
                    painter.setPen(QtGui.QPen(QtGui.QColor(245, 248, 255, 245)))
                    painter.drawText(box, QtCore.Qt.AlignCenter, label)

                if split_x > margin * 2.0:
                    _draw_pill("Original", margin)
                if float(w) - split_x > margin * 2.0:
                    ed_w = fm.horizontalAdvance("Edited") + 2.0 * pad
                    _draw_pill(
                        "Edited", max(split_x + margin, float(w) - ed_w - margin)
                    )
            finally:
                painter.restore()
