import copy
import math
import uuid
import numpy as np
import cv2

try:
    from qtpy import QtCore
    from qtpy.QtCore import Qt
    from qtpy import QtGui

    _QT_AVAILABLE = True
except Exception:
    # Covers both ImportError and qtpy.QtBindingsNotFoundError (RuntimeError)
    # on headless servers / Google Colab where PySide6/PyQt is not installed.
    _QT_AVAILABLE = False

    class QtCore:
        class Qt:
            black = None
            NoPen = None
            RoundCap = None
            RoundJoin = None
            DotLine = None

        class QPointF:
            def __init__(self, *args):
                if len(args) == 1 and hasattr(args[0], "x") and hasattr(args[0], "y"):
                    self._x = float(args[0].x())
                    self._y = float(args[0].y())
                elif (
                    len(args) == 1
                    and isinstance(args[0], (tuple, list))
                    and len(args[0]) >= 2
                ):
                    self._x = float(args[0][0])
                    self._y = float(args[0][1])
                elif len(args) >= 2:
                    self._x = float(args[0])
                    self._y = float(args[1])
                else:
                    self._x = 0.0
                    self._y = 0.0

            def x(self) -> float:
                return self._x

            def y(self) -> float:
                return self._y

            def setX(self, x: float) -> None:
                self._x = float(x)

            def setY(self, y: float) -> None:
                self._y = float(y)

            def __add__(self, other):
                return QtCore.QPointF(self._x + other.x(), self._y + other.y())

            def __sub__(self, other):
                return QtCore.QPointF(self._x - other.x(), self._y - other.y())

            def __eq__(self, other) -> bool:
                if hasattr(other, "x") and hasattr(other, "y"):
                    return self._x == float(other.x()) and self._y == float(other.y())
                return False

            def __repr__(self) -> str:
                return f"QPointF({self._x}, {self._y})"

        class QRectF:
            def __init__(self, x=0.0, y=0.0, w=0.0, h=0.0):
                self._x = float(x)
                self._y = float(y)
                self._w = float(w)
                self._h = float(h)

            def x(self) -> float:
                return self._x

            def y(self) -> float:
                return self._y

            def width(self) -> float:
                return self._w

            def height(self) -> float:
                return self._h

            def left(self) -> float:
                return self._x

            def top(self) -> float:
                return self._y

            def right(self) -> float:
                return self._x + self._w

            def bottom(self) -> float:
                return self._y + self._h

            def contains(self, point) -> bool:
                px = float(point.x())
                py = float(point.y())
                return self._x <= px <= self.right() and self._y <= py <= self.bottom()

    class QtGui:
        class QColor:
            def __init__(self, *args):
                if len(args) == 1 and isinstance(args[0], QtGui.QColor):
                    self._rgba = args[0]._rgba
                elif len(args) >= 3:
                    a = int(args[3]) if len(args) >= 4 else 255
                    self._rgba = (int(args[0]), int(args[1]), int(args[2]), a)
                else:
                    self._rgba = (0, 0, 0, 255)

            def getRgb(self):
                return self._rgba

            def red(self) -> int:
                return self._rgba[0]

            def green(self) -> int:
                return self._rgba[1]

            def blue(self) -> int:
                return self._rgba[2]

            def alpha(self) -> int:
                return self._rgba[3]

            def isValid(self) -> bool:
                return True

    Qt = QtCore.Qt
from annolid.utils.logger import logger
from annolid.utils.annotation_compat import utils
from annolid.gui.polygon_tools import collapse_polygon_shape
from annolid.gui.polygon_tools import is_collapsed_polygon
from annolid.gui.polygon_tools import is_inferred_polygon
from annolid.gui.polygon_tools import mark_polygon_shape_manual
from annolid.gui.polygon_tools import polygon_edit_state
from annolid.gui.polygon_tools import restore_polygon_shape

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    keypoint_visibility_from_shape_object,
)


def _find_mask_contours(mask: np.ndarray) -> list[np.ndarray]:
    """Return closed ``(row, col)`` contour polylines for a 2D boolean mask."""
    try:
        import skimage.measure
    except ImportError:
        mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
        raw_contours, _ = cv2.findContours(
            mask_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        contours: list[np.ndarray] = []
        for raw in raw_contours:
            pts_xy = raw.reshape(-1, 2).astype(np.float64)
            pts_rc = np.column_stack((pts_xy[:, 1] + 0.5, pts_xy[:, 0] + 0.5))
            if len(pts_rc) > 1:
                pts_rc = np.vstack((pts_rc, pts_rc[:1]))
            contours.append(pts_rc)
        return contours
    return list(skimage.measure.find_contours(np.pad(mask, pad_width=1)))


# TODO(unknown):
# - [opt] Store paths instead of creating new ones at each paint.

if _QT_AVAILABLE:
    DEFAULT_LINE_COLOR = QtGui.QColor(0, 255, 0, 128)  # bf hovering
    DEFAULT_FILL_COLOR = QtGui.QColor(0, 255, 0, 128)  # hovering
    DEFAULT_SELECT_LINE_COLOR = QtGui.QColor(255, 255, 255)  # selected
    DEFAULT_SELECT_FILL_COLOR = QtGui.QColor(0, 255, 0, 155)  # selected
    DEFAULT_VERTEX_FILL_COLOR = QtGui.QColor(0, 255, 0, 255)  # hovering
    DEFAULT_HVERTEX_FILL_COLOR = QtGui.QColor(255, 255, 255, 255)  # hovering
    DEFAULT_NEG_VERTEX_FILL_COLOR = QtGui.QColor(255, 0, 0, 255)
else:
    DEFAULT_LINE_COLOR = None
    DEFAULT_FILL_COLOR = None
    DEFAULT_SELECT_LINE_COLOR = None
    DEFAULT_SELECT_FILL_COLOR = None
    DEFAULT_VERTEX_FILL_COLOR = None
    DEFAULT_HVERTEX_FILL_COLOR = None
    DEFAULT_NEG_VERTEX_FILL_COLOR = None


class Shape:
    # Render handles as squares
    P_SQUARE = 0

    # Render handles as circles
    P_ROUND = 1

    # Flag for the handles we would move if dragging
    MOVE_VERTEX = 0

    # Flag for all other handles on the current shape
    NEAR_VERTEX = 1

    # The following class variables influence the drawing of all shape objects.
    line_color = DEFAULT_LINE_COLOR
    fill_color = DEFAULT_FILL_COLOR
    select_line_color = DEFAULT_SELECT_LINE_COLOR
    select_fill_color = DEFAULT_SELECT_FILL_COLOR
    vertex_fill_color = DEFAULT_VERTEX_FILL_COLOR
    hvertex_fill_color = DEFAULT_HVERTEX_FILL_COLOR
    point_type = P_ROUND
    point_size = 10
    scale = 1.0
    show_label_names = True
    show_pose_labels = False

    def __init__(
        self,
        label=None,
        line_color=None,
        shape_type=None,
        flags=None,
        group_id=None,
        description=None,
        mask=None,
        visible=True,
        locked=False,
    ):
        self.label = label
        self.group_id = group_id
        self.points = []
        self.point_labels = []
        self.shared_vertex_ids = []
        self.shared_edge_ids = []
        self.fill = False
        self.selected = False
        self._shape_raw = None
        self._points_raw = []
        self._shape_type_raw = None
        self.shape_type = shape_type
        self.flags = flags
        self.description = description
        self.other_data = {}
        self.mask = mask
        self.visible = visible
        self.locked = bool(locked)
        self._mask_paint_cache = None

        self._highlightIndex = None
        self._highlightMode = self.NEAR_VERTEX
        self._highlightSettings = {
            self.NEAR_VERTEX: (4, self.P_ROUND),
            self.MOVE_VERTEX: (1.5, self.P_SQUARE),
        }

        self._closed = False

        if line_color is not None:
            # Override the class line_color attribute
            # with an object attribute. Currently this
            # is used for drawing the pending line a different color.
            self.line_color = line_color

    def is_locked(self) -> bool:
        """Return True if this shape is locked against geometry/label mutation."""
        if bool(getattr(self, "locked", False)):
            return True
        other = getattr(self, "other_data", None)
        if isinstance(other, dict) and bool(other.get("overlay_locked", False)):
            return True
        return False

    def setShapeRefined(self, shape_type, points, point_labels, mask=None):
        self._shape_raw = (self.shape_type, self.points, self.point_labels)
        self.shape_type = shape_type
        self.points = points
        self.point_labels = point_labels
        self.mask = mask
        self._mask_paint_cache = None

    def restoreShapeRaw(self):
        if self._shape_raw is None:
            return
        self.shape_type, self.points, self.point_labels = self._shape_raw
        self._shape_raw = None
        self._mask_paint_cache = None

    @property
    def shape_type(self):
        return self._shape_type

    @shape_type.setter
    def shape_type(self, value):
        if value is None:
            value = "polygon"
        if value not in [
            "polygon",
            "rectangle",
            "oriented_rectangle",
            "point",
            "line",
            "circle",
            "linestrip",
            "multipoints",
            "points",
            "mask",
        ]:
            raise ValueError("Unexpected shape_type: {}".format(value))
        self._shape_type = value

    def close(self):
        self._closed = True

    def polygonEditState(self) -> dict:
        return polygon_edit_state(self)

    def isCollapsedPolygon(self) -> bool:
        return is_collapsed_polygon(self)

    def isInferredPolygon(self) -> bool:
        return is_inferred_polygon(self)

    def collapsePolygon(self) -> bool:
        return collapse_polygon_shape(self)

    def restorePolygon(self) -> bool:
        return restore_polygon_shape(self)

    def markPolygonManual(self) -> bool:
        return mark_polygon_shape_manual(self)

    @staticmethod
    def _distinct_point_count(points) -> int:
        distinct = set()
        for pt in points or []:
            if hasattr(pt, "x") and hasattr(pt, "y") and callable(pt.x):
                distinct.add((round(float(pt.x()), 6), round(float(pt.y()), 6)))
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                distinct.add((round(float(pt[0]), 6), round(float(pt[1]), 6)))
        return len(distinct)

    def addPoint(self, point, label=1):
        if self.points and point == self.points[0]:
            if self.shape_type == "polygon" and (
                len(self.points) < 3 or self._distinct_point_count(self.points) < 3
            ):
                return
            self.close()
        else:
            self.points.append(point)
            self.point_labels.append(label)
            self.shared_vertex_ids.append(self._new_shared_vertex_id())
            self.shared_edge_ids.append("")

    def canAddPoint(self):
        return self.shape_type in ["polygon", "linestrip"]

    def popPoint(self):
        if self.points:
            point = self.points.pop()
            # Keep point labels aligned with points for prompt-driven shapes
            # (e.g. ai_polygon / ai_mask) so downstream model calls remain stable.
            if self.point_labels:
                try:
                    self.point_labels.pop()
                except Exception:
                    logger.debug("Failed to pop point label.", exc_info=True)
            if self.shared_vertex_ids:
                try:
                    self.shared_vertex_ids.pop()
                except Exception:
                    logger.debug("Failed to pop shared vertex id.", exc_info=True)
            if self.shared_edge_ids:
                try:
                    self.shared_edge_ids.pop()
                except Exception:
                    logger.debug("Failed to pop shared edge id.", exc_info=True)
            return point
        return None

    def insertPoint(self, i, point, label=1):
        self.points.insert(i, point)
        self.point_labels.insert(i, label)
        self.shared_vertex_ids.insert(i, self._new_shared_vertex_id())
        self.shared_edge_ids.insert(i, "")

    def removePoint(self, i):
        if not self.canAddPoint():
            logger.warning(
                "Cannot remove point from: shape_type=%r",
                self.shape_type,
            )
            return

        if self.shape_type == "polygon" and len(self.points) <= 3:
            logger.warning(
                "Cannot remove point from: shape_type=%r, len(points)=%d",
                self.shape_type,
                len(self.points),
            )
            return

        if self.shape_type == "linestrip" and len(self.points) <= 2:
            logger.warning(
                "Cannot remove point from: shape_type=%r, len(points)=%d",
                self.shape_type,
                len(self.points),
            )
            return
        if i < 0 or i >= len(self.points):
            return
        self.points.pop(i)
        if i < len(self.point_labels):
            self.point_labels.pop(i)
        if i < len(self.shared_vertex_ids):
            self.shared_vertex_ids.pop(i)
        if i < len(self.shared_edge_ids):
            self.shared_edge_ids.pop(i)

    def isClosed(self):
        return self._closed

    def setOpen(self):
        self._closed = False

    def find_polygon_center(self, points):
        n = len(points)
        x_sum = sum(p.x() for p in points)
        y_sum = sum(p.y() for p in points)
        x_center = x_sum / n
        y_center = y_sum / n
        return (x_center, y_center)

    def getRectFromLine(self, pt1, pt2):
        x1, y1 = pt1.x(), pt1.y()
        x2, y2 = pt2.x(), pt2.y()
        return QtCore.QRectF(x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _build_local_contour_path(contours):
        """Build a mask-local QPainterPath once for reuse across repaints."""
        if not contours or not _QT_AVAILABLE:
            return None
        path = QtGui.QPainterPath()
        for contour in contours:
            if len(contour) < 2:
                continue
            path.moveTo(float(contour[0, 1]), float(contour[0, 0]))
            for point in contour[1:]:
                path.lineTo(float(point[1]), float(point[0]))
        return path

    def _get_cached_mask_render_bundle(self, fill_rgba: tuple[int, int, int, int]):
        """Build or reuse cached mask QImage/QPixmap and contour QPainterPath."""
        mask_arr = np.asarray(self.mask)
        if mask_arr.ndim > 2:
            mask_arr = mask_arr[..., 0]
        mask_bool = mask_arr.astype(bool, copy=False)
        h, w = mask_bool.shape[:2]
        if h <= 0 or w <= 0:
            return None
        cache = getattr(self, "_mask_paint_cache", None)
        if (
            cache is not None
            and cache.get("mask_ref") is self.mask
            and cache.get("shape") == (h, w)
            and cache.get("fill_rgba") == fill_rgba
        ):
            return cache

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask_bool] = fill_rgba
        rgba = np.ascontiguousarray(rgba)
        qimage = QtGui.QImage(
            rgba.data,
            w,
            h,
            w * 4,
            QtGui.QImage.Format_RGBA8888,
        ).copy()
        qpixmap = (
            QtGui.QPixmap.fromImage(qimage)
            if QtGui.QGuiApplication.instance() is not None
            else None
        )

        # Reuse cached contours & QPainterPath if only fill_rgba (hover/selection) changed.
        if (
            cache is not None
            and cache.get("mask_ref") is self.mask
            and cache.get("shape") == (h, w)
        ):
            contours = cache["contours"]
            contour_path = cache.get("contour_path")
            if contour_path is None and contours:
                contour_path = self._build_local_contour_path(contours)
        else:
            contours = _find_mask_contours(mask_bool)
            contour_path = self._build_local_contour_path(contours)

        self._mask_paint_cache = {
            "mask_ref": self.mask,
            "shape": (h, w),
            "fill_rgba": fill_rgba,
            "qimage": qimage,
            "qpixmap": qpixmap,
            "contours": contours,
            "contour_path": contour_path,
        }
        return self._mask_paint_cache

    def _get_cached_mask_render(self, fill_rgba: tuple[int, int, int, int]):
        """Build or reuse cached (QImage, contour_arrays) for a mask shape."""
        bundle = self._get_cached_mask_render_bundle(fill_rgba)
        if bundle is None:
            return None, []
        return bundle["qimage"], bundle["contours"]

    def paint(self, painter, image_width=None, image_height=None):
        if not _QT_AVAILABLE:
            return
        if not self.visible or is_collapsed_polygon(self):
            return
        if self.mask is None and not self.points:
            return

        color = self.select_line_color if self.selected else self.line_color
        pen = QtGui.QPen(color)
        # Keep stroke width constant in screen pixels across zoom and HiDPI scales.
        pen.setWidthF(2.0 / max(float(self.scale or 1.0), 1e-6))
        if self.is_locked():
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        if self.mask is not None and self.points:
            fill_qcolor = self.select_fill_color if self.selected else self.fill_color
            fill_rgba = (
                tuple(fill_qcolor.getRgb())
                if fill_qcolor is not None
                else (0, 255, 0, 128)
            )
            bundle = self._get_cached_mask_render_bundle(fill_rgba)
            origin_x = float(self.points[0].x())
            origin_y = float(self.points[0].y())
            if bundle is not None:
                qpixmap = bundle.get("qpixmap")
                qimage = bundle.get("qimage")
                draw_x = int(round(origin_x))
                draw_y = int(round(origin_y))
                if qpixmap is not None and not qpixmap.isNull():
                    painter.drawPixmap(draw_x, draw_y, qpixmap)
                elif qimage is not None and not qimage.isNull():
                    painter.drawImage(draw_x, draw_y, qimage)

                contour_path = bundle.get("contour_path")
                if contour_path is not None and not contour_path.isEmpty():
                    painter.save()
                    painter.translate(origin_x, origin_y)
                    painter.drawPath(contour_path)
                    painter.restore()

        if self.points and self.shape_type != "mask":
            # reset the queue used to render per-vertex styling in this paint pass
            self._queued_vertices = []
            line_path = QtGui.QPainterPath()
            dummy_path = QtGui.QPainterPath()
            if self.shape_type == "rectangle":
                if len(self.points) == 2:
                    rectangle = self.getRectFromLine(*self.points)
                    line_path.addRect(rectangle)
                for i in range(len(self.points)):
                    self.drawVertex(dummy_path, i)
            elif self.shape_type == "oriented_rectangle":
                line_path.moveTo(self.points[0])
                for i, p in enumerate(self.points):
                    line_path.lineTo(p)
                    self.drawVertex(dummy_path, i)
                if len(self.points) >= 3 and (self.isClosed() or len(self.points) == 4):
                    line_path.lineTo(self.points[0])
            elif self.shape_type == "circle":
                if len(self.points) == 2:
                    rectangle = self.getCircleRectFromLine(self.points)
                    if rectangle is not None:
                        line_path.addEllipse(rectangle)
                for i in range(len(self.points)):
                    self.drawVertex(dummy_path, i)
            elif self.shape_type == "linestrip":
                line_path.moveTo(self.points[0])
                for i, p in enumerate(self.points):
                    line_path.lineTo(p)
                    self.drawVertex(dummy_path, i)
            elif self.shape_type == "points":
                point_labels = (
                    self.point_labels
                    if len(self.point_labels) == len(self.points)
                    else [1] * len(self.points)
                )
                for i, (_point, point_label) in enumerate(
                    zip(self.points, point_labels)
                ):
                    self.drawVertex(
                        dummy_path,
                        i,
                        is_negative=(point_label != 1),
                    )
            else:
                line_path.moveTo(self.points[0])
                is_keypoint_occluded = (
                    self.shape_type == "point"
                    and keypoint_visibility_from_shape_object(self)
                    == int(KeypointVisibility.OCCLUDED)
                )
                for i, p in enumerate(self.points):
                    line_path.lineTo(p)
                    self.drawVertex(
                        dummy_path,
                        i,
                        is_occluded=(is_keypoint_occluded and i == 0),
                    )
                if self.isClosed():
                    line_path.lineTo(self.points[0])

            painter.drawPath(line_path)
            if self.fill and self.mask is None:
                color = self.select_fill_color if self.selected else self.fill_color
                painter.fillPath(line_path, color)

            self._render_queued_vertices(painter)
            if self.shape_type == "point" and self.points:
                self._draw_vlm_review_halo(painter)

        # Draw the label badge near the shape when enabled.
        show_point_label = self.shape_type == "point" and bool(
            getattr(self, "show_pose_labels", False)
        )
        if self.label and (
            (
                bool(getattr(self, "show_label_names", True))
                and self.shape_type
                in {"polygon", "rectangle", "oriented_rectangle", "circle", "mask"}
            )
            or show_point_label
        ):
            self._draw_label(painter, image_width, image_height)

    def _draw_vlm_review_halo(self, painter) -> None:
        """Draw a dashed amber/coral review ring around unverified flagged VLM draft keypoints."""
        flags = getattr(self, "flags", None)
        if not isinstance(flags, dict):
            return
        if not bool(flags.get("vlm_needs_review")) or bool(
            flags.get("vlm_manual_verified")
        ):
            return
        if not self.points:
            return
        center = self.points[0]
        scale = max(float(self.scale or 1.0), 1e-6)
        ring_radius = max(4.0, (float(self.point_size) / scale) * 1.15)
        pen_width = max(1.0, 2.0 / scale)
        other = getattr(self, "other_data", None)
        reason_text = (
            str(other.get("vlm_review_reason") or "").lower()
            if isinstance(other, dict)
            else ""
        )
        # Coral red for inter-model disagreement; amber for low self-reported confidence.
        ring_color = (
            QtGui.QColor(239, 68, 68, 235)
            if "disagreement" in reason_text
            else QtGui.QColor(245, 158, 11, 235)
        )
        painter.save()
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            pen = QtGui.QPen(ring_color, pen_width)
            pen.setStyle(QtCore.Qt.DashLine)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(center, ring_radius, ring_radius)
        finally:
            painter.restore()

    def _format_canvas_label_text(self) -> str:
        flags = getattr(self, "flags", None) or {}
        is_ocr_shape = bool(flags.get("ocr"))
        raw_label = str(self.label or "")
        if (
            is_ocr_shape
            and self.description
            and raw_label.strip().lower() in {"ocr_text", "ocr"}
        ):
            compact = " ".join(str(self.description).split())
            text = f"{compact[:61]}..." if len(compact) > 64 else compact
        else:
            text = raw_label
        if self.group_id is not None:
            text = f"{text} ({self.group_id})"
        if (
            self.shape_type == "point"
            and bool(flags.get("vlm_draft"))
            and not bool(flags.get("vlm_manual_verified"))
        ):
            other = getattr(self, "other_data", None)
            raw_score = other.get("score") if isinstance(other, dict) else None
            if raw_score is not None:
                try:
                    sc = float(raw_score)
                    if math.isfinite(sc):
                        pct = int(round(max(0.0, min(1.0, sc)) * 100.0))
                        warn = " !" if bool(flags.get("vlm_needs_review")) else ""
                        text = f"{text} · {pct}%{warn}"
                except (TypeError, ValueError):
                    pass
            elif bool(flags.get("vlm_needs_review")):
                text = f"{text} !"
        if self.is_locked():
            text = f"{text} [Locked]"
        return text

    def _draw_label(self, painter, image_width, image_height):
        if self.shape_type == "point":
            if not self.points or not self.should_draw_label(image_width, image_height):
                return
            anchor_pt = self.points[0]
        else:
            bounding_rect = self.boundingRect()
            if (
                bounding_rect is None
                or not bounding_rect.isValid()
                or not self.should_draw_label(image_width, image_height)
            ):
                return
            anchor_pt = bounding_rect.topLeft()

        label_text = self._format_canvas_label_text()
        if not label_text:
            return

        painter.save()
        try:
            # Draw in constant logical screen pixels regardless of canvas zoom or DPI.
            anchor_screen = painter.transform().map(anchor_pt)
            painter.resetTransform()

            font = QtGui.QFont()
            font.setPixelSize(11)
            font.setBold(True)
            painter.setFont(font)
            metrics = QtGui.QFontMetricsF(font)
            text_w = max(
                float(metrics.horizontalAdvance(label_text)),
                float(metrics.boundingRect(label_text).width()),
            )
            text_h = max(float(metrics.height()), 12.0)
            pad_x = 6.0
            pad_y = 2.0
            pill_w = text_w + 2.0 * pad_x
            pill_h = text_h + 2.0 * pad_y

            x = float(anchor_screen.x())
            y = float(anchor_screen.y()) - pill_h - 3.0
            if y < 2.0:
                # Shape touches top edge: tuck badge cleanly inside its top-left.
                y = max(2.0, float(anchor_screen.y()) + 3.0)

            device = painter.device()
            if isinstance(device, (QtGui.QImage, QtGui.QPixmap)) and hasattr(
                device, "devicePixelRatioF"
            ):
                try:
                    dpr = max(1.0, float(device.devicePixelRatioF()))
                except Exception:
                    dpr = 1.0
                vp_w = float(painter.viewport().width()) / dpr
            else:
                vp_w = float(painter.viewport().width())
            if vp_w > pill_w + 4.0:
                x = max(2.0, min(x, vp_w - pill_w - 2.0))
            else:
                x = max(2.0, x)

            pill = QtCore.QRectF(x, y, pill_w, pill_h)

            accent = (
                QtGui.QColor(self.line_color)
                if self.line_color is not None
                else QtGui.QColor(0, 200, 0)
            )
            accent.setAlpha(230)
            bg = QtGui.QColor(18, 22, 28, 195)
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            painter.setBrush(QtGui.QBrush(bg))
            painter.setPen(QtGui.QPen(accent, 1.0))
            painter.drawRoundedRect(pill, 4.0, 4.0)

            painter.setPen(QtGui.QColor(255, 255, 255, 245))
            painter.drawText(
                pill.adjusted(pad_x, 0.0, -pad_x, 0.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                label_text,
            )
        finally:
            painter.restore()

    def should_draw_label(self, image_width, image_height):
        """Determine if the shape is large enough to draw its label."""
        if self.shape_type == "point":
            return bool(getattr(self, "show_pose_labels", False)) and bool(self.points)
        if not bool(getattr(self, "show_label_names", True)):
            return False
        if image_width is None or image_height is None:
            return False
        if image_width == 0 or image_height == 0:
            return False

        image_area = image_width * image_height
        if image_area == 0:
            return False

        shape_rect = self.boundingRect()
        if shape_rect is None:
            return False
        if self.selected or self.is_locked():
            return True
        if bool((getattr(self, "flags", None) or {}).get("ocr")):
            return shape_rect.width() > 4.0 and shape_rect.height() > 4.0
        shape_area = shape_rect.width() * shape_rect.height()
        min_area = image_area * 0.01
        return shape_area > min_area

    def drawVertex(self, path, i, is_negative=False, is_occluded=False):
        scale = max(float(self.scale or 1.0), 1e-6)
        d = self.point_size / scale
        shape = self.point_type
        point = self.points[i]
        if i == self._highlightIndex:
            render_overrides = dict(getattr(self, "_vertex_render_overrides", {}) or {})
            highlight_settings = (
                render_overrides.get("highlight_settings") or self._highlightSettings
            )
            size, shape = highlight_settings[self._highlightMode]
            d *= size
        if self._highlightIndex is not None:
            self._vertex_fill_color = self.hvertex_fill_color
        else:
            self._vertex_fill_color = self.vertex_fill_color
        if shape == self.P_SQUARE:
            path.addRect(point.x() - d / 2, point.y() - d / 2, d, d)
        elif shape == self.P_ROUND:
            path.addEllipse(point, d / 2.0, d / 2.0)
        else:
            raise ValueError(f"unsupported vertex shape: {shape!r}")
        if not hasattr(self, "_queued_vertices"):
            self._queued_vertices = []
        base_negative_color = getattr(
            self,
            "negative_vertex_fill_color",
            DEFAULT_NEG_VERTEX_FILL_COLOR,
        )
        self._queued_vertices.append(
            {
                "center": QtCore.QPointF(point),
                "diameter": d,
                "shape": shape,
                "fill_color": QtGui.QColor(
                    base_negative_color if is_negative else self._vertex_fill_color
                ),
                "highlighted": i == self._highlightIndex,
                "negative": is_negative,
                "occluded": bool(is_occluded),
            }
        )

    def _render_queued_vertices(self, painter):
        if not getattr(self, "_queued_vertices", None):
            return

        render_overrides = dict(getattr(self, "_vertex_render_overrides", {}) or {})
        glow_scale = max(0.1, float(render_overrides.get("glow_scale", 1.75)))
        halo_scale = max(0.1, float(render_overrides.get("halo_scale", 1.1)))
        glow_alpha_mult = max(
            0.0, min(1.0, float(render_overrides.get("glow_alpha_mult", 1.0)))
        )
        halo_alpha_mult = max(
            0.0, min(1.0, float(render_overrides.get("halo_alpha_mult", 1.0)))
        )
        inner_alpha_mult = max(
            0.0, min(1.0, float(render_overrides.get("inner_alpha_mult", 1.0)))
        )
        highlight_lighter = max(
            100, int(render_overrides.get("highlight_lighter", 130))
        )

        original_pen = QtGui.QPen(painter.pen())
        original_brush = QtGui.QBrush(painter.brush())

        for vertex in self._queued_vertices:
            center = vertex["center"]
            radius = vertex["diameter"] / 2.0
            fill_color = QtGui.QColor(vertex["fill_color"])
            if vertex["highlighted"]:
                # brighten the base color a bit for highlighted points
                fill_color = fill_color.lighter(highlight_lighter)

            if vertex.get("occluded", False):
                painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
                safe_scale = max(float(self.scale or 1.0), 1e-6)
                outline_width = max(1, int(round(1.4 / safe_scale)))
                outline_color = QtGui.QColor(fill_color).darker(160)
                outline_pen = QtGui.QPen(outline_color, outline_width)
                outline_pen.setCapStyle(QtCore.Qt.RoundCap)
                outline_pen.setJoinStyle(QtCore.Qt.RoundJoin)
                outline_pen.setStyle(QtCore.Qt.DotLine)

                painter.setPen(outline_pen)
                painter.setBrush(QtCore.Qt.NoBrush)
                if vertex["shape"] == self.P_ROUND:
                    painter.drawEllipse(center, radius, radius)
                else:
                    side = radius * 2
                    rect = QtCore.QRectF(
                        center.x() - radius,
                        center.y() - radius,
                        side,
                        side,
                    )
                    corner_radius = radius * 0.35
                    painter.drawRoundedRect(rect, corner_radius, corner_radius)

                cross_pen = QtGui.QPen(outline_color, outline_width)
                cross_pen.setCapStyle(QtCore.Qt.RoundCap)
                painter.setPen(cross_pen)
                d = radius * 0.85
                painter.drawLine(
                    QtCore.QPointF(center.x() - d, center.y() - d),
                    QtCore.QPointF(center.x() + d, center.y() + d),
                )
                painter.drawLine(
                    QtCore.QPointF(center.x() - d, center.y() + d),
                    QtCore.QPointF(center.x() + d, center.y() - d),
                )

                if vertex["highlighted"]:
                    halo_color = QtGui.QColor(255, 255, 255, 180)
                    halo_color.setAlpha(
                        max(0, min(255, int(halo_color.alpha() * halo_alpha_mult)))
                    )
                    halo_pen = QtGui.QPen(halo_color, outline_width)
                    halo_pen.setCapStyle(QtCore.Qt.RoundCap)
                    halo_pen.setJoinStyle(QtCore.Qt.RoundJoin)
                    halo_pen.setStyle(QtCore.Qt.DotLine)
                    painter.setPen(halo_pen)
                    painter.setBrush(QtCore.Qt.NoBrush)
                    halo_radius = radius * glow_scale
                    if vertex["shape"] == self.P_ROUND:
                        painter.drawEllipse(center, halo_radius, halo_radius)
                    else:
                        side = halo_radius * 2
                        rect = QtCore.QRectF(
                            center.x() - halo_radius,
                            center.y() - halo_radius,
                            side,
                            side,
                        )
                        painter.drawRoundedRect(
                            rect, halo_radius * 0.35, halo_radius * 0.35
                        )
                continue

            glow_radius = radius * glow_scale
            glow = QtGui.QRadialGradient(center, glow_radius)
            glow_color = QtGui.QColor(fill_color)
            glow_color.setAlpha(
                max(
                    0,
                    min(
                        255,
                        int(min(fill_color.alpha() + 80, 255) * glow_alpha_mult),
                    ),
                )
            )
            transparent_color = QtGui.QColor(fill_color)
            transparent_color.setAlpha(0)
            glow.setColorAt(0.0, glow_color)
            glow.setColorAt(1.0, transparent_color)

            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

            painter.setBrush(QtGui.QBrush(glow))
            painter.setPen(QtCore.Qt.NoPen)
            if vertex["shape"] == self.P_ROUND:
                painter.drawEllipse(center, glow_radius, glow_radius)
            else:
                side = glow_radius * 2
                rect = QtCore.QRectF(
                    center.x() - glow_radius,
                    center.y() - glow_radius,
                    side,
                    side,
                )
                painter.drawRoundedRect(rect, glow_radius * 0.35, glow_radius * 0.35)

            accent = QtGui.QRadialGradient(center, radius)
            accent.setColorAt(0.0, fill_color.lighter(160))
            accent.setColorAt(0.65, fill_color)
            accent.setColorAt(1.0, fill_color.darker(140))

            outline_color = fill_color.darker(160)
            safe_scale = max(float(self.scale or 1.0), 1e-6)
            outline_width = max(1, int(round(1.2 / safe_scale)))
            painter.setBrush(QtGui.QBrush(accent))
            painter.setPen(QtGui.QPen(outline_color, outline_width))

            if vertex["shape"] == self.P_ROUND:
                painter.drawEllipse(center, radius, radius)
            else:
                side = radius * 2
                rect = QtCore.QRectF(
                    center.x() - radius,
                    center.y() - radius,
                    side,
                    side,
                )
                corner_radius = radius * 0.35
                painter.drawRoundedRect(rect, corner_radius, corner_radius)

            inner_radius = radius * 0.35
            inner_color = QtGui.QColor(255, 255, 255, 220)
            if vertex["negative"]:
                inner_color = fill_color.lighter(180)
            inner_color.setAlpha(
                max(0, min(255, int(inner_color.alpha() * inner_alpha_mult)))
            )

            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(inner_color)
            if vertex["shape"] == self.P_ROUND:
                painter.drawEllipse(center, inner_radius, inner_radius)
            else:
                side = inner_radius * 2
                rect = QtCore.QRectF(
                    center.x() - inner_radius,
                    center.y() - inner_radius,
                    side,
                    side,
                )
                painter.drawRoundedRect(rect, inner_radius * 0.35, inner_radius * 0.35)

            if vertex["highlighted"]:
                halo_color = QtGui.QColor(255, 255, 255, 180)
                halo_color.setAlpha(
                    max(0, min(255, int(halo_color.alpha() * halo_alpha_mult)))
                )
                halo_pen = QtGui.QPen(halo_color, outline_width)
                halo_pen.setCapStyle(QtCore.Qt.RoundCap)
                halo_pen.setJoinStyle(QtCore.Qt.RoundJoin)
                halo_pen.setStyle(QtCore.Qt.DotLine)
                painter.setPen(halo_pen)
                painter.setBrush(QtCore.Qt.NoBrush)
                halo_radius = glow_radius * halo_scale
                if vertex["shape"] == self.P_ROUND:
                    painter.drawEllipse(center, halo_radius, halo_radius)
                else:
                    side = halo_radius * 2
                    rect = QtCore.QRectF(
                        center.x() - halo_radius,
                        center.y() - halo_radius,
                        side,
                        side,
                    )
                    painter.drawRoundedRect(
                        rect, halo_radius * 0.35, halo_radius * 0.35
                    )

        painter.setPen(original_pen)
        painter.setBrush(original_brush)
        self._queued_vertices = []

    def nearestVertex(self, point, epsilon):
        min_distance = float("inf")
        min_i = None
        for i, p in enumerate(self.points):
            dist = utils.distance(p - point)
            if dist <= epsilon and dist < min_distance:
                min_distance = dist
                min_i = i
        return min_i

    def nearestEdge(self, point, epsilon):
        min_distance = float("inf")
        post_i = None
        for i in range(len(self.points)):
            line = [self.points[i - 1], self.points[i]]
            dist = utils.distancetoline(point, line)
            if dist <= epsilon and dist < min_distance:
                min_distance = dist
                post_i = i
        return post_i

    def project_point_to_edge(self, point, edge_index):
        if not self.points or len(self.points) < 2:
            return None
        try:
            index = int(edge_index)
        except Exception:
            return None
        if index < 0 or index >= len(self.points):
            return None
        start = self.points[index - 1]
        end = self.points[index]
        dx = float(end.x()) - float(start.x())
        dy = float(end.y()) - float(start.y())
        length_sq = (dx * dx) + (dy * dy)
        if length_sq <= 1e-12:
            return QtCore.QPointF(start)
        px = float(point.x()) - float(start.x())
        py = float(point.y()) - float(start.y())
        t = max(0.0, min(1.0, ((px * dx) + (py * dy)) / length_sq))
        return QtCore.QPointF(
            float(start.x()) + (t * dx),
            float(start.y()) + (t * dy),
        )

    def nearest_boundary_feature(self, point, epsilon):
        vertex_index = self.nearestVertex(point, epsilon)
        if vertex_index is not None:
            vertex = self.points[int(vertex_index)]
            return {
                "kind": "vertex",
                "index": int(vertex_index),
                "point": QtCore.QPointF(vertex),
            }
        edge_index = self.nearestEdge(point, epsilon)
        if edge_index is None:
            return None
        projected = self.project_point_to_edge(point, edge_index)
        if projected is None:
            return None
        return {
            "kind": "edge",
            "index": int(edge_index),
            "point": projected,
        }

    def containsPoint(self, point):
        if not self.visible or is_collapsed_polygon(self):
            return False
        if self.mask is not None:
            if not self.points:
                return False
            mask_arr = np.asarray(self.mask)
            if mask_arr.size == 0 or mask_arr.ndim < 2:
                return False
            if mask_arr.ndim > 2:
                mask_arr = np.any(mask_arr > 0, axis=tuple(range(2, mask_arr.ndim)))
            dx = float(point.x()) - float(self.points[0].x())
            dy = float(point.y()) - float(self.points[0].y())
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return False
            y = int(round(dy))
            x = int(round(dx))
            if y < 0 or y >= mask_arr.shape[0] or x < 0 or x >= mask_arr.shape[1]:
                return False
            return bool(mask_arr[y, x])

        path = self.makePath()
        if not path:
            return False
        return path.contains(point)

    def getCircleRectFromLine(self, line):
        """Computes parameters to draw with `QPainterPath::addEllipse`"""
        if len(line) != 2:
            return None
        (c, point) = line
        r = line[0] - line[1]
        d = math.sqrt(math.pow(r.x(), 2) + math.pow(r.y(), 2))
        rectangle = QtCore.QRectF(c.x() - d, c.y() - d, 2 * d, 2 * d)
        return rectangle

    def makePath(self):
        if not self.visible or is_collapsed_polygon(self):
            return None
        if self.shape_type in ["rectangle", "mask"]:
            path = QtGui.QPainterPath()
            if len(self.points) == 2:
                rectangle = self.getRectFromLine(*self.points)
                path.addRect(rectangle)
            elif self.shape_type == "mask" and self.mask is not None and self.points:
                h, w = self.mask.shape[:2]
                path.addRect(
                    QtCore.QRectF(
                        self.points[0].x(), self.points[0].y(), float(w), float(h)
                    )
                )
            return path  # Return path even if it's empty
        elif self.shape_type == "circle":
            path = QtGui.QPainterPath()
            if len(self.points) == 2:
                rectangle = self.getCircleRectFromLine(self.points)
                if rectangle is not None:
                    path.addEllipse(rectangle)
            return path  # Return path even if it's empty
        elif self.shape_type == "oriented_rectangle":
            if not self.points:
                return None
            path = QtGui.QPainterPath(self.points[0])
            for p in self.points[1:]:
                path.lineTo(p)
            if len(self.points) >= 3:
                path.closeSubpath()
            return path
        else:
            if not self.points:
                return None  # Return None if no points for other shape types
            path = QtGui.QPainterPath(self.points[0])
            for p in self.points[1:]:
                path.lineTo(p)
            return path

    def boundingRect(self):
        if is_collapsed_polygon(self):
            return None
        path = self.makePath()
        if path:
            return path.boundingRect()
        return None

    def moveBy(self, offset):
        self.points = [p + offset for p in self.points]

    def moveVertexBy(self, i, offset):
        self.points[i] = self.points[i] + offset

    @staticmethod
    def _new_shared_vertex_id():
        return uuid.uuid4().hex

    def _ensure_shared_vertex_ids(self):
        while len(self.shared_vertex_ids) < len(self.points):
            self.shared_vertex_ids.append(self._new_shared_vertex_id())
        if len(self.shared_vertex_ids) > len(self.points):
            self.shared_vertex_ids = self.shared_vertex_ids[: len(self.points)]

    def _ensure_shared_edge_ids(self):
        while len(self.shared_edge_ids) < len(self.points):
            self.shared_edge_ids.append("")
        if len(self.shared_edge_ids) > len(self.points):
            self.shared_edge_ids = self.shared_edge_ids[: len(self.points)]

    def shared_vertex_id(self, i):
        self._ensure_shared_vertex_ids()
        if i < 0 or i >= len(self.shared_vertex_ids):
            return None
        return self.shared_vertex_ids[i]

    def set_shared_vertex_id(self, i, vertex_id):
        self._ensure_shared_vertex_ids()
        if i < 0 or i >= len(self.shared_vertex_ids):
            return
        self.shared_vertex_ids[i] = str(vertex_id or "")

    def shared_edge_id(self, i):
        self._ensure_shared_edge_ids()
        if i < 0 or i >= len(self.shared_edge_ids):
            return None
        return self.shared_edge_ids[i]

    def set_shared_edge_id(self, i, edge_id):
        self._ensure_shared_edge_ids()
        if i < 0 or i >= len(self.shared_edge_ids):
            return
        self.shared_edge_ids[i] = str(edge_id or "")

    def share_edge_with(self, i, other_shape, other_index):
        self._ensure_shared_edge_ids()
        if other_shape is None:
            return None
        try:
            other_shape._ensure_shared_edge_ids()
        except Exception:
            return None
        if i < 0 or i >= len(self.points):
            return None
        if other_index < 0 or other_index >= len(other_shape.points):
            return None
        edge_id = self.shared_edge_id(i) or other_shape.shared_edge_id(other_index)
        if not edge_id:
            edge_id = self._new_shared_vertex_id()
        edge_id = str(edge_id)
        self.set_shared_edge_id(i, edge_id)
        other_shape.set_shared_edge_id(other_index, edge_id)
        return edge_id

    def share_vertex_with(self, i, other_shape, other_index):
        self._ensure_shared_vertex_ids()
        if other_shape is None:
            return None
        try:
            other_shape._ensure_shared_vertex_ids()
        except Exception:
            return None
        if i < 0 or i >= len(self.points):
            return None
        if other_index < 0 or other_index >= len(other_shape.points):
            return None
        shared_id = self.shared_vertex_id(i) or other_shape.shared_vertex_id(
            other_index
        )
        if not shared_id:
            shared_id = self._new_shared_vertex_id()
        shared_id = str(shared_id)
        self.set_shared_vertex_id(i, shared_id)
        other_shape.set_shared_vertex_id(other_index, shared_id)
        shared_point = QtCore.QPointF(other_shape.points[other_index])
        self.points[i] = QtCore.QPointF(shared_point)
        other_shape.points[other_index] = QtCore.QPointF(shared_point)
        return shared_id

    def edge_points(self, edge_index):
        """Return copied endpoints for the requested polygon edge."""
        if not self.points or len(self.points) < 2:
            return None
        try:
            index = int(edge_index)
        except Exception:
            return None
        if index < 0 or index >= len(self.points):
            return None
        start = self.points[index - 1]
        end = self.points[index]
        return QtCore.QPointF(start), QtCore.QPointF(end)

    def adjoining_polygon_seed(self, edge_index=None):
        """Create an open polygon seeded from an existing edge."""
        if str(self.shape_type or "").lower() != "polygon":
            return None
        if edge_index is None:
            return None
        edge_points = self.edge_points(edge_index)
        if edge_points is None:
            return None
        seed = Shape(
            label=None,
            line_color=self.line_color,
            shape_type="polygon",
            visible=bool(getattr(self, "visible", True)),
        )
        seed.points = [QtCore.QPointF(point) for point in edge_points]
        seed.point_labels = [1, 1]
        prev_index = (int(edge_index) - 1) % len(self.points)
        start_vertex_id = self.shared_vertex_id(prev_index)
        end_vertex_id = self.shared_vertex_id(int(edge_index))
        if start_vertex_id or end_vertex_id:
            seed.shared_vertex_ids = [
                str(start_vertex_id or ""),
                str(end_vertex_id or ""),
            ]
        boundary_edge_id = self.shared_edge_id(edge_index)
        if boundary_edge_id:
            seed.shared_edge_ids = ["", str(boundary_edge_id)]
        seed.fill = bool(getattr(self, "fill", False))
        seed.selected = False
        return seed

    def highlightVertex(self, i, action):
        self._highlightIndex = i
        self._highlightMode = action

    def highlightClear(self):
        self._highlightIndex = None

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k in ("_mask_paint_cache", "_sam_mask_paint_cache"):
                setattr(result, k, None)
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

    def copy(self):
        return copy.deepcopy(self)

    def __len__(self):
        return len(self.points)

    def __getitem__(self, key):
        return self.points[key]

    def __setitem__(self, key, value):
        self.points[key] = value

    def __hash__(self):
        # Hash based on label, shape_type, and points
        return hash(
            (self.label, self.shape_type, tuple((p.x(), p.y()) for p in self.points))
        )

    def calculate_iou(self, other):
        """
        Calculate the Intersection over Union (IoU) between two polygons.

        Args:
            other (Shape): The other shape to compare with.

        Returns:
            float: IoU value between the two polygons.
        """
        # Check if the shapes are polygons
        if self.shape_type != "polygon" or other.shape_type != "polygon":
            raise ValueError("Both shapes must be polygons to calculate IoU.")

        # Convert the vertices to Shapely Polygon objects
        from shapely.geometry import Polygon

        poly1 = Polygon([(p.x(), p.y()) for p in self.points])
        poly2 = Polygon([(p.x(), p.y()) for p in other.points])
        # Check if the polygons are valid
        if not poly1.is_valid:
            poly1 = poly1.buffer(0)  # Attempt to fix self-intersections

        if not poly2.is_valid:
            poly2 = poly2.buffer(0)  # Attempt to fix self-intersections

        # Calculate intersection area
        intersection_area = poly1.intersection(poly2).area

        # Calculate union area
        union_area = poly1.union(poly2).area

        # Calculate IoU
        if union_area == 0:
            iou = 0  # Set the IOU to 0 if the union area is zero
        else:
            iou = intersection_area / union_area

        return iou

    def __eq__(self, other, epsilon=1e-1, iou_threshold=0.90):
        """
        Test if two shapes are equal or similar.

        Args:
            other (Shape): The other shape to compare with.
            epsilon (float): Tolerance for comparing point coordinates.
            iou_threshold (float): Threshold for considering IoU as a match.

        Returns:
            bool: True if the shapes are equal or similar, False otherwise.
        """
        if self is other:
            return True
        # Check if the other object is None
        if other is None:
            return False

        # Check if the other object is not an instance of the Shape class
        if not isinstance(other, Shape):
            return False

        # Check if the shapes have the same type
        if self.shape_type != other.shape_type:
            return False

        # Check cheap O(1) properties before invoking Shapely IoU.
        if len(self.points) != len(other.points):
            return False

        if self.label != other.label or self._closed != other._closed:
            return False

        # Check if each pair of points are similar within the epsilon tolerance.
        for point_self, point_other in zip(self.points, other.points):
            x_self, y_self = point_self.x(), point_self.y()
            x_other, y_other = point_other.x(), point_other.y()
            distance = ((x_self - x_other) ** 2 + (y_self - y_other) ** 2) ** 0.5
            if distance > epsilon:
                return False

        # If shapes are polygons with >= 4 vertices, also check IoU.
        if self.shape_type == "polygon":
            if len(self.points) >= 4 and len(other.points) >= 4:
                iou = self.calculate_iou(other)
                if iou < iou_threshold:
                    return False

        # If all checks passed, return True
        return True


class MultipoinstShape(Shape):
    """
    Modified from
    https://github.com/originlake/labelme-with-segment-anything/blob/main/labelme/shape.py
    """

    positive_vertex_fill_color = DEFAULT_VERTEX_FILL_COLOR
    negative_vertex_fill_color = DEFAULT_NEG_VERTEX_FILL_COLOR

    def __init__(
        self,
    ):
        super().__init__()
        self.labels = []
        self.shape_type = "multipoints"

    def addPoint(self, point, is_positive=True):
        if not self.points or point != self.points[0]:
            self.points.append(point)
            self.labels.append(is_positive)

    def canAddPoint(self):
        return True

    def popPoint(self):
        if self.points:
            self.labels.pop()
            return self.points.pop()
        return None

    def removePoint(self, i):
        if len(self.points) <= 1:
            logger.warning(
                "Cannot remove point from: shape_type=%r, len(points)=%d",
                self.shape_type,
                len(self.points),
            )
            return
        self.labels.pop(i)
        self.points.pop(i)

    def paint(self, painter, image_width=None, image_height=None):
        if self.points:
            dummy_path = QtGui.QPainterPath()
            original_vertex_color = QtGui.QColor(self.vertex_fill_color)
            self._queued_vertices = []

            for i, is_positive in enumerate(self.labels):
                if is_positive:
                    self.vertex_fill_color = QtGui.QColor(
                        self.positive_vertex_fill_color
                    )
                    self.drawVertex(dummy_path, i, is_negative=False)
                else:
                    # keep the current vertex color for glow, but mark as negative
                    self.vertex_fill_color = QtGui.QColor(
                        self.negative_vertex_fill_color
                    )
                    self.drawVertex(dummy_path, i, is_negative=True)

            self.vertex_fill_color = original_vertex_color
            self._render_queued_vertices(painter)
            if self.shape_type == "point" and self.points:
                self._draw_vlm_review_halo(painter)

    def highlightClear(self):
        """Clear the highlighted point"""
        # self._highlightIndex = None
        pass


class MaskShape(MultipoinstShape):
    """
    Modified from
    https://github.com/originlake/labelme-with-segment-anything/blob/main/labelme/shape.py
    """

    mask_color = np.array([0, 0, 255, 64], np.uint8)
    boundary_color = np.array([0, 0, 255, 128], np.uint8)
    _boundary_kernel = np.ones((5, 5), dtype=np.uint8)

    def __init__(self, label=None, group_id=None, flags=None, description=None):
        super().__init__()
        self.label = label
        self.group_id = group_id
        self.fill = False
        self.selected = False
        self.flags = flags
        self.description = description
        self.other_data = {}
        self.rgba_mask = None
        self.mask = None
        self.logits = None
        self.scale = 1
        self.points = []
        self.shape_type = "mask"
        self._sam_mask_paint_cache = None

    def setScaleMask(self, scale, mask):
        self.scale = scale
        self.mask = mask
        self._sam_mask_paint_cache = None

    def _get_cached_sam_mask_render(self):
        """Build or reuse cached (QImage, QPixmap) for a SAM preview mask."""
        if self.mask is None or not _QT_AVAILABLE:
            return None
        mask_arr = np.asarray(self.mask)
        if mask_arr.ndim > 2:
            mask_arr = mask_arr[..., 0]
        if mask_arr.ndim != 2 or mask_arr.size == 0:
            return None

        try:
            scale_val = float(self.scale)
        except (TypeError, ValueError):
            scale_val = 1.0
        if not np.isfinite(scale_val) or scale_val <= 0.0:
            scale_val = 1.0

        mask_color_arr = np.asarray(self.mask_color, dtype=np.uint8).ravel()[:4]
        boundary_color_arr = np.asarray(self.boundary_color, dtype=np.uint8).ravel()[:4]
        mask_color_key = tuple(int(v) for v in mask_color_arr)
        boundary_color_key = tuple(int(v) for v in boundary_color_arr)

        cache = getattr(self, "_sam_mask_paint_cache", None)
        if (
            cache is not None
            and cache.get("mask_ref") is self.mask
            and cache.get("shape") == mask_arr.shape
            and cache.get("scale") == scale_val
            and cache.get("mask_color") == mask_color_key
            and cache.get("boundary_color") == boundary_color_key
        ):
            return cache

        mask_u8 = np.where(mask_arr > 0, np.uint8(255), np.uint8(0))
        if abs(scale_val - 1.0) > 1e-6:
            inv_scale = 1.0 / scale_val
            mask_u8 = cv2.resize(
                mask_u8,
                None,
                fx=inv_scale,
                fy=inv_scale,
                interpolation=cv2.INTER_NEAREST,
            )

        h, w = mask_u8.shape[:2]
        if (
            self.rgba_mask is not None
            and self.rgba_mask.shape == (h, w, 4)
            and self.rgba_mask.dtype == np.uint8
        ):
            self.rgba_mask.fill(0)
        else:
            self.rgba_mask = np.zeros((h, w, 4), dtype=np.uint8)

        x, y, bw, bh = cv2.boundingRect(mask_u8)
        if bw > 0 and bh > 0:
            # Pad by the 5x5 kernel radius so ROI erosion matches full-frame erosion exactly.
            x0 = max(0, x - 2)
            y0 = max(0, y - 2)
            x1 = min(w, x + bw + 2)
            y1 = min(h, y + bh + 2)
            roi_mask = mask_u8[y0:y1, x0:x1]
            roi_rgba = self.rgba_mask[y0:y1, x0:x1]
            fg = roi_mask > 128
            roi_rgba[fg] = mask_color_arr
            eroded = cv2.erode(roi_mask, self._boundary_kernel, iterations=1)
            roi_rgba[fg & (eroded <= 128)] = boundary_color_arr

        self.rgba_mask = np.ascontiguousarray(self.rgba_mask)
        qimage = QtGui.QImage(
            self.rgba_mask.data,
            w,
            h,
            w * 4,
            QtGui.QImage.Format_RGBA8888,
        ).copy()
        qpixmap = (
            QtGui.QPixmap.fromImage(qimage)
            if QtGui.QGuiApplication.instance() is not None
            else None
        )
        self._sam_mask_paint_cache = {
            "mask_ref": self.mask,
            "shape": mask_arr.shape,
            "scale": scale_val,
            "mask_color": mask_color_key,
            "boundary_color": boundary_color_key,
            "qimage": qimage,
            "qpixmap": qpixmap,
        }
        return self._sam_mask_paint_cache

    def getQImageMask(
        self,
    ):
        bundle = self._get_cached_sam_mask_render()
        if bundle is None:
            return None
        return bundle["qimage"]

    def paint(self, painter, image_width=None, image_height=None):
        if not self.visible or not _QT_AVAILABLE:
            return
        bundle = self._get_cached_sam_mask_render()
        if bundle is None:
            return
        qpixmap = bundle.get("qpixmap")
        if qpixmap is not None and not qpixmap.isNull():
            painter.drawPixmap(QtCore.QPoint(0, 0), qpixmap)
            return
        qimage = bundle.get("qimage")
        if qimage is not None and not qimage.isNull():
            painter.drawImage(QtCore.QPoint(0, 0), qimage)

    def toPolygons(
        self,
        epsilon=2.0,
        merge_contours=False,
        *,
        fill_holes=True,
        bbox=None,
    ):
        if self.mask is None:
            return []

        mask = np.asarray(self.mask)
        if mask.ndim != 2:
            mask = mask[..., 0]
        height, width = mask.shape[:2]
        if height <= 0 or width <= 0:
            return []

        pad = 2  # accounts for the 5x5 morphology kernel radius
        if bbox is not None:
            bx0, by0, bx1, by1 = (
                int(bbox[0]),
                int(bbox[1]),
                int(bbox[2]),
                int(bbox[3]),
            )
            bx0 = max(0, min(width, bx0))
            by0 = max(0, min(height, by0))
            bx1 = max(0, min(width, bx1))
            by1 = max(0, min(height, by1))
            if bx1 <= bx0 or by1 <= by0:
                return []
            x0 = max(0, bx0 - pad)
            y0 = max(0, by0 - pad)
            x1 = min(width, bx1 + pad)
            y1 = min(height, by1 + pad)
            sub = mask[y0:y1, x0:x1]
            if sub.dtype == np.bool_:
                cropped = np.ascontiguousarray(sub).view(np.uint8)
            else:
                cropped = np.ascontiguousarray(sub > 0).view(np.uint8)
            if not cropped.any():
                return []
        else:
            if mask.dtype == np.bool_:
                mask_uint8 = np.ascontiguousarray(mask).view(np.uint8)
            elif mask.dtype == np.uint8:
                mask_uint8 = np.ascontiguousarray(mask)
            else:
                mask_uint8 = np.ascontiguousarray(mask > 0).view(np.uint8)

            # Crop to the non-zero region to reduce contour/morphology work.
            # boundingRect accepts a binary image directly and avoids materializing
            # the full list of foreground points for every CUTIE frame.
            x, y, w, h = cv2.boundingRect(mask_uint8)
            if w <= 0 or h <= 0:
                return []
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(width, x + w + pad)
            y1 = min(height, y + h + pad)
            cropped = mask_uint8[y0:y1, x0:x1]

        if fill_holes:
            # Fill small holes inside the mask. Callers with mutually exclusive
            # instance masks can disable this because closing may reconnect or
            # expand contours across an intentional instance boundary.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            contour_mask = cv2.morphologyEx(cropped, cv2.MORPH_CLOSE, kernel)
        else:
            contour_mask = cropped

        # Find the contours of the prepared mask.
        contours, _ = cv2.findContours(
            contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        shapes = []
        if len(contours) == 0:
            return shapes

        if merge_contours:
            # Merge all the contours into a single contour
            merged_contour = np.concatenate(contours)
            merged_contour = cv2.approxPolyDP(merged_contour, epsilon, True)
            merged_contour = merged_contour[:, 0, :].astype(np.float32)
        else:
            # Find the contour with the largest area
            largest_contour = max(contours, key=cv2.contourArea)

            # Approximate the largest contour using Douglas-Peucker algorithm
            approximated_contour = cv2.approxPolyDP(largest_contour, epsilon, True)

            merged_contour = approximated_contour[:, 0, :].astype(np.float32)

        # Offset by crop origin and scale back if needed.
        merged_contour[:, 0] += float(x0)
        merged_contour[:, 1] += float(y0)
        scale = float(self.scale) if getattr(self, "scale", 1) else 1.0
        merged_contour = merged_contour / scale

        # Create a Shape object from the merged contour
        shape = Shape(
            shape_type="polygon",
            label=self.label,
            group_id=self.group_id,
            flags=self.flags,
            description=self.description,
        )
        # Preserve any metadata stored on the mask (e.g., detection scores, track ids).
        shape.other_data = dict(self.other_data)
        shape.points = [QtCore.QPointF(float(x), float(y)) for x, y in merged_contour]
        shape.point_labels = [1] * len(shape.points)
        shape.shared_vertex_ids = [""] * len(shape.points)
        shape.shared_edge_ids = [""] * len(shape.points)
        shape.close()
        self.points = shape.points
        shapes.append(shape)
        return shapes
