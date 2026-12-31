"""Painting, live preview, crosshair, zoom/transform, and sizing mixin for Canvas."""

from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtGui

from annolid.gui.qt_compat import painter_render_hint
from annolid.gui.shape import MultipoinstShape, Shape
from annolid.gui.widgets.ai_polygon_helpers import (
    mask_bbox as _ai_mask_bbox,
    normalize_ai_polygon_points as _ai_normalize,
    polygon_from_refined_mask as _ai_polygon_from_mask,
    predict_ai_polygon_points as _ai_predict,
    simplify_ai_polygon_points as _ai_simplify,
)
from annolid.utils.logger import logger

__all__ = [
    "CanvasPaintingMixin",
]


class CanvasPaintingMixin:
    """Painting, live AI/shape previews, coordinate transforms, and sizing for Canvas."""

    # ------------------------------------------------------------------
    # Live preview & AI prompt preview helpers
    # ------------------------------------------------------------------
    def _paint_ai_polygon_preview(self, painter) -> None:
        if self.current is None:
            return
        drawing_shape = self.current.copy()
        try:
            if not self._ensure_ai_model_initialized():
                logger.error(
                    "AI polygon model is not initialized; skipping prediction."
                )
                return
            prompt_points = [[point.x(), point.y()] for point in drawing_shape.points]
            point_labels = list(drawing_shape.point_labels or [])
            try:
                pixmap_key = (
                    int(self.pixmap.cacheKey())
                    if self.pixmap is not None and not self.pixmap.isNull()
                    else None
                )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed to read pixmap cacheKey for AI preview: %s", exc)
                pixmap_key = None
            cache_key = (
                tuple(
                    (round(float(x), 3), round(float(y), 3)) for x, y in prompt_points
                ),
                tuple(int(v) for v in point_labels),
                id(getattr(self, "_ai_model", None)),
                pixmap_key,
            )
            cache = getattr(self, "_ai_polygon_preview_cache", None)
            if cache is not None and cache[0] == cache_key:
                normalized_points = cache[1]
            else:
                normalized_points = self._predict_ai_polygon_points(
                    prompt_points=prompt_points,
                    point_labels=point_labels,
                )
                self._ai_polygon_preview_cache = (cache_key, list(normalized_points))
            if len(normalized_points) > 2:
                drawing_shape.setShapeRefined(
                    shape_type="polygon",
                    points=normalized_points,
                    point_labels=[1] * len(normalized_points),
                )
                drawing_shape.fill = self.fillDrawing()
                drawing_shape.paint(painter)
        except Exception as e:
            logger.warning(f"AI polygon prediction failed: {e}")

    def _paint_ai_mask_preview(self, painter) -> None:
        if self.current is None:
            return
        drawing_shape = self.current.copy()
        if len(self.line.points) < 2:
            return
        preview_label = (
            self.line.point_labels[1]
            if len(getattr(self.line, "point_labels", ()) or ()) >= 2
            else 1
        )
        drawing_shape.addPoint(
            point=self.line.points[1],
            label=preview_label,
        )
        try:
            if not self._ensure_ai_model_initialized():
                logger.error("AI mask model is not initialized; skipping prediction.")
                return
            prompt_points = [[point.x(), point.y()] for point in drawing_shape.points]
            point_labels = list(drawing_shape.point_labels or [])
            try:
                pixmap_key = (
                    int(self.pixmap.cacheKey())
                    if self.pixmap is not None and not self.pixmap.isNull()
                    else None
                )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed to read pixmap cacheKey for AI mask preview: %s", exc
                )
                pixmap_key = None
            cache_key = (
                tuple(
                    (round(float(x), 3), round(float(y), 3)) for x, y in prompt_points
                ),
                tuple(int(v) for v in point_labels),
                id(getattr(self, "_ai_model", None)),
                pixmap_key,
            )
            cache = getattr(self, "_ai_mask_preview_cache", None)
            if cache is not None and cache[0] == cache_key:
                cached_bbox, cached_crop = cache[1]
            else:
                mask = self._ai_model.predict_mask_from_points(
                    points=prompt_points,
                    point_labels=point_labels,
                )
                cached_bbox = self._mask_bbox(mask)
                if cached_bbox is None:
                    self._ai_mask_preview_cache = (cache_key, (None, None))
                    return
                y1, x1, y2, x2 = cached_bbox
                cached_crop = mask[y1:y2, x1:x2]
                self._ai_mask_preview_cache = (cache_key, (cached_bbox, cached_crop))
            if cached_bbox is None or cached_crop is None:
                return
            y1, x1, y2, x2 = cached_bbox
            drawing_shape.setShapeRefined(
                shape_type="mask",
                points=[QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2)],
                point_labels=[1, 1],
                mask=cached_crop,
            )
            drawing_shape.selected = True
            drawing_shape.paint(painter)
        except Exception as e:
            logger.warning(f"AI mask prediction failed: {e}")

    def _predict_ai_polygon_points(
        self, *, prompt_points: list[list[float]], point_labels: list[int]
    ) -> list[QtCore.QPointF]:
        return _ai_predict(
            ai_model=getattr(self, "_ai_model", None),
            pixmap=self.pixmap,
            prompt_points=prompt_points,
            point_labels=point_labels,
        )

    @staticmethod
    def _mask_bbox(mask):
        return _ai_mask_bbox(mask)

    def _polygon_from_prompt_mask(
        self, mask, *, prompt_points: list[list[float]], point_labels: list[int]
    ) -> list[QtCore.QPointF]:
        return _ai_polygon_from_mask(
            mask,
            pixmap=self.pixmap,
            prompt_points=prompt_points,
            point_labels=point_labels,
        )

    def _normalize_ai_polygon_points(self, points) -> list[QtCore.QPointF]:
        return _ai_normalize(points, self.pixmap)

    def _simplify_ai_polygon_points(
        self, points: list[QtCore.QPointF] | np.ndarray
    ) -> list[QtCore.QPointF]:
        return _ai_simplify(points, self.pixmap)

    def _build_polygon_preview_line(self):
        if self.current is None or len(self.current.points) == 0:
            return None
        if len(self.line.points) < 2:
            return None
        preview = Shape(
            shape_type="line", line_color=getattr(self.line, "line_color", None)
        )
        preview.points = [
            QtCore.QPointF(self.current[-1]),
            QtCore.QPointF(self.line.points[1]),
        ]
        preview.point_labels = [1, 1]
        return preview

    def _paint_line_distance_label(self, painter) -> None:
        if len(self.line.points) < 2 or not self.current or not self.current.points:
            return
        start_point = self.current.points[-1]
        end_point = self.line.points[1]
        dx = end_point.x() - start_point.x()
        dy = end_point.y() - start_point.y()
        distance = (dx**2 + dy**2) ** 0.5
        mid_point = QtCore.QPointF(
            (start_point.x() + end_point.x()) / 2.0,
            (start_point.y() + end_point.y()) / 2.0,
        )
        font_size = int(max(8, min(20, distance / 10)))
        font = QtGui.QFont()
        font.setPointSize(font_size)
        painter.setFont(font)
        painter.drawText(mid_point, f"{distance:.1f}px")

    def _paint_live_preview(self, painter) -> None:
        if self.selectedShapesCopy:
            for shape in self.selectedShapesCopy:
                shape.paint(painter)

        if not self.drawing():
            return

        if self.createMode in ["polygon", "linestrip"] and self.current is not None:
            preview_line = self._build_polygon_preview_line()
            if preview_line is not None:
                preview_line.paint(painter)
        else:
            self.line.paint(painter)

        try:
            if (
                self.fillDrawing()
                and self.createMode == "polygon"
                and self.current is not None
                and len(self.current.points) >= 2
            ):
                drawing_shape = self.current.copy()
                if len(self.line.points) >= 2:
                    drawing_shape.addPoint(self.line[1])
                drawing_shape.fill = True
                drawing_shape.paint(painter)
            elif self.createMode == "ai_polygon" and self.current is not None:
                self._paint_ai_polygon_preview(painter)
            elif self.createMode == "ai_mask" and self.current is not None:
                self._paint_ai_mask_preview(painter)
            elif (
                self.createMode in ["linestrip", "line"]
                and self.drawing()
                and self.current
                and len(self.current.points) > 0
            ):
                self._paint_line_distance_label(painter)
        except Exception as e:
            logger.error(f"An error occurred in paintEvent: {e}")

    # ------------------------------------------------------------------
    # Paint & coordinate transforms
    # ------------------------------------------------------------------
    def _paint_crosshair(self, painter, *, has_pixmap: bool) -> None:
        if not (
            self.createMode != "grounding_sam"
            and self._crosshair.get(self._createMode, False)
            and self.drawing()
        ):
            return
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1, QtCore.Qt.DotLine))
        max_x = (
            float(self.pixmap.width() - 1)
            if has_pixmap
            else float(self.width()) / max(self.scale, 1e-6)
        )
        max_y = (
            float(self.pixmap.height() - 1)
            if has_pixmap
            else float(self.height()) / max(self.scale, 1e-6)
        )
        painter.drawLine(
            QtCore.QPointF(0.0, float(self.prevMovePoint.y())),
            QtCore.QPointF(max_x, float(self.prevMovePoint.y())),
        )
        painter.drawLine(
            QtCore.QPointF(float(self.prevMovePoint.x()), 0.0),
            QtCore.QPointF(float(self.prevMovePoint.x()), max_y),
        )

    def _prepare_paint_focus_cache(self) -> None:
        if str(getattr(self, "_instance_focus_mode", "manual") or "manual") != "manual":
            cand_labels = {
                str(getattr(s, "label", "") or "").strip()
                for s in self.shapes
                if str(getattr(s, "shape_type", "") or "").lower() != "point"
            }
            cand_labels.discard("")
            known_kps = self._known_pose_keypoints_lower()
            self._paint_candidate_labels = cand_labels
            self._paint_known_kps_lower = known_kps
            self._paint_focus_bucket = self._focused_pose_bucket_key(
                cand_labels, known_kps
            )
        else:
            self._paint_candidate_labels = None
            self._paint_known_kps_lower = None
            self._paint_focus_bucket = None

    def _paint_shape_with_overlay_style(
        self,
        painter,
        shape: Shape,
        *,
        image_width: int | None,
        image_height: int | None,
    ) -> None:
        shape.fill = shape.selected or shape is self.hShape
        original_line = getattr(shape, "line_color", None)
        original_fill = getattr(shape, "fill_color", None)
        original_fill_flag = bool(getattr(shape, "fill", False))
        try:
            other = dict(getattr(shape, "other_data", {}) or {})
            stroke = QtGui.QColor(str(other.get("brain3d_overlay_stroke") or ""))
            fill = QtGui.QColor(str(other.get("brain3d_overlay_fill") or ""))
            if stroke.isValid():
                stroke.setAlpha(max(stroke.alpha(), 220))
                shape.line_color = stroke
            if fill.isValid():
                fill.setAlpha(max(fill.alpha(), 80))
                shape.fill_color = fill
                shape.fill = True
            shape.paint(painter, image_width, image_height)
        except SystemError as e:
            logger.debug("Shape paint system error: %s", e)
        finally:
            shape.line_color = original_line
            shape.fill_color = original_fill
            shape.fill = original_fill_flag

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(painter_render_hint("Antialiasing"), True)
            try:
                p.setRenderHint(painter_render_hint("HighQualityAntialiasing"), True)
            except AttributeError:
                pass
            p.setRenderHint(painter_render_hint("SmoothPixmapTransform"), True)

            p.scale(self.scale, self.scale)
            p.translate(self.offsetToCenter())

            has_pixmap = self.pixmap is not None and not self.pixmap.isNull()
            if has_pixmap:
                p.drawPixmap(0, 0, self.pixmap)
                draw_compare = getattr(
                    self, "_draw_frame_compare_before_overlays", None
                )
                if callable(draw_compare):
                    draw_compare(p)

            self.sam_mask.paint(p)
            self._draw_raster_overlays(p)
            draw_frame_edits = getattr(self, "_draw_frame_edit_overlays", None)
            if callable(draw_frame_edits):
                draw_frame_edits(p)
            self._paint_crosshair(p, has_pixmap=has_pixmap)

            Shape.scale = self.scale
            Shape.show_label_names = self._show_label_names
            MultipoinstShape.scale = self.scale
            image_width = self.pixmap.width() if has_pixmap else None
            image_height = self.pixmap.height() if has_pixmap else None

            self._prepare_paint_focus_cache()

            self._draw_pose_trails(p)
            self._draw_pose_edges(p)
            self._draw_explicit_landmark_pairs(p)

            for shape in self.shapes:
                if (shape.selected or not self._hideBackround) and self.isVisible(
                    shape
                ):
                    self._paint_shape_with_overlay_style(
                        p,
                        shape,
                        image_width=image_width,
                        image_height=image_height,
                    )

            self._draw_diff_ghost_overlay(p)
            self._draw_selected_explicit_landmark_pair_points(p)
            if self.current:
                self.current.paint(p)
            self._paint_live_preview(p)
            self._draw_behavior_text_banner(p)
            self._draw_negative_frame_overlay(p)
        finally:
            self._paint_candidate_labels = None
            self._paint_known_kps_lower = None
            self._paint_focus_bucket = None
            if p.isActive():
                p.end()

    def transformPos(self, point):
        """Convert from widget-logical coordinates to painter-logical ones."""
        return QtCore.QPointF(point) / self.scale - self.offsetToCenter()

    def offsetToCenter(self):
        s = self.scale
        area = super().size()
        aw, ah = area.width(), area.height()
        if self.pixmap is None or self.pixmap.isNull():
            return QtCore.QPointF(0, 0)
        w, h = self.pixmap.width() * s, self.pixmap.height() * s
        x = (aw - w) / (2 * s) if aw > w else 0
        y = (ah - h) / (2 * s) if ah > h else 0
        return QtCore.QPointF(x, y)

    def outOfPixmap(self, p):
        if self.pixmap is None or self.pixmap.isNull():
            return True
        w, h = self.pixmap.width(), self.pixmap.height()
        return not (0 <= p.x() <= w - 1 and 0 <= p.y() <= h - 1)

    def sizeHint(self):
        return self.minimumSizeHint()

    def minimumSizeHint(self):
        if self.pixmap is not None and not self.pixmap.isNull():
            return self.scale * self.pixmap.size()
        return super().minimumSizeHint()

    def _draw_diff_ghost_overlay(self, p: QtGui.QPainter) -> None:
        """Draw non-destructive Run-B ghost shapes on top of canvas annotations."""
        ghosts = getattr(self, "_diff_ghost_shapes", None)
        if not ghosts:
            return
        source_tag = str(getattr(self, "_diff_ghost_source_label", "Run B") or "Run B")
        scale = max(0.05, float(getattr(self, "scale", 1.0) or 1.0))
        pen_width = max(1.2, 2.0 / scale)
        stroke_color = QtGui.QColor(0, 220, 255, 225)
        fill_color = QtGui.QColor(0, 220, 255, 42)
        tag_bg = QtGui.QColor(12, 24, 36, 185)
        tag_fg = QtGui.QColor(180, 245, 255, 240)

        p.save()
        try:
            pen = QtGui.QPen(stroke_color, pen_width, QtCore.Qt.DashLine)
            pen.setCosmetic(False)
            p.setPen(pen)
            p.setBrush(QtGui.QBrush(fill_color))

            font = QtGui.QFont(p.font())
            font.setPointSizeF(max(7.0, 10.0 / scale))
            p.setFont(font)

            for item in ghosts:
                pts_raw = item.get("points") or []
                qpts = [
                    QtCore.QPointF(float(pt[0]), float(pt[1]))
                    for pt in pts_raw
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
                if not qpts:
                    continue
                shape_type = str(item.get("shape_type") or "polygon").lower()
                label = str(item.get("label") or "").strip()

                if shape_type in {"point", "points"} or len(qpts) == 1:
                    r = max(3.0, 5.0 / scale)
                    p.setBrush(QtGui.QBrush(stroke_color))
                    for pt in qpts:
                        p.drawEllipse(pt, r, r)
                    p.setBrush(QtGui.QBrush(fill_color))
                elif shape_type == "rectangle" and len(qpts) >= 2:
                    rect = QtCore.QRectF(qpts[0], qpts[1]).normalized()
                    p.drawRect(rect)
                elif shape_type == "circle" and len(qpts) >= 2:
                    center = qpts[0]
                    edge = qpts[1]
                    radius = (
                        (edge.x() - center.x()) ** 2 + (edge.y() - center.y()) ** 2
                    ) ** 0.5
                    p.drawEllipse(center, radius, radius)
                elif shape_type in {"line", "linestrip"}:
                    p.setBrush(QtCore.Qt.NoBrush)
                    p.drawPolyline(QtGui.QPolygonF(qpts))
                    p.setBrush(QtGui.QBrush(fill_color))
                else:
                    p.drawPolygon(QtGui.QPolygonF(qpts))

                if label:
                    tag = f"[{source_tag}] {label}"
                    anchor = qpts[0]
                    fm = QtGui.QFontMetricsF(font)
                    pad = max(2.0, 3.0 / scale)
                    tw = fm.horizontalAdvance(tag) + 2 * pad
                    th = fm.height() + pad
                    box = QtCore.QRectF(anchor.x(), anchor.y() - th, tw, th)
                    p.save()
                    p.setPen(QtCore.Qt.NoPen)
                    p.setBrush(QtGui.QBrush(tag_bg))
                    p.drawRoundedRect(box, 2.0, 2.0)
                    p.setPen(QtGui.QPen(tag_fg))
                    p.drawText(box, QtCore.Qt.AlignCenter, tag)
                    p.restore()
        finally:
            p.restore()
