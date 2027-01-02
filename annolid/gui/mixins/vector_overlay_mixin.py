from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import ClassVar

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_threads import safe_single_shot

from annolid.gui.affine import apply_affine_to_shape_points
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.vector_overlay_dock_controller import (
    VectorOverlayDockController,
)
from annolid.gui.overlay import (
    OverlayDocument,
    OverlayLandmarkPairState,
    OverlayRecordModel,
    OverlayTransform,
    VectorShape,
    overlay_delta_matrix,
    overlay_landmark_pair_to_dict,
    overlay_record_from_dict,
    overlay_record_to_dict,
    overlay_transform_from_dict,
    overlay_transform_to_dict,
)
from annolid.gui.viewer_layers import (
    AnnotationLayer,
    LandmarkLayer,
    LandmarkPair,
    VectorOverlayLayer,
    vector_overlay_layer_from_record,
)
from annolid.gui.status import post_window_status
from annolid.gui.svg_overlay import import_vector_shapes
from annolid.gui.widgets.vector_overlay_dock import VectorOverlayDockWidget

logger = logging.getLogger(__name__)


def _vector_overlay_dock_controller_for(host: object) -> VectorOverlayDockController:
    return resolve_window_controller(
        host,
        mixin_cls=VectorOverlayMixin,
        prop_name="vector_overlay_dock_controller",
        cache_attr="_vector_overlay_dock_controller",
        factory=VectorOverlayDockController,
    )


class VectorOverlayMixin:
    """Import external vector overlays as standard editable Annolid shapes."""

    @property
    def vector_overlay_dock_controller(self) -> VectorOverlayDockController:
        return _vector_overlay_dock_controller_for(self)

    _OVERLAY_IMPORT_FIT_MODES: ClassVar[set[str]] = {"auto", "document", "shape"}
    _OVERLAY_AUTO_REFIT_KEY = "auto_refit_on_fit_window"
    _OVERLAY_DEFAULT_FIT_MARGIN = 1.0
    _OVERLAY_LARGE_IMAGE_REFRESH_PENDING_KEY = (
        "_vector_overlay_large_image_refresh_pending"
    )

    def _postVectorOverlayStatus(self, message: str, timeout: int = 4000) -> None:
        post_window_status(self, message, timeout)

    def _currentOverlayImportImageSize(self) -> tuple[float, float] | None:
        large_image_view = getattr(self, "large_image_view", None)
        if large_image_view is not None and hasattr(large_image_view, "content_size"):
            try:
                width, height = large_image_view.content_size()
                if width and height:
                    return float(width), float(height)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed querying large image view content size for vector overlay",
                    exc_info=True,
                )
        image = getattr(self, "image", None)
        if image is not None and hasattr(image, "isNull") and not image.isNull():
            try:
                return float(image.width()), float(image.height())
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed querying image dimensions for vector overlay",
                    exc_info=True,
                )
        return None

    def _overlay_records(self) -> list[OverlayRecordModel]:
        if not isinstance(getattr(self, "otherData", None), dict):
            return []
        raw = self.otherData.get("svg_overlays")
        if not isinstance(raw, list):
            return []
        records = []
        for record in list(raw):
            model = overlay_record_from_dict(record)
            if model is not None:
                records.append(model)
        return records

    def _set_overlay_records(self, records: list[OverlayRecordModel]) -> None:
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["svg_overlays"] = [
            overlay_record_to_dict(record) for record in list(records or [])
        ]

    def _overlay_record_model(
        self, overlay_id: str
    ) -> tuple[int | None, OverlayRecordModel | None]:
        for index, record in enumerate(self._overlay_records()):
            if str(record.id or "") == str(overlay_id or ""):
                return index, record
        return None, None

    @staticmethod
    def _shape_identity_key(shape) -> str:
        other = dict(getattr(shape, "other_data", {}) or {})
        element_id = str(other.get("overlay_element_id", "") or "")
        if element_id:
            return element_id
        label = str(getattr(shape, "label", "") or "")
        points = getattr(shape, "points", []) or []
        first = points[0] if points else None
        if first is not None:
            return f"{label}:{float(first.x()):.3f}:{float(first.y()):.3f}"
        return label or f"shape_{id(shape)}"

    @classmethod
    def _landmark_pair_state_from_shapes(cls, overlay_shape, image_shape, pair_id: str):
        overlay_other = dict(getattr(overlay_shape, "other_data", {}) or {})
        return OverlayLandmarkPairState(
            pair_id=str(pair_id or ""),
            overlay_label=str(getattr(overlay_shape, "label", "") or "") or None,
            image_label=str(getattr(image_shape, "label", "") or "") or None,
            overlay_element_id=str(overlay_other.get("overlay_element_id", "") or "")
            or None,
            image_shape_key=cls._shape_identity_key(image_shape) or None,
        )

    def _sync_overlay_record_landmark_pairs(self, overlay_id: str) -> None:
        record_index, record = self._overlay_record_model(overlay_id)
        if record_index is None or record is None:
            return
        pair_states = []
        seen = set()
        for shape in self._iter_overlay_shapes(overlay_id):
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if not pair_id or pair_id in seen:
                continue
            image_shape = self._find_image_landmark_pair_shape(pair_id)
            if image_shape is None:
                continue
            seen.add(pair_id)
            pair_states.append(
                self._landmark_pair_state_from_shapes(shape, image_shape, pair_id)
            )
        records = self._overlay_records()
        updated = record
        updated.landmark_pairs = pair_states
        records[record_index] = updated
        self._set_overlay_records(records)

    def _shape_backed_overlay_landmark_pairs(
        self, overlay_id: str
    ) -> list[OverlayLandmarkPairState]:
        pair_states = []
        seen = set()
        for shape in self._iter_overlay_shapes(overlay_id):
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if not pair_id or pair_id in seen:
                continue
            image_shape = self._find_image_landmark_pair_shape(pair_id)
            if image_shape is None:
                continue
            seen.add(pair_id)
            pair_states.append(
                self._landmark_pair_state_from_shapes(shape, image_shape, pair_id)
            )
        return pair_states

    def _editable_shape_vector(self, shape) -> VectorShape:
        other = dict(getattr(shape, "other_data", {}) or {})
        shape_type = str(getattr(shape, "shape_type", "") or "").lower()
        if shape_type == "polygon":
            kind = "polygon"
        elif shape_type == "point":
            kind = "point"
        else:
            kind = "polyline"
        return VectorShape(
            id=str(
                other.get("overlay_element_id")
                or getattr(shape, "label", "")
                or f"shape_{id(shape)}"
            ),
            kind=kind,
            points=[
                (float(point.x()), float(point.y()))
                for point in getattr(shape, "points", []) or []
            ],
            label=str(getattr(shape, "label", "") or "") or None,
            stroke=other.get("overlay_stroke"),
            fill=other.get("overlay_fill"),
            text=other.get("overlay_text"),
            locked=bool(other.get("overlay_locked", False)),
            source_tag=other.get("overlay_element"),
            layer_name=other.get("overlay_layer"),
            source_path=other.get("overlay_source"),
        )

    @staticmethod
    def _shape_bounds(shapes) -> tuple[float, float, float, float] | None:
        xs = []
        ys = []
        for shape in list(shapes or []):
            for point in getattr(shape, "points", []) or []:
                xs.append(float(point.x()))
                ys.append(float(point.y()))
        if not xs or not ys:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _document_bounds_from_metadata(
        metadata: dict | None,
    ) -> tuple[float, float, float, float] | None:
        data = dict(metadata or {})
        art_box = list(data.get("art_box") or data.get("source_art_box") or [])
        if len(art_box) == 4:
            ax0, ay0, ax1, ay1 = [float(value) for value in art_box]
            if ax1 > ax0 and ay1 > ay0:
                return (ax0, ay0, ax1, ay1)
        page_box = list(data.get("page_box") or data.get("source_page_box") or [])
        if len(page_box) == 4:
            px0, py0, px1, py1 = [float(value) for value in page_box]
            if px1 > px0 and py1 > py0:
                return (px0, py0, px1, py1)
        view_box = list(data.get("view_box") or [])
        if len(view_box) == 4:
            vx, vy, vw, vh = [float(value) for value in view_box]
            if vw > 1e-6 and vh > 1e-6:
                return (vx, vy, vx + vw, vy + vh)
        width = float(data.get("document_width") or 0.0)
        height = float(data.get("document_height") or 0.0)
        if width > 1e-6 and height > 1e-6:
            return (0.0, 0.0, width, height)
        return None

    @staticmethod
    def _overlay_fit_transform(
        source_bounds: tuple[float, float, float, float],
        image_size: tuple[float, float],
        *,
        margin_ratio: float,
        anchor_to_origin: bool = False,
        target_bounds: tuple[float, float, float, float] | None = None,
    ) -> OverlayTransform | None:
        image_width, image_height = image_size
        min_x, min_y, max_x, max_y = source_bounds
        source_width = max(1e-6, max_x - min_x)
        source_height = max(1e-6, max_y - min_y)
        if target_bounds is None:
            target_min_x, target_min_y = 0.0, 0.0
            target_max_x, target_max_y = float(image_width), float(image_height)
        else:
            target_min_x, target_min_y, target_max_x, target_max_y = (
                float(target_bounds[0]),
                float(target_bounds[1]),
                float(target_bounds[2]),
                float(target_bounds[3]),
            )
        base_target_width = max(1e-6, target_max_x - target_min_x)
        base_target_height = max(1e-6, target_max_y - target_min_y)
        target_width = base_target_width * max(0.0, min(1.0, float(margin_ratio)))
        target_height = base_target_height * max(0.0, min(1.0, float(margin_ratio)))
        if target_width <= 0.0 or target_height <= 0.0:
            return None
        target_scale = min(target_width / source_width, target_height / source_height)
        if target_scale <= 0.0:
            return None
        if anchor_to_origin:
            target_anchor_x = target_min_x + max(
                0.0, (base_target_width - target_width) / 2.0
            )
            target_anchor_y = target_min_y + max(
                0.0, (base_target_height - target_height) / 2.0
            )
            tx = float(target_anchor_x - (min_x * target_scale))
            ty = float(target_anchor_y - (min_y * target_scale))
        else:
            source_center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
            target_center = (
                (target_min_x + target_max_x) / 2.0,
                (target_min_y + target_max_y) / 2.0,
            )
            tx = float(target_center[0] - (source_center[0] * target_scale))
            ty = float(target_center[1] - (source_center[1] * target_scale))
        return OverlayTransform(
            tx=tx,
            ty=ty,
            sx=float(target_scale),
            sy=float(target_scale),
            rotation_deg=0.0,
            opacity=0.5,
            visible=True,
            z_order=0,
        )

    @staticmethod
    def _qimage_rgb_array(image: QtGui.QImage) -> np.ndarray | None:
        if image is None or image.isNull():
            return None
        converted = image.convertToFormat(QtGui.QImage.Format_RGB888)
        width = int(converted.width())
        height = int(converted.height())
        if width <= 0 or height <= 0:
            return None
        raw_bytes = None
        buffer = converted.constBits()
        size_bytes = int(converted.sizeInBytes())
        try:
            if hasattr(buffer, "setsize"):
                buffer.setsize(size_bytes)
                raw_bytes = bytes(buffer)
            elif hasattr(buffer, "asstring"):
                raw_bytes = buffer.asstring(size_bytes)
            else:
                raw_bytes = bytes(buffer)
        except Exception:
            return None
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        stride = int(converted.bytesPerLine())
        if stride <= 0:
            return None
        try:
            arr = arr.reshape((height, stride))
        except Exception:
            return None
        rgb = arr[:, : width * 3].reshape((height, width, 3))
        return np.asarray(rgb).copy()

    def _overlay_foreground_bounds_from_image(
        self,
        image_size: tuple[float, float],
    ) -> tuple[float, float, float, float] | None:
        image = getattr(self, "image", None)
        if image is None or not hasattr(image, "isNull") or image.isNull():
            return None
        image_qt = image
        max_dim = max(int(image_qt.width()), int(image_qt.height()))
        if max_dim > 2048:
            image_qt = image_qt.scaled(
                int(round(image_qt.width() * (2048.0 / max_dim))),
                int(round(image_qt.height() * (2048.0 / max_dim))),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.FastTransformation,
            )
        rgb = self._qimage_rgb_array(image_qt)
        if rgb is None or rgb.size == 0:
            return None
        gray = rgb.mean(axis=2)
        height, width = gray.shape[:2]
        if width < 8 or height < 8:
            return None
        band = max(2, int(round(min(width, height) * 0.02)))
        edge_pixels = np.concatenate(
            (
                gray[:band, :].reshape(-1),
                gray[-band:, :].reshape(-1),
                gray[:, :band].reshape(-1),
                gray[:, -band:].reshape(-1),
            )
        )
        if edge_pixels.size == 0:
            return None
        bg_level = float(np.percentile(edge_pixels, 90))
        edge_std = float(np.std(edge_pixels))
        delta = max(8.0, min(30.0, edge_std * 1.5))
        threshold = bg_level - delta
        foreground = gray < threshold
        coverage = float(np.mean(foreground))
        if coverage < 0.01 or coverage > 0.95:
            return None
        ys, xs = np.where(foreground)
        if xs.size < 16 or ys.size < 16:
            return None
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        box_w = max(1, max_x - min_x)
        box_h = max(1, max_y - min_y)
        pad_x = int(round(box_w * 0.01))
        pad_y = int(round(box_h * 0.01))
        min_x = max(0, min_x - pad_x)
        min_y = max(0, min_y - pad_y)
        max_x = min(width - 1, max_x + pad_x)
        max_y = min(height - 1, max_y + pad_y)
        sx = float(image_size[0]) / max(1.0, float(width))
        sy = float(image_size[1]) / max(1.0, float(height))
        return (
            float(min_x) * sx,
            float(min_y) * sy,
            float(max_x + 1) * sx,
            float(max_y + 1) * sy,
        )

    @staticmethod
    def _clamp_transform_inside_image(
        transform: OverlayTransform,
        *,
        shape_bounds: tuple[float, float, float, float] | None,
        image_size: tuple[float, float],
    ) -> OverlayTransform:
        if shape_bounds is None:
            return transform
        min_x, min_y, max_x, max_y = shape_bounds
        sx = float(transform.sx)
        sy = float(transform.sy)
        tx = float(transform.tx)
        ty = float(transform.ty)
        image_w, image_h = image_size
        if image_w <= 0.0 or image_h <= 0.0:
            return transform

        def _axis_adjust(
            *,
            source_min: float,
            source_max: float,
            scale: float,
            translate: float,
            image_extent: float,
        ) -> float:
            mapped_min = (source_min * scale) + translate
            mapped_max = (source_max * scale) + translate
            mapped_extent = max(0.0, mapped_max - mapped_min)
            if mapped_extent <= image_extent:
                if mapped_min < 0.0:
                    translate += -mapped_min
                mapped_min = (source_min * scale) + translate
                mapped_max = (source_max * scale) + translate
                if mapped_max > image_extent:
                    translate += image_extent - mapped_max
                return float(translate)
            centered_min = (image_extent - mapped_extent) / 2.0
            return float(centered_min - (source_min * scale))

        tx = _axis_adjust(
            source_min=min_x,
            source_max=max_x,
            scale=sx,
            translate=tx,
            image_extent=float(image_w),
        )
        ty = _axis_adjust(
            source_min=min_y,
            source_max=max_y,
            scale=sy,
            translate=ty,
            image_extent=float(image_h),
        )
        return OverlayTransform(
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=float(transform.rotation_deg),
            opacity=float(transform.opacity),
            visible=bool(transform.visible),
            z_order=int(transform.z_order),
        )

    def _vectorOverlayImportFitMode(self) -> str:
        other_data = (
            getattr(self, "otherData", None)
            if isinstance(getattr(self, "otherData", None), dict)
            else {}
        )
        mode = (
            str(other_data.get("vector_overlay_import_fit_mode", "auto"))
            .strip()
            .lower()
        )
        return mode if mode in self._OVERLAY_IMPORT_FIT_MODES else "auto"

    def _setVectorOverlayImportFitMode(self, mode: str) -> None:
        normalized = str(mode or "").strip().lower()
        if normalized not in self._OVERLAY_IMPORT_FIT_MODES:
            normalized = "auto"
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["vector_overlay_import_fit_mode"] = normalized

    def _vectorOverlayImportFitMargin(self) -> float:
        other_data = (
            getattr(self, "otherData", None)
            if isinstance(getattr(self, "otherData", None), dict)
            else {}
        )
        value = float(
            other_data.get(
                "vector_overlay_import_fit_margin", self._OVERLAY_DEFAULT_FIT_MARGIN
            )
        )
        return max(0.1, min(1.0, value))

    def _setVectorOverlayImportFitMargin(self, margin: float) -> None:
        value = max(0.1, min(1.0, float(margin)))
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData["vector_overlay_import_fit_margin"] = value

    @staticmethod
    def _cloneVectorOverlayShapes(shapes) -> list:
        cloned = []
        for shape in list(shapes or []):
            try:
                clone = shape.copy() if hasattr(shape, "copy") else copy.deepcopy(shape)
            except Exception:
                clone = shape
            cloned.append(clone)
        return cloned

    def _queueVectorOverlayLargeImageRefresh(
        self, *, sync_document: bool = True
    ) -> None:
        if bool(getattr(self, self._OVERLAY_LARGE_IMAGE_REFRESH_PENDING_KEY, False)):
            return
        setattr(self, self._OVERLAY_LARGE_IMAGE_REFRESH_PENDING_KEY, True)

        def _refresh() -> None:
            setattr(self, self._OVERLAY_LARGE_IMAGE_REFRESH_PENDING_KEY, False)
            large_image_view = getattr(self, "large_image_view", None)
            active_view = str(getattr(self, "_active_image_view", "canvas") or "canvas")
            if large_image_view is not None and active_view == "tiled":
                canvas = getattr(self, "canvas", None)
                try:
                    large_image_view.set_shapes(
                        list(getattr(canvas, "shapes", []) or [])
                    )
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "Failed updating large image view shapes for vector overlay",
                        exc_info=True,
                    )
            if sync_document and hasattr(self, "_syncLargeImageDocument"):
                try:
                    self._syncLargeImageDocument()
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "Failed syncing large image document for vector overlay",
                        exc_info=True,
                    )

        safe_single_shot(self, 0, _refresh)

    def _fitImportedOverlayToImage(
        self,
        result,
        *,
        fit_mode: str = "auto",
        fit_margin: float | None = None,
        current_transform: OverlayTransform | None = None,
    ) -> None:
        image_size = self._currentOverlayImportImageSize()
        metadata = dict(getattr(result, "metadata", None) or {})
        shapes_list = list(getattr(result, "shapes", []) or [])
        base_transform = (
            current_transform if current_transform is not None else OverlayTransform()
        )
        has_base_transform = (
            abs(float(base_transform.tx)) > 1e-9
            or abs(float(base_transform.ty)) > 1e-9
            or abs(float(base_transform.sx) - 1.0) > 1e-9
            or abs(float(base_transform.sy) - 1.0) > 1e-9
            or abs(float(base_transform.rotation_deg)) > 1e-9
        )
        if has_base_transform:
            inv_matrix = overlay_delta_matrix(
                base_transform, OverlayTransform(), pivot=(0.0, 0.0)
            )
            src_xs: list[float] = []
            src_ys: list[float] = []
            for shape in shapes_list:
                for point in getattr(shape, "points", []) or []:
                    px = float(point.x())
                    py = float(point.y())
                    sx_p = (
                        inv_matrix[0, 0] * px + inv_matrix[0, 1] * py + inv_matrix[0, 2]
                    )
                    sy_p = (
                        inv_matrix[1, 0] * px + inv_matrix[1, 1] * py + inv_matrix[1, 2]
                    )
                    src_xs.append(float(sx_p))
                    src_ys.append(float(sy_p))
            shape_bounds = (
                (min(src_xs), min(src_ys), max(src_xs), max(src_ys))
                if src_xs and src_ys
                else None
            )
        else:
            shape_bounds = self._shape_bounds(shapes_list)
        if image_size is None or shape_bounds is None:
            return
        image_width, image_height = image_size
        min_x, min_y, max_x, max_y = shape_bounds
        overlay_width = max(1e-6, max_x - min_x)
        overlay_height = max(1e-6, max_y - min_y)
        image_max = max(image_width, image_height)
        overlay_max = max(overlay_width, overlay_height)
        is_far_outside = (
            min_x < (-0.1 * image_width)
            or min_y < (-0.1 * image_height)
            or max_x > (1.1 * image_width)
            or max_y > (1.1 * image_height)
        )
        scale_ratio = image_max / overlay_max if overlay_max > 0 else 1.0
        source_kind = str(metadata.get("source_kind", "") or "").lower()
        selected_fit_mode = str(fit_mode or "").strip().lower()
        if selected_fit_mode not in self._OVERLAY_IMPORT_FIT_MODES:
            selected_fit_mode = "auto"
        document_bounds = self._document_bounds_from_metadata(metadata)
        fit_bounds = shape_bounds
        selected_margin = (
            self._vectorOverlayImportFitMargin()
            if fit_margin is None
            else max(0.1, min(1.0, float(fit_margin)))
        )
        fit_margin_value = selected_margin
        mismatch_threshold = 1.0
        if selected_fit_mode == "document" and document_bounds is not None:
            fit_bounds = document_bounds
        elif selected_fit_mode == "shape":
            fit_bounds = shape_bounds
        elif source_kind in {"ai", "pdf"} and document_bounds is not None:
            doc_min_x, doc_min_y, doc_max_x, doc_max_y = document_bounds
            doc_width = max(1e-6, doc_max_x - doc_min_x)
            doc_height = max(1e-6, doc_max_y - doc_min_y)
            shape_width = max(1e-6, max_x - min_x)
            shape_height = max(1e-6, max_y - min_y)
            image_aspect = image_width / max(1e-6, image_height)
            doc_aspect = doc_width / max(1e-6, doc_height)
            shape_aspect = shape_width / max(1e-6, shape_height)
            shape_outside_doc = (
                min_x < (doc_min_x - (0.1 * doc_width))
                or min_y < (doc_min_y - (0.1 * doc_height))
                or max_x > (doc_max_x + (0.1 * doc_width))
                or max_y > (doc_max_y + (0.1 * doc_height))
            )
            doc_aspect_error = abs(math.log(max(1e-6, doc_aspect / image_aspect)))
            shape_aspect_error = abs(math.log(max(1e-6, shape_aspect / image_aspect)))
            # Atlas-like behavior: pick the coordinate frame whose aspect best
            # matches the target image while penalizing clearly inconsistent
            # document bounds.
            doc_score = doc_aspect_error + (0.75 if shape_outside_doc else 0.0)
            shape_score = shape_aspect_error
            prefer_document_on_tie = abs(doc_score - shape_score) <= 0.02
            use_document_bounds = (not shape_outside_doc) and (
                doc_score < shape_score or prefer_document_on_tie
            )
            if use_document_bounds:
                fit_bounds = document_bounds
                mismatch_threshold = abs(
                    min(image_width / doc_width, image_height / doc_height) - 1.0
                )
            else:
                fit_bounds = shape_bounds
                mismatch_threshold = abs(
                    min(image_width / shape_width, image_height / shape_height) - 1.0
                )
        explicit_mode = selected_fit_mode in {"document", "shape"}
        anchor_to_origin = source_kind in {"ai", "pdf"}
        target_bounds = None
        if source_kind in {"ai", "pdf"}:
            target_bounds = self._overlay_foreground_bounds_from_image(image_size)
        if (
            not explicit_mode
            and not is_far_outside
            and 0.35 <= scale_ratio <= 2.5
            and mismatch_threshold < 0.15
        ):
            return

        target_transform = self._overlay_fit_transform(
            fit_bounds,
            image_size,
            margin_ratio=fit_margin_value,
            anchor_to_origin=anchor_to_origin,
            target_bounds=target_bounds,
        )
        if target_transform is None:
            return
        target_transform = self._clamp_transform_inside_image(
            target_transform,
            shape_bounds=shape_bounds,
            image_size=image_size,
        )
        current_transform_meta = dict(metadata.get("transform") or {})
        target_transform.opacity = float(
            current_transform_meta.get("opacity", base_transform.opacity)
        )
        target_transform.visible = bool(
            current_transform_meta.get("visible", base_transform.visible)
        )
        target_transform.z_order = int(
            current_transform_meta.get("z_order", base_transform.z_order)
        )
        affine_delta = overlay_delta_matrix(
            base_transform,
            target_transform,
            pivot=(0.0, 0.0),
        )
        if np.allclose(affine_delta, np.eye(3, dtype=float), atol=1e-9):
            return
        for shape in shapes_list:
            apply_affine_to_shape_points(shape, affine_delta)
            other = dict(getattr(shape, "other_data", {}) or {})
            other["overlay_document_transform"] = overlay_transform_to_dict(
                target_transform
            )
            shape.other_data = other
        if isinstance(getattr(result, "metadata", None), dict):
            result.metadata["transform"] = overlay_transform_to_dict(target_transform)
            result.metadata["initial_fit_to_image"] = True
            result.metadata.pop("manual_transform_applied", None)
            result.metadata["initial_fit_bounds"] = (
                "document" if fit_bounds == document_bounds else "shape"
            )
            result.metadata["initial_fit_mode"] = selected_fit_mode
            result.metadata["initial_fit_margin"] = fit_margin_value
            result.metadata["initial_fit_origin"] = (
                "image_origin" if anchor_to_origin else "center"
            )

    def setupVectorOverlayDock(self) -> None:
        _vector_overlay_dock_controller_for(self).setup_dock()

    def _onVectorOverlayCanvasSelectionChanged(self, shapes) -> None:
        _vector_overlay_dock_controller_for(self).on_canvas_selection_changed(shapes)

    def _refreshVectorOverlayDock(self) -> None:
        _vector_overlay_dock_controller_for(self).refresh_dock()

    def _applyVectorOverlayFromDock(self, overlay_id: str, payload: dict) -> None:
        _vector_overlay_dock_controller_for(self).apply_from_dock(overlay_id, payload)

    def _resetVectorOverlayFromDock(self, overlay_id: str) -> None:
        _vector_overlay_dock_controller_for(self).reset_from_dock(overlay_id)

    def _alignVectorOverlayFromDock(self, overlay_id: str) -> None:
        _vector_overlay_dock_controller_for(self).align_from_dock(overlay_id)

    def _refitVectorOverlayFromDock(self, overlay_id: str) -> None:
        _vector_overlay_dock_controller_for(self).refit_from_dock(overlay_id)

    def _refitVectorOverlay(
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
        return _vector_overlay_dock_controller_for(self).refit_overlay(
            overlay_id,
            fit_mode=fit_mode,
            fit_margin=fit_margin,
            sync_mode_from_dock=sync_mode_from_dock,
            mark_dirty=mark_dirty,
            sync_large_image=sync_large_image,
            refresh_dock=refresh_dock,
        )

    def _onFitModeApplied(self, mode: str) -> None:
        _vector_overlay_dock_controller_for(self).on_fit_mode_applied(mode)

    def _pairVectorOverlayFromDock(self, overlay_id: str) -> None:
        _vector_overlay_dock_controller_for(self).pair_from_dock(overlay_id)

    def _removeVectorOverlayPairFromDock(self, overlay_id: str, pair_id: str) -> None:
        _vector_overlay_dock_controller_for(self).remove_pair_from_dock(
            overlay_id, pair_id
        )

    def _clearVectorOverlayPairsFromDock(self, overlay_id: str) -> None:
        _vector_overlay_dock_controller_for(self).clear_pairs_from_dock(overlay_id)

    def _selectVectorOverlayPairFromDock(self, overlay_id: str, pair_id: str) -> None:
        _vector_overlay_dock_controller_for(self).select_pair_from_dock(
            overlay_id, pair_id
        )

    def _selectCurrentVectorOverlayPair(self, pair_id: str | None) -> None:
        _vector_overlay_dock_controller_for(self).select_current_pair(pair_id)

    def _setSelectedVectorOverlayLandmarkPair(self, pair_id: str | None) -> None:
        _vector_overlay_dock_controller_for(self).set_selected_landmark_pair(pair_id)

    def _overlay_id_for_pair_id(self, pair_id: str) -> str:
        return _vector_overlay_dock_controller_for(self).overlay_id_for_pair_id(pair_id)

    def _selectedVectorOverlayPairFromShapes(self, shapes) -> tuple[str, str] | None:
        return _vector_overlay_dock_controller_for(self).selected_pair_from_shapes(
            shapes
        )

    def _syncSelectedVectorOverlayPairFromShapes(self, shapes) -> None:
        _vector_overlay_dock_controller_for(self).sync_selected_pair_from_shapes(shapes)

    def _applySelectedVectorOverlayPairHighlight(
        self, overlay_id: str | None, pair_id: str | None
    ) -> None:
        _vector_overlay_dock_controller_for(self).apply_selected_pair_highlight(
            overlay_id, pair_id
        )

    def _selectVectorOverlayPairShapes(self, overlay_id: str, pair_id: str) -> None:
        _vector_overlay_dock_controller_for(self).select_pair_shapes(
            overlay_id, pair_id
        )

    def _currentVectorOverlayId(self) -> str | None:
        return _vector_overlay_dock_controller_for(self).current_overlay_id()

    def importSvgOverlay(self, _value: bool = False) -> None:
        if self.image is None or self.image.isNull():
            self.errorMessage(
                self.tr("Import SVG Overlay"),
                self.tr("Open an image before importing an SVG overlay."),
            )
            return

        start_dir = self.lastOpenDir or str(Path.home())
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Import Vector Overlay"),
            start_dir,
            self.tr("Vector files (*.svg *.ai *.pdf)"),
        )
        if not filename:
            return

        try:
            result = import_vector_shapes(filename)
        except Exception as exc:
            self.errorMessage(
                self.tr("Import Vector Overlay"),
                self.tr("Failed to import vector overlay: %s") % str(exc),
            )
            return

        if not result.shapes:
            self.errorMessage(
                self.tr("Import Vector Overlay"),
                self.tr("No supported vector elements were found."),
            )
            return

        fit_mode = self._vectorOverlayImportFitMode()
        fit_margin = self._vectorOverlayImportFitMargin()
        dock = getattr(self, "vector_overlay_dock", None)
        if isinstance(dock, VectorOverlayDockWidget):
            fit_mode = dock.import_fit_mode()
            fit_margin = dock.import_fit_margin()
            self._setVectorOverlayImportFitMode(fit_mode)
            self._setVectorOverlayImportFitMargin(fit_margin)
        self._fitImportedOverlayToImage(
            result, fit_mode=fit_mode, fit_margin=fit_margin
        )
        self.loadShapes(result.shapes, replace=False)
        self.lastOpenDir = str(Path(filename).parent)

        record = OverlayRecordModel(
            id=str(result.metadata.get("id") or ""),
            source_path=str(filename),
            source_kind=str(result.metadata.get("source_kind", "svg") or "svg"),
            shape_count=int(len(result.shapes)),
            transform=overlay_transform_from_dict(result.metadata.get("transform")),
            metadata=dict(result.metadata or {}),
            source_shapes=list(result.metadata.get("source_shapes") or []),
            editable_shapes=[
                self._editable_shape_vector(shape)
                for shape in list(result.shapes or [])
            ],
            landmark_pairs=[],
        )
        record.metadata.setdefault(
            self._OVERLAY_AUTO_REFIT_KEY,
            str(record.source_kind or "").lower() in {"ai", "pdf"},
        )
        records = self._overlay_records()
        records.append(record)
        self._set_overlay_records(records)
        self._refreshVectorOverlayDock()
        self.setDirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        if hasattr(self, "paintCanvas"):
            try:
                self.paintCanvas()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed repainting canvas after importing vector overlay",
                    exc_info=True,
                )
        self._postVectorOverlayStatus(
            self.tr("Imported %d vector overlay shapes from %s")
            % (len(result.shapes), Path(filename).name)
        )
        warning = str((result.metadata or {}).get("import_warning") or "").strip()
        if warning:
            self._postVectorOverlayStatus(self.tr(warning), 7000)

    def listVectorOverlays(self) -> list[dict]:
        normalized = []
        record_map = {record.id: record for record in self._overlay_records()}
        for layer in self.vectorOverlayLayers():
            overlay_id = str(layer.id or "")
            record_model = record_map.get(overlay_id)
            pair_state_models = list(getattr(record_model, "landmark_pairs", []) or [])
            if not pair_state_models and overlay_id:
                pair_state_models = self._shape_backed_overlay_landmark_pairs(
                    overlay_id
                )
            record = {
                "id": layer.id,
                "source": layer.source_path,
                "source_kind": str(
                    getattr(record_model, "source_kind", "")
                    or dict(layer.metadata or {}).get("source_kind")
                    or "svg"
                ),
                "shape_count": int(layer.shape_count),
                "metadata": dict(layer.metadata or {}),
                "transform": overlay_transform_to_dict(
                    OverlayTransform(
                        tx=layer.transform.tx,
                        ty=layer.transform.ty,
                        sx=layer.transform.sx,
                        sy=layer.transform.sy,
                        rotation_deg=layer.transform.rotation_deg,
                        opacity=layer.opacity,
                        visible=layer.visible,
                        z_order=layer.z_index,
                    )
                ),
                "name": layer.name,
                "source_locked": bool(
                    dict(layer.metadata or {}).get("locked_source", True)
                ),
                "editable_layer_name": str(
                    dict(layer.metadata or {}).get("editable_layer_name")
                    or "Corrections"
                ),
            }
            pairs = (
                self._collect_overlay_landmark_pairs(overlay_id) if overlay_id else []
            )
            explicit_pairs = [
                overlay_landmark_pair_to_dict(pair) for pair in pair_state_models
            ]
            explicit_count = len(explicit_pairs)
            candidate = self._selected_point_pair_candidate(overlay_id)
            record["landmark_summary"] = {
                "matched_count": len(pairs),
                "explicit_count": explicit_count,
                "auto_count": max(0, len(pairs) - explicit_count),
                "labels": [
                    key[0] if not key[1] else f"{key[0]} ({key[1]})"
                    for _src, _dst, key in pairs
                ],
                "explicit_pairs": explicit_pairs,
                "pair_candidate": (
                    {
                        "overlay_label": str(getattr(candidate[0], "label", "") or ""),
                        "image_label": str(getattr(candidate[1], "label", "") or ""),
                    }
                    if candidate is not None
                    else {}
                ),
            }
            normalized.append(record)
        return normalized

    def vectorOverlayLayers(self) -> list[VectorOverlayLayer]:
        layers = []
        for record_model in self._overlay_records():
            overlay_id = str(record_model.id or "")
            editable_shapes = []
            for shape in self._iter_overlay_shapes(overlay_id):
                editable_shapes.append(self._editable_shape_vector(shape))
            record = overlay_record_to_dict(record_model)
            record["editable_shapes"] = editable_shapes
            layer = vector_overlay_layer_from_record(record, shapes=editable_shapes)
            if layer is not None:
                layers.append(layer)
        return layers

    def vectorOverlayLandmarkLayers(self) -> list[LandmarkLayer]:
        layers = []
        record_map = {record.id: record for record in self._overlay_records()}
        for overlay_layer in self.vectorOverlayLayers():
            pairs = []
            record_model = record_map.get(overlay_layer.id)
            landmarks_visible = True
            if record_model is not None:
                landmarks_visible = bool(
                    dict(getattr(record_model, "metadata", {}) or {}).get(
                        "landmarks_visible", True
                    )
                )
            for pair_index, (explicit_pair_id, src, dst, key) in enumerate(
                self._collect_overlay_landmark_pairs_with_ids(overlay_layer.id)
            ):
                pair_id = explicit_pair_id or f"{overlay_layer.id}:{pair_index}"
                pairs.append(
                    LandmarkPair(
                        pair_id=pair_id,
                        source=(float(src[0]), float(src[1])),
                        target=(float(dst[0]), float(dst[1])),
                        key=(str(key[0]), str(key[1])),
                    )
                )
            layers.append(
                LandmarkLayer(
                    id=f"{overlay_layer.id}_landmarks",
                    name=f"{overlay_layer.name} landmarks",
                    visible=landmarks_visible,
                    opacity=1.0,
                    locked=False,
                    z_index=max(overlay_layer.z_index + 1, 1),
                    pairs=pairs,
                )
            )
        return layers

    def setVectorOverlayLandmarkLayerVisible(
        self, overlay_id: str, visible: bool
    ) -> bool:
        overlay_index, current_record = self._overlay_record_model(overlay_id)
        if overlay_index is None or current_record is None:
            return False
        visible_flag = bool(visible)
        metadata = dict(current_record.metadata or {})
        if bool(metadata.get("landmarks_visible", True)) == visible_flag:
            return False
        metadata["landmarks_visible"] = visible_flag
        updated_record = OverlayRecordModel(
            id=current_record.id,
            source_path=current_record.source_path,
            source_kind=current_record.source_kind,
            transform=current_record.transform,
            shape_count=current_record.shape_count,
            metadata=metadata,
            source_shapes=list(current_record.source_shapes or []),
            editable_shapes=list(current_record.editable_shapes or []),
            landmark_pairs=list(current_record.landmark_pairs or []),
        )
        records = self._overlay_records()
        records[overlay_index] = updated_record
        self._set_overlay_records(records)
        for shape in self._iter_overlay_shapes(overlay_id):
            other = dict(getattr(shape, "other_data", {}) or {})
            other["overlay_landmarks_visible"] = visible_flag
            shape.other_data = other
        if not visible_flag and str(
            getattr(self, "_selected_overlay_landmark_pair_id", "") or ""
        ):
            active_pair = str(
                getattr(self, "_selected_overlay_landmark_pair_id", "") or ""
            )
            for pair in self.vectorOverlayLandmarkLayers():
                if pair.id == f"{overlay_id}_landmarks":
                    if any(
                        str(item.pair_id or "") == active_pair
                        for item in list(pair.pairs or [])
                    ):
                        self._setSelectedVectorOverlayLandmarkPair(None)
                        break
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas.update()
        self._queueVectorOverlayLargeImageRefresh(sync_document=True)
        self._refreshVectorOverlayDock()
        if hasattr(self, "setDirty"):
            self.setDirty()
        return True

    def currentAnnotationLayer(self) -> AnnotationLayer:
        canvas = getattr(self, "canvas", None)
        shapes = [
            shape
            for shape in list(getattr(canvas, "shapes", []) or [])
            if "overlay_id" not in dict(getattr(shape, "other_data", {}) or {})
        ]
        layer_visible = True
        if shapes:
            layer_visible = all(
                bool(getattr(shape, "visible", True)) for shape in shapes
            )
        return AnnotationLayer(
            id="annotations",
            name="Annotations",
            visible=layer_visible,
            opacity=1.0,
            locked=False,
            z_index=100,
            shapes=shapes,
        )

    def _iter_overlay_shapes(self, overlay_id: str):
        canvas = getattr(self, "canvas", None)
        for shape in list(getattr(canvas, "shapes", []) or []):
            other = dict(getattr(shape, "other_data", {}) or {})
            if other.get("overlay_id") == overlay_id:
                yield shape

    def _iter_non_overlay_shapes(self):
        canvas = getattr(self, "canvas", None)
        for shape in list(getattr(canvas, "shapes", []) or []):
            other = dict(getattr(shape, "other_data", {}) or {})
            if "overlay_id" not in other:
                yield shape

    def _selected_point_pair_candidate(self, overlay_id: str):
        canvas = getattr(self, "canvas", None)
        selected = list(getattr(canvas, "selectedShapes", []) or [])
        if len(selected) != 2:
            return None
        point_shapes = [
            shape
            for shape in selected
            if str(getattr(shape, "shape_type", "") or "").lower() == "point"
            and getattr(shape, "points", None)
        ]
        if len(point_shapes) != 2:
            return None
        overlay_shape = None
        image_shape = None
        for shape in point_shapes:
            other = dict(getattr(shape, "other_data", {}) or {})
            if other.get("overlay_id") == overlay_id:
                overlay_shape = shape
            elif "overlay_id" not in other:
                image_shape = shape
        if overlay_shape is None or image_shape is None:
            return None
        return overlay_shape, image_shape

    def _find_image_landmark_pair_shape(self, pair_id: str):
        if not pair_id:
            return None
        for shape in self._iter_non_overlay_shapes():
            other = dict(getattr(shape, "other_data", {}) or {})
            if str(other.get("overlay_landmark_pair_id") or "") == str(pair_id):
                return shape
        return None

    def _landmark_key_for_shape(self, shape) -> tuple[str, str]:
        label = str(getattr(shape, "label", "") or "").strip()
        group_id = getattr(shape, "group_id", None)
        return (label, "" if group_id in (None, "") else str(group_id))

    def _collect_overlay_landmark_pairs_with_ids(
        self, overlay_id: str
    ) -> list[
        tuple[str | None, tuple[float, float], tuple[float, float], tuple[str, str]]
    ]:
        explicit_pairs = []
        explicit_overlay = {}
        explicit_image = {}
        overlay_points = {}
        for shape in self._iter_overlay_shapes(overlay_id):
            if str(getattr(shape, "shape_type", "") or "").lower() != "point":
                continue
            if not getattr(shape, "points", None):
                continue
            coords = (
                float(shape.points[0].x()),
                float(shape.points[0].y()),
            )
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if pair_id:
                explicit_overlay[pair_id] = (
                    coords,
                    self._landmark_key_for_shape(shape),
                )
                continue
            overlay_points[self._landmark_key_for_shape(shape)] = coords

        image_points = {}
        for shape in self._iter_non_overlay_shapes():
            if str(getattr(shape, "shape_type", "") or "").lower() != "point":
                continue
            if not getattr(shape, "points", None):
                continue
            coords = (
                float(shape.points[0].x()),
                float(shape.points[0].y()),
            )
            other = dict(getattr(shape, "other_data", {}) or {})
            pair_id = str(other.get("overlay_landmark_pair_id") or "")
            if pair_id:
                explicit_image[pair_id] = (coords, self._landmark_key_for_shape(shape))
                continue
            image_points[self._landmark_key_for_shape(shape)] = coords

        for pair_id, (src, key) in explicit_overlay.items():
            image_entry = explicit_image.get(pair_id)
            if image_entry is None:
                continue
            explicit_pairs.append((pair_id, src, image_entry[0], key))

        pairs = []
        for key, src in overlay_points.items():
            dst = image_points.get(key)
            if dst is None:
                continue
            pairs.append((None, src, dst, key))
        return explicit_pairs + pairs

    def _collect_overlay_landmark_pairs(
        self, overlay_id: str
    ) -> list[tuple[tuple[float, float], tuple[float, float], tuple[str, str]]]:
        return [
            (src, dst, key)
            for _pair_id, src, dst, key in self._collect_overlay_landmark_pairs_with_ids(
                overlay_id
            )
        ]

    def _overlay_record(self, overlay_id: str) -> tuple[int, dict] | tuple[None, None]:
        if not isinstance(getattr(self, "otherData", None), dict):
            return None, None
        raw = self.otherData.get("svg_overlays")
        if not isinstance(raw, list):
            return None, None
        for idx, overlay in enumerate(raw):
            if str((overlay or {}).get("id") or "") == str(overlay_id):
                return idx, dict(overlay or {})
        return None, None

    def buildVectorOverlayDocument(self, overlay_id: str) -> OverlayDocument | None:
        _overlay_index, record_model = self._overlay_record_model(overlay_id)
        if record_model is None:
            return None
        metadata = dict(record_model.metadata or {})
        layer = next(
            (item for item in self.vectorOverlayLayers() if item.id == str(overlay_id)),
            None,
        )
        if layer is None:
            return None
        return OverlayDocument(
            source_path=str(layer.source_path or record_model.source_path or ""),
            layer_name=str(
                metadata.get("layer_name") or Path(str(layer.source_path or "")).stem
            ),
            transform=record_model.transform,
            shapes=list(layer.shapes),
            source_kind=str(record_model.source_kind or "svg"),
            source_shapes=list(record_model.source_shapes or []),
            landmark_pairs=[
                overlay_landmark_pair_to_dict(pair)
                for pair in list(record_model.landmark_pairs or [])
            ],
        )

    def _overlay_bounds_center(self, overlay_id: str) -> tuple[float, float]:
        return _vector_overlay_dock_controller_for(self).overlay_bounds_center(
            overlay_id
        )

    def _sync_overlay_visibility_items(self, overlay_id: str, visible: bool) -> None:
        _vector_overlay_dock_controller_for(self).sync_overlay_visibility_items(
            overlay_id, visible
        )

    def setAllVectorOverlaysVisible(self, visible: bool) -> int:
        return _vector_overlay_dock_controller_for(self).set_all_overlays_visible(
            visible
        )

    def toggleVectorOverlaysVisible(self, value: bool = False) -> None:
        _vector_overlay_dock_controller_for(self).toggle_overlays_visible(value)

    def _syncVectorOverlayActionState(self) -> None:
        _vector_overlay_dock_controller_for(self).sync_action_state()

    def setVectorOverlayTransform(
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
        return _vector_overlay_dock_controller_for(self).set_overlay_transform(
            overlay_id,
            tx=tx,
            ty=ty,
            sx=sx,
            sy=sy,
            rotation_deg=rotation_deg,
            opacity=opacity,
            visible=visible,
            z_order=z_order,
            refresh_dock=refresh_dock,
            pivot=pivot,
        )

    def alignVectorOverlayFromLandmarks(self, overlay_id: str) -> int:
        return _vector_overlay_dock_controller_for(self).align_from_landmarks(
            overlay_id
        )

    def pairSelectedVectorOverlayLandmarks(self, overlay_id: str) -> str:
        return _vector_overlay_dock_controller_for(self).pair_selected_landmarks(
            overlay_id
        )

    def removeVectorOverlayLandmarkPair(self, overlay_id: str, pair_id: str) -> bool:
        return _vector_overlay_dock_controller_for(self).remove_landmark_pair(
            overlay_id, pair_id
        )

    def clearVectorOverlayLandmarkPairs(self, overlay_id: str) -> int:
        return _vector_overlay_dock_controller_for(self).clear_landmark_pairs(
            overlay_id
        )

    def exportVectorOverlay(
        self,
        _value: bool = False,
        *,
        overlay_id: str | None = None,
        output_path: str | None = None,
    ) -> str | None:
        return _vector_overlay_dock_controller_for(self).export_overlay(
            _value,
            overlay_id=overlay_id,
            output_path=output_path,
        )
