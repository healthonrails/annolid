"""Interactive on-canvas Spatial Calibration dialog (ruler, circle rim & 4-corner homography).

Pure Qt (QPainter) + NumPy implementation with zero eager ``pandas`` or ``matplotlib``
imports so it runs cleanly in lean ``annolid[gui]`` installs and frozen bundles.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.postprocessing.spatial_calibration import (
    CalibrationError,
    PlanarCalibration,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

__all__ = [
    "CalibrationCanvas",
    "SpatialCalibrationDialog",
]

_CORNER_LABELS: Tuple[str, ...] = ("TL (0, 0)", "TR (W, 0)", "BR (W, H)", "BL (0, H)")


def _load_preview_qimage(path: Path) -> Optional[QtGui.QImage]:
    """Load an image or first frame of a video into a ``QImage``."""
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    suffix = p.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        img = QtGui.QImage(str(p))
        return img if not img.isNull() else None
    try:
        import cv2

        cap = cv2.VideoCapture(str(p))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(
            rgb.data, w, h, int(rgb.strides[0]), QtGui.QImage.Format_RGB888
        )
        return qimg.copy()
    except Exception as exc:
        logger.debug("Could not extract preview frame from %s: %s", p, exc)
        return None


class CalibrationCanvas(QtWidgets.QWidget):
    """Interactive frame viewer supporting point placement, dragging, and metric grid overlay."""

    pointsChanged = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._image: Optional[QtGui.QImage] = None
        self._points: List[Tuple[float, float]] = []
        self._mode: str = (
            "ruler"  # "ruler" (2 pts), "circle" (3..8 rim pts), or "homography" (4 pts)
        )
        self._calibration: Optional[PlanarCalibration] = None
        self._arena_dims_cm: Tuple[float, float] = (50.0, 50.0)
        self._ruler_length_cm: float = 20.0
        self._circle_diameter_cm: float = 90.0
        self._fitted_circle_px: Optional[Tuple[float, float, float]] = None
        self._drag_index: Optional[int] = None
        self._img_rect = QtCore.QRectF()
        self.setMinimumSize(460, 320)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    @property
    def points(self) -> List[Tuple[float, float]]:
        return list(self._points)

    def max_points(self) -> int:
        if self._mode == "ruler":
            return 2
        if self._mode == "circle":
            return 8
        return 4

    def set_mode(self, mode: str) -> None:
        raw = str(mode or "ruler").strip().lower()
        norm = raw if raw in {"ruler", "circle", "homography"} else "ruler"
        if norm != self._mode:
            self._mode = norm
            self._points = self._points[: self.max_points()]
            self._calibration = None
            self._fitted_circle_px = None
            self.pointsChanged.emit()
            self.update()

    def set_image(self, image: Optional[QtGui.QImage]) -> None:
        self._image = image.copy() if image is not None and not image.isNull() else None
        self.update()

    def set_points(self, points: List[Tuple[float, float]]) -> None:
        self._points = [(float(p[0]), float(p[1])) for p in points[: self.max_points()]]
        self.pointsChanged.emit()
        self.update()

    def clear_points(self) -> None:
        self._points.clear()
        self._calibration = None
        self.pointsChanged.emit()
        self.update()

    def undo_point(self) -> None:
        if self._points:
            self._points.pop()
            self._calibration = None
            self.pointsChanged.emit()
            self.update()

    def set_overlay_calibration(
        self,
        calibration: Optional[PlanarCalibration],
        *,
        arena_dims_cm: Tuple[float, float] = (50.0, 50.0),
        ruler_length_cm: float = 20.0,
        circle_diameter_cm: float = 90.0,
        fitted_circle_px: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        self._calibration = calibration
        self._arena_dims_cm = (float(arena_dims_cm[0]), float(arena_dims_cm[1]))
        self._ruler_length_cm = float(ruler_length_cm)
        self._circle_diameter_cm = float(circle_diameter_cm)
        self._fitted_circle_px = fitted_circle_px
        self.update()

    def _compute_image_rect(self) -> QtCore.QRectF:
        w = max(1.0, float(self.width()) - 16.0)
        h = max(1.0, float(self.height()) - 16.0)
        if self._image is None or self._image.isNull():
            return QtCore.QRectF(8.0, 8.0, w, h)
        iw = max(1.0, float(self._image.width()))
        ih = max(1.0, float(self._image.height()))
        scale = min(w / iw, h / ih)
        rw, rh = iw * scale, ih * scale
        rx = (float(self.width()) - rw) * 0.5
        ry = (float(self.height()) - rh) * 0.5
        return QtCore.QRectF(rx, ry, rw, rh)

    def _image_size(self) -> Tuple[float, float]:
        if self._image is not None and not self._image.isNull():
            return float(self._image.width()), float(self._image.height())
        return max(1.0, float(self._img_rect.width())), max(
            1.0, float(self._img_rect.height())
        )

    def _img_to_widget(self, x_px: float, y_px: float) -> QtCore.QPointF:
        iw, ih = self._image_size()
        r = self._img_rect
        wx = r.left() + (float(x_px) / iw) * r.width()
        wy = r.top() + (float(y_px) / ih) * r.height()
        return QtCore.QPointF(wx, wy)

    def _widget_to_img(self, pos: QtCore.QPointF) -> Optional[Tuple[float, float]]:
        r = self._img_rect
        if r.width() <= 1e-6 or r.height() <= 1e-6:
            return None
        iw, ih = self._image_size()
        nx = (float(pos.x()) - r.left()) / r.width()
        ny = (float(pos.y()) - r.top()) / r.height()
        if nx < -0.02 or nx > 1.02 or ny < -0.02 or ny > 1.02:
            return None
        return (
            max(0.0, min(iw, nx * iw)),
            max(0.0, min(ih, ny * ih)),
        )

    def _hit_test_point(
        self, pos: QtCore.QPointF, radius_px: float = 11.0
    ) -> Optional[int]:
        for idx, (px, py) in enumerate(self._points):
            wp = self._img_to_widget(px, py)
            if math.hypot(wp.x() - pos.x(), wp.y() - pos.y()) <= radius_px:
                return idx
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        self._img_rect = self._compute_image_rect()
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        hit = self._hit_test_point(pos)
        if hit is not None:
            self._drag_index = hit
            return
        img_pt = self._widget_to_img(pos)
        if img_pt is None:
            return
        if len(self._points) < self.max_points():
            self._points.append(img_pt)
            self.pointsChanged.emit()
            self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_index is None:
            return
        pos = (
            event.position()
            if hasattr(event, "position")
            else QtCore.QPointF(event.pos())
        )
        img_pt = self._widget_to_img(pos)
        if img_pt is not None and 0 <= self._drag_index < len(self._points):
            self._points[self._drag_index] = img_pt
            self.pointsChanged.emit()
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_index = None

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QtGui.QColor("#0f172a"))
        self._img_rect = self._compute_image_rect()

        if self._image is not None and not self._image.isNull():
            painter.drawImage(self._img_rect, self._image)
        else:
            painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1, Qt.DashLine))
            painter.drawRect(self._img_rect)
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                self._img_rect,
                Qt.AlignCenter,
                "Load an image/video frame or click directly on the canvas to place calibration points.",
            )

        # Draw rectified metric grid in 4-corner homography mode
        if (
            self._mode == "homography"
            and self._calibration is not None
            and self._calibration.mode == "homography"
        ):
            self._draw_metric_grid(painter)

        # Draw ruler line or 4-corner quad
        widget_pts = [self._img_to_widget(x, y) for x, y in self._points]
        if self._mode == "ruler" and len(widget_pts) == 2:
            pen = QtGui.QPen(QtGui.QColor("#38bdf8"), 2.5)
            painter.setPen(pen)
            painter.drawLine(widget_pts[0], widget_pts[1])
            mid = QtCore.QPointF(
                0.5 * (widget_pts[0].x() + widget_pts[1].x()),
                0.5 * (widget_pts[0].y() + widget_pts[1].y()) - 12.0,
            )
            dist_px = math.hypot(
                self._points[1][0] - self._points[0][0],
                self._points[1][1] - self._points[0][1],
            )
            scale_txt = (
                f"{self._ruler_length_cm:.1f} cm ({dist_px:.1f} px · "
                f"{self._calibration.px_per_cm_nominal:.2f} px/cm)"
                if self._calibration is not None
                else f"{dist_px:.1f} px"
            )
            painter.setPen(QtGui.QColor("#e0f2fe"))
            painter.drawText(mid, scale_txt)
        elif self._mode == "circle" and self._fitted_circle_px is not None:
            cx, cy, rad = self._fitted_circle_px
            c_w = self._img_to_widget(cx, cy)
            e_w = self._img_to_widget(cx + rad, cy)
            n_w = self._img_to_widget(cx, cy - rad)
            rx_w = abs(e_w.x() - c_w.x())
            ry_w = abs(c_w.y() - n_w.y())
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 2.0, Qt.DashLine))
            painter.drawEllipse(c_w, rx_w, ry_w)
            painter.drawLine(
                QtCore.QPointF(c_w.x() - 6.0, c_w.y()),
                QtCore.QPointF(c_w.x() + 6.0, c_w.y()),
            )
            painter.drawLine(
                QtCore.QPointF(c_w.x(), c_w.y() - 6.0),
                QtCore.QPointF(c_w.x(), c_w.y() + 6.0),
            )
            scale_txt = (
                f"Ø {self._circle_diameter_cm:.1f} cm (r={rad:.1f} px · "
                f"{self._calibration.px_per_cm_nominal:.2f} px/cm)"
                if self._calibration is not None
                else f"r={rad:.1f} px"
            )
            painter.setPen(QtGui.QColor("#e0f2fe"))
            painter.drawText(QtCore.QPointF(c_w.x() + 8.0, c_w.y() - 8.0), scale_txt)
        elif self._mode == "homography" and len(widget_pts) >= 2:
            pen = QtGui.QPen(QtGui.QColor("#22c55e"), 2.0)
            painter.setPen(pen)
            for idx in range(len(widget_pts) - 1):
                painter.drawLine(widget_pts[idx], widget_pts[idx + 1])
            if len(widget_pts) == 4:
                painter.drawLine(widget_pts[3], widget_pts[0])

        # Draw draggable handles
        for idx, wp in enumerate(widget_pts):
            painter.setBrush(QtGui.QColor("#f59e0b"))
            painter.setPen(QtGui.QPen(QtGui.QColor("#0f172a"), 2.0))
            painter.drawEllipse(wp, 6.0, 6.0)
            tag = (
                f"P{idx + 1}"
                if self._mode == "ruler"
                else (f"R{idx + 1}" if self._mode == "circle" else _CORNER_LABELS[idx])
            )
            painter.setPen(QtGui.QColor("#fef08a"))
            painter.drawText(QtCore.QPointF(wp.x() + 9.0, wp.y() - 6.0), tag)

        painter.end()

    def _draw_metric_grid(self, painter: QtGui.QPainter) -> None:
        cal = self._calibration
        if cal is None:
            return
        w_cm, h_cm = self._arena_dims_cm
        if w_cm <= 0 or h_cm <= 0:
            return
        step = max(1.0, round(min(w_cm, h_cm) / 5.0))
        pen = QtGui.QPen(QtGui.QColor(56, 189, 248, 150), 1.0, Qt.DashLine)
        painter.setPen(pen)
        try:
            xs_vals = np.arange(step, w_cm, step, dtype=np.float64)
            ys_vals = np.arange(step, h_cm, step, dtype=np.float64)
            for gx in xs_vals:
                px, py = cal.unproject_points([gx, gx], [0.0, h_cm])
                if np.all(np.isfinite(px)) and np.all(np.isfinite(py)):
                    painter.drawLine(
                        self._img_to_widget(float(px[0]), float(py[0])),
                        self._img_to_widget(float(px[1]), float(py[1])),
                    )
            for gy in ys_vals:
                px, py = cal.unproject_points([0.0, w_cm], [gy, gy])
                if np.all(np.isfinite(px)) and np.all(np.isfinite(py)):
                    painter.drawLine(
                        self._img_to_widget(float(px[0]), float(py[0])),
                        self._img_to_widget(float(px[1]), float(py[1])),
                    )
        except (CalibrationError, ValueError, np.linalg.LinAlgError) as exc:
            logger.debug("Could not render spatial calibration grid overlay: %s", exc)


class SpatialCalibrationDialog(QtWidgets.QDialog):
    """Interactive dialog to calibrate ``px/cm`` or 4-corner planar homography on a frame."""

    calibrationApplied = QtCore.Signal(object)

    def __init__(
        self,
        *,
        image: Optional[QtGui.QImage] = None,
        source_path: Optional[Path | str] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Spatial Calibration (Ruler, Circular Arena & Planar Homography)"
        )
        self.resize(820, 640)
        self._source_path: Optional[Path] = (
            Path(source_path).expanduser().resolve()
            if source_path and str(source_path).strip()
            else None
        )
        self._calibration: Optional[PlanarCalibration] = None
        self._saved_path: Optional[Path] = None
        self._build_ui()

        if image is not None and not image.isNull():
            self.canvas.set_image(image)
        elif self._source_path is not None and self._source_path.is_file():
            loaded = _load_preview_qimage(self._source_path)
            if loaded is not None:
                self.canvas.set_image(loaded)

    @property
    def calibration(self) -> Optional[PlanarCalibration]:
        return self._calibration

    @property
    def saved_path(self) -> Optional[Path]:
        return self._saved_path

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Mode and physical dimensions bar
        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(QtWidgets.QLabel("Mode:"))
        self.mode_combo = QtWidgets.QComboBox(self)
        self.mode_combo.addItem("2-Point Ruler (Uniform px/cm)", "ruler")
        self.mode_combo.addItem("4-Corner Perspective Homography", "homography")
        self.mode_combo.addItem("Circular Arena (3+ Rim Points)", "circle")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_row.addWidget(self.mode_combo)

        self.ruler_label = QtWidgets.QLabel("Known length (cm):")
        self.ruler_length_spin = QtWidgets.QDoubleSpinBox(self)
        self.ruler_length_spin.setRange(0.01, 10000.0)
        self.ruler_length_spin.setDecimals(2)
        self.ruler_length_spin.setValue(40.0)
        self.ruler_length_spin.valueChanged.connect(self._recompute_calibration)
        top_row.addWidget(self.ruler_label)
        top_row.addWidget(self.ruler_length_spin)

        self.diameter_label = QtWidgets.QLabel("Arena Ø (cm):")
        self.diameter_cm_spin = QtWidgets.QDoubleSpinBox(self)
        self.diameter_cm_spin.setRange(0.01, 10000.0)
        self.diameter_cm_spin.setDecimals(2)
        self.diameter_cm_spin.setValue(90.0)
        self.diameter_cm_spin.valueChanged.connect(self._recompute_calibration)
        top_row.addWidget(self.diameter_label)
        top_row.addWidget(self.diameter_cm_spin)

        self.width_label = QtWidgets.QLabel("Arena W (cm):")
        self.width_cm_spin = QtWidgets.QDoubleSpinBox(self)
        self.width_cm_spin.setRange(0.01, 10000.0)
        self.width_cm_spin.setDecimals(2)
        self.width_cm_spin.setValue(50.0)
        self.width_cm_spin.valueChanged.connect(self._recompute_calibration)

        self.height_label = QtWidgets.QLabel("Arena H (cm):")
        self.height_cm_spin = QtWidgets.QDoubleSpinBox(self)
        self.height_cm_spin.setRange(0.01, 10000.0)
        self.height_cm_spin.setDecimals(2)
        self.height_cm_spin.setValue(50.0)
        self.height_cm_spin.valueChanged.connect(self._recompute_calibration)

        top_row.addWidget(self.width_label)
        top_row.addWidget(self.width_cm_spin)
        top_row.addWidget(self.height_label)
        top_row.addWidget(self.height_cm_spin)
        top_row.addStretch(1)
        root.addLayout(top_row)

        self.hint_label = QtWidgets.QLabel(self)
        self.hint_label.setWordWrap(True)
        root.addWidget(self.hint_label)

        self.canvas = CalibrationCanvas(self)
        self.canvas.pointsChanged.connect(self._recompute_calibration)
        root.addWidget(self.canvas, 1)

        self.result_label = QtWidgets.QLabel(
            "Place calibration points on the frame above.", self
        )
        self.result_label.setWordWrap(True)
        root.addWidget(self.result_label)

        # Action footer
        btn_row = QtWidgets.QHBoxLayout()
        self.load_media_btn = QtWidgets.QPushButton("Load Frame / Video…", self)
        self.load_media_btn.clicked.connect(self._browse_media)
        self.median_bg_btn = QtWidgets.QPushButton("Median Background", self)
        self.median_bg_btn.setToolTip(
            "Build an animal-free median background image from the loaded video so arena corners are unobstructed"
        )
        self.median_bg_btn.clicked.connect(self._load_median_background)
        self.load_lens_btn = QtWidgets.QPushButton("Lens Undistortion…", self)
        self.load_lens_btn.setToolTip(
            "Optionally load radial distortion intrinsics (JSON or Anipose calibration.toml) for wide-angle cameras"
        )
        self.load_lens_btn.clicked.connect(self._browse_lens_profile)
        self._lens_camera_matrix: Optional[List[List[float]]] = None
        self._lens_dist_coeffs: Optional[List[float]] = None
        self.undo_btn = QtWidgets.QPushButton("Undo Point", self)
        self.undo_btn.clicked.connect(self.canvas.undo_point)
        self.clear_btn = QtWidgets.QPushButton("Clear", self)
        self.clear_btn.clicked.connect(self.canvas.clear_points)
        self.save_json_btn = QtWidgets.QPushButton("Save Calibration JSON…", self)
        self.save_json_btn.clicked.connect(self._save_calibration_json)
        self.save_json_btn.setEnabled(False)

        self.apply_btn = QtWidgets.QPushButton("Apply Calibration", self)
        self.apply_btn.setDefault(True)
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply_and_accept)
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)

        btn_row.addWidget(self.load_media_btn)
        btn_row.addWidget(self.median_bg_btn)
        btn_row.addWidget(self.load_lens_btn)
        btn_row.addWidget(self.undo_btn)
        btn_row.addWidget(self.clear_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.save_json_btn)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.apply_btn)
        root.addLayout(btn_row)

        self._on_mode_changed()

    def _current_mode(self) -> str:
        return str(self.mode_combo.currentData() or "ruler")

    def _on_mode_changed(self) -> None:
        mode = self._current_mode()
        is_ruler = mode == "ruler"
        is_circle = mode == "circle"
        is_homography = mode == "homography"
        self.ruler_label.setVisible(is_ruler)
        self.ruler_length_spin.setVisible(is_ruler)
        self.diameter_label.setVisible(is_circle)
        self.diameter_cm_spin.setVisible(is_circle)
        self.width_label.setVisible(is_homography)
        self.width_cm_spin.setVisible(is_homography)
        self.height_label.setVisible(is_homography)
        self.height_cm_spin.setVisible(is_homography)
        if is_ruler:
            self.hint_label.setText(
                "Click 2 endpoints along a known physical edge (e.g., arena wall or ruler) "
                "and enter its length in cm. Drag points to refine."
            )
        elif is_circle:
            self.hint_label.setText(
                "Click 3 to 8 non-collinear points around a circular arena rim (e.g., Barnes Maze, "
                "Water Maze, or circular Open Field) and enter the physical diameter in cm."
            )
        else:
            self.hint_label.setText(
                "Click the 4 floor corners of a rectangular arena in clockwise order: "
                "Top-Left → Top-Right → Bottom-Right → Bottom-Left, then enter arena width and height (cm)."
            )
        self.canvas.set_mode(mode)
        self._recompute_calibration()

    def set_lens_distortion(
        self,
        camera_matrix: List[List[float]],
        dist_coeffs: List[float],
    ) -> None:
        self._lens_camera_matrix = [[float(v) for v in row] for row in camera_matrix]
        self._lens_dist_coeffs = [float(v) for v in dist_coeffs]
        self._recompute_calibration()

    def _browse_lens_profile(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Lens Intrinsics (JSON or Anipose calibration.toml)",
            "",
            "Calibration Files (*.json *.toml)",
        )
        if not path:
            return
        p = Path(path)
        try:
            if p.suffix.lower() == ".toml":
                from annolid.postprocessing.multicam_3d import (
                    load_anipose_calibration_toml,
                )

                mc = load_anipose_calibration_toml(p)
                first_cam = mc.cameras[mc.camera_names[0]]
                self.set_lens_distortion(
                    first_cam.matrix.tolist(), first_cam.distortions.tolist()
                )
            else:
                import json

                payload = json.loads(p.read_text(encoding="utf-8"))
                self.set_lens_distortion(
                    payload["camera_matrix"], payload["dist_coeffs"]
                )
            self.result_label.setText(f"Loaded radial lens profile: {p.name}")
        except Exception as exc:
            self.result_label.setText(f"Failed to load lens profile: {exc}")

    def _browse_media(self) -> None:
        path_str, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Reference Frame or Video",
            str(self._source_path.parent) if self._source_path else "",
            "Images & Videos (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if not path_str:
            return
        p = Path(path_str).expanduser().resolve()
        img = _load_preview_qimage(p)
        if img is None:
            QtWidgets.QMessageBox.warning(
                self, "Could Not Load Frame", f"Unable to read a frame from:\n{p}"
            )
            return
        self._source_path = p
        self.canvas.set_image(img)

    def _load_median_background(self) -> None:
        if self._source_path is None or not self._source_path.is_file():
            self.result_label.setText(
                "Load a video file first before extracting a median background frame."
            )
            return
        try:
            import cv2
            from annolid.services.classic_analysis import (
                extract_median_background_image,
            )

            bg_bgr = extract_median_background_image(self._source_path, num_frames=35)
            rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            qimg = QtGui.QImage(
                rgb.data, w, h, int(rgb.strides[0]), QtGui.QImage.Format_RGB888
            ).copy()
            self.canvas.set_image(qimg)
            self.result_label.setText(
                f"Loaded median background frame from {self._source_path.name}."
            )
        except Exception as exc:
            self.result_label.setText(f"Could not build median background: {exc}")

    @staticmethod
    def _fit_circle_px(
        pts: List[Tuple[float, float]],
    ) -> Optional[Tuple[float, float, float]]:
        if len(pts) < 3:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        xs, ys = arr[:, 0], arr[:, 1]
        a_mat = np.column_stack([2.0 * xs, 2.0 * ys, np.ones(len(pts))])
        rhs = xs * xs + ys * ys
        try:
            sol, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return None
        cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = cx * cx + cy * cy + c_val
        if not math.isfinite(r2) or r2 <= 1e-9:
            return None
        return (cx, cy, math.sqrt(r2))

    def _recompute_calibration(self) -> None:
        pts = self.canvas.points
        mode = self._current_mode()
        self._calibration = None
        fitted_circle: Optional[Tuple[float, float, float]] = None

        if mode == "ruler":
            if len(pts) < 2:
                self.result_label.setText(
                    f"Placed {len(pts)}/2 ruler points. Click on the frame to place remaining points."
                )
            else:
                try:
                    cal = PlanarCalibration.from_ruler_points(
                        pts[0],
                        pts[1],
                        self.ruler_length_spin.value(),
                        source=str(self._source_path) if self._source_path else None,
                        camera_matrix=self._lens_camera_matrix,
                        dist_coeffs=self._lens_dist_coeffs,
                    )
                    self._calibration = cal
                    dist_px = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                    self.result_label.setText(
                        f"Calibrated (Uniform): {cal.px_per_cm_nominal:.3f} px/cm "
                        f"({dist_px:.1f} px = {self.ruler_length_spin.value():.2f} cm)."
                    )
                except CalibrationError as exc:
                    self.result_label.setText(f"Calibration error: {exc}")
        elif mode == "circle":
            if len(pts) < 3:
                self.result_label.setText(
                    f"Placed {len(pts)}/3+ rim points. Click at least {3 - len(pts)} more non-collinear point(s) on the circular arena rim."
                )
            else:
                try:
                    cal = PlanarCalibration.from_circle_rim_points(
                        pts,
                        self.diameter_cm_spin.value(),
                        source=str(self._source_path) if self._source_path else None,
                        camera_matrix=self._lens_camera_matrix,
                        dist_coeffs=self._lens_dist_coeffs,
                    )
                    self._calibration = cal
                    fitted_circle = self._fit_circle_px(pts)
                    rad_txt = (
                        f"center=({fitted_circle[0]:.1f}, {fitted_circle[1]:.1f}), r={fitted_circle[2]:.1f} px · "
                        if fitted_circle is not None
                        else ""
                    )
                    self.result_label.setText(
                        f"Calibrated (Circular Arena): {cal.px_per_cm_nominal:.3f} px/cm "
                        f"({rad_txt}Ø = {self.diameter_cm_spin.value():.2f} cm)."
                    )
                except CalibrationError as exc:
                    self.result_label.setText(f"Calibration error: {exc}")
        else:
            if len(pts) < 4:
                self.result_label.setText(
                    f"Placed {len(pts)}/4 arena corners. Next: {_CORNER_LABELS[len(pts)]}."
                )
            else:
                try:
                    cal = PlanarCalibration.from_rectangle_corners(
                        pts,
                        self.width_cm_spin.value(),
                        self.height_cm_spin.value(),
                        source=str(self._source_path) if self._source_path else None,
                        camera_matrix=self._lens_camera_matrix,
                        dist_coeffs=self._lens_dist_coeffs,
                    )
                    self._calibration = cal
                    rmse_mm = (
                        cal.reprojection_rmse_cm * 10.0
                        if cal.reprojection_rmse_cm is not None
                        else 0.0
                    )
                    self.result_label.setText(
                        f"Calibrated (Planar Homography): ~{cal.px_per_cm_nominal:.3f} px/cm nominal "
                        f"· RMS reprojection error = {rmse_mm:.3f} mm."
                    )
                except CalibrationError as exc:
                    self.result_label.setText(f"Calibration error: {exc}")

        self.canvas.set_overlay_calibration(
            self._calibration,
            arena_dims_cm=(self.width_cm_spin.value(), self.height_cm_spin.value()),
            ruler_length_cm=self.ruler_length_spin.value(),
            circle_diameter_cm=self.diameter_cm_spin.value(),
            fitted_circle_px=fitted_circle,
        )
        valid = self._calibration is not None
        self.save_json_btn.setEnabled(valid)
        self.apply_btn.setEnabled(valid)

    def build_payload(self) -> Dict[str, Any]:
        """Build a JSON-serializable calibration payload compatible with ``PlanarCalibration.load``."""
        if self._calibration is None:
            raise CalibrationError("Calibration is not yet complete.")
        payload = self._calibration.to_dict()
        pts = [[round(float(x), 3), round(float(y), 3)] for x, y in self.canvas.points]
        mode = self._current_mode()
        if mode == "ruler":
            payload["px_per_cm"] = round(float(self._calibration.px_per_cm_nominal), 6)
            payload["ruler_points_px"] = pts
            payload["ruler_length_cm"] = round(float(self.ruler_length_spin.value()), 4)
        elif mode == "circle":
            payload["px_per_cm"] = round(float(self._calibration.px_per_cm_nominal), 6)
            payload["circle_rim_points_px"] = pts
            payload["circle_diameter_cm"] = round(
                float(self.diameter_cm_spin.value()), 4
            )
            fitted = self._fit_circle_px(self.canvas.points)
            if fitted is not None:
                payload["circle_center_px"] = [
                    round(fitted[0], 3),
                    round(fitted[1], 3),
                ]
                payload["circle_radius_px"] = round(fitted[2], 3)
        else:
            payload["src_points_px"] = pts
            payload["width_cm"] = round(float(self.width_cm_spin.value()), 4)
            payload["height_cm"] = round(float(self.height_cm_spin.value()), 4)
            if pts:
                payload["reference_point_px"] = [
                    round(sum(p[0] for p in pts) / float(len(pts)), 3),
                    round(sum(p[1] for p in pts) / float(len(pts)), 3),
                ]
        return payload

    def save_to_path(self, output_path: Path | str) -> Path:
        dst = Path(output_path).expanduser().resolve()
        atomic_write_json(dst, self.build_payload())
        self._saved_path = dst
        return dst

    def _default_save_path(self) -> Path:
        if self._source_path is not None:
            stem = self._source_path.stem
            return self._source_path.parent / f"{stem}_calibration.json"
        return Path.cwd() / "arena_calibration.json"

    def _save_calibration_json(self) -> Optional[Path]:
        if self._calibration is None:
            return None
        path_str, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Spatial Calibration JSON",
            str(self._default_save_path()),
            "JSON Files (*.json)",
        )
        if not path_str:
            return None
        saved = self.save_to_path(path_str)
        self.result_label.setText(f"Saved calibration JSON to {saved}")
        return saved

    def _apply_and_accept(self) -> None:
        if self._calibration is None:
            return
        # Auto-save a sibling calibration JSON when homography or circle mode was not explicitly saved yet
        if (
            self._current_mode() in {"homography", "circle"}
            and self._saved_path is None
            and self._source_path is not None
            and self._source_path.parent.is_dir()
        ):
            try:
                self.save_to_path(self._default_save_path())
            except Exception as exc:
                logger.debug("Auto-saving calibration JSON failed: %s", exc)
        self.calibrationApplied.emit(self._calibration)
        self.accept()
