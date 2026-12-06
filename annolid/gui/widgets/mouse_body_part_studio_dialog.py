"""Interactive 3D Mouse Body-Part Registration & Small Network Studio Dialog.

Allows researchers with Cutie (or SAM/YOLO/manual) instance masks to:
1. Interactively estimate mouse body parts on the current frame via:
   - Zero-shot **ANTs-inspired 3D Mouse Atlas SyN** registration
   - Trained lightweight **MousePartMorphNet** (~87K–334K params, VoxelMorph SVF + Seg)
   - **Hybrid** (MorphNet + SyN diffeomorphic refinement)
   with a 4-panel diagnostic preview (part overlay, 3D rigid→warped atlas,
   diffeomorphic warp grid + Jacobian determinant heatmap, quantitative QC metrics),
   1-click 180° polarity flip, and direct Undo-safe Canvas Apply.
2. Run batch propagation across all tracked frames in a video (supporting both
   LabelMe JSONs and AnnotationStore NDJSON, optional keypoint/CSV/ethogram exports).
3. Design, train, and optimize a compact ``MousePartMorphNet`` directly on synthetic
   3D Mouse Atlas projections + optional ANTs SyN distillation on the user's real
   Cutie instance masks, with live pure-Qt loss/Dice curves and optional ONNX export.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.segmentation.mouse_3d_atlas import MOUSE_PART_COLORS_RGB
from annolid.services.mouse_body_part_registration import (
    FramePartEstimationResult,
    InstancePartEstimate,
    MouseBodyPartEstimationRequest,
    estimate_mouse_body_parts_on_frame,
    run_mouse_body_part_video_registration,
    train_mouse_part_morph_net_service,
)
from annolid.utils.body_part_shapes import is_body_part_shape_payload
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image, numpy_to_qimage
from annolid.utils.zone_shapes import is_zone_shape_payload

_PRESET_DESCRIPTIONS: Dict[str, str] = {
    "micro": "Micro (~87K params, 64×64, ~280 KB FP16) — fastest real-time CPU inference",
    "balanced": "Balanced (~190K params, 64×64, ~420 KB FP16) — VoxelMorph SVF + dense segmentation",
    "high_detail": "High Detail (~334K params, 96×96, ~720 KB FP16) — sharpest ears, snout, and limbs",
}


class _MousePartTaskWorker(QtCore.QThread):
    """Background worker ensuring UI responsiveness and guaranteed cleanup."""

    logLine = QtCore.Signal(str)
    progressChanged = QtCore.Signal(int, str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(object)

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        cancel_event: Optional[threading.Event] = None,
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._cancel_event = cancel_event or threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = self._fn(
                log_callback=self.logLine.emit,
                progress_callback=self.progressChanged.emit,
                cancel_event=self._cancel_event,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(exc)


class _MorphNetCurveWidget(QtWidgets.QWidget):
    """Pure-Qt QPainter chart for live MousePartMorphNet training loss & Val Dice."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(175)
        self._history: List[Dict[str, float]] = []

    def set_history(self, history: Sequence[Mapping[str, float]]) -> None:
        self._history = [dict(row) for row in history]
        self.update()

    def clear_history(self) -> None:
        self._history.clear()
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        _ = event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor(22, 26, 34))

        border_pen = QtGui.QPen(QtGui.QColor(60, 70, 88), 1)
        painter.setPen(border_pen)
        painter.drawRoundedRect(rect.adjusted(1, 1, -2, -2), 6, 6)

        if not self._history:
            painter.setPen(QtGui.QColor(148, 163, 184))
            painter.drawText(
                rect,
                QtCore.Qt.AlignCenter,
                "Training curves (Train/Val Loss & Val Dice) will appear here.",
            )
            return

        pad_l, pad_r, pad_t, pad_b = 44, 44, 24, 26
        plot_w = max(20, rect.width() - pad_l - pad_r)
        plot_h = max(20, rect.height() - pad_t - pad_b)

        # Horizontal gridlines
        grid_pen = QtGui.QPen(QtGui.QColor(46, 54, 70), 1, QtCore.Qt.DotLine)
        painter.setPen(grid_pen)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = int(round(pad_t + plot_h * (1.0 - frac)))
            painter.drawLine(pad_l, y, pad_l + plot_w, y)

        n = len(self._history)
        xs = [
            pad_l + (plot_w * float(i) / float(max(1, n - 1)))
            if n > 1
            else pad_l + 0.5 * plot_w
            for i in range(n)
        ]

        losses = [max(0.0, float(r.get("train_loss", 0.0))) for r in self._history] + [
            max(0.0, float(r.get("val_loss", 0.0))) for r in self._history
        ]
        max_loss = max(0.5, max(losses) * 1.1)

        def _draw_series(
            values: Sequence[float], ymax: float, color: QtGui.QColor
        ) -> None:
            if not values:
                return
            pen = QtGui.QPen(color, 2.0)
            painter.setPen(pen)
            pts = [
                QtCore.QPointF(
                    xs[i],
                    pad_t
                    + plot_h * (1.0 - max(0.0, min(1.0, float(v) / max(1e-6, ymax)))),
                )
                for i, v in enumerate(values)
            ]
            if len(pts) == 1:
                painter.drawEllipse(pts[0], 3.0, 3.0)
            else:
                painter.drawPolyline(QtGui.QPolygonF(pts))

        _draw_series(
            [float(r.get("train_loss", 0.0)) for r in self._history],
            max_loss,
            QtGui.QColor(96, 165, 250),
        )
        _draw_series(
            [float(r.get("val_loss", 0.0)) for r in self._history],
            max_loss,
            QtGui.QColor(251, 146, 60),
        )
        _draw_series(
            [float(r.get("val_dice", 0.0)) for r in self._history],
            1.0,
            QtGui.QColor(52, 211, 153),
        )
        _draw_series(
            [float(r.get("val_sil_dice", 0.0)) for r in self._history],
            1.0,
            QtGui.QColor(192, 132, 252),
        )

        # Axis ticks & compact legend
        painter.setPen(QtGui.QColor(180, 192, 210))
        font = painter.font()
        font.setPointSize(max(8, font.pointSize() - 1))
        painter.setFont(font)
        painter.drawText(4, pad_t + 8, f"{max_loss:.1f}")
        painter.drawText(4, pad_t + plot_h, "0.0")
        painter.drawText(pad_l + plot_w + 4, pad_t + 8, "1.0")
        painter.drawText(pad_l + plot_w + 4, pad_t + plot_h, "0.0")
        painter.drawText(
            pad_l,
            rect.height() - 6,
            f"Epochs: 1 → {n}   (Left: Loss | Right: Dice)",
        )

        legend_items = (
            ("Train Loss", QtGui.QColor(96, 165, 250)),
            ("Val Loss", QtGui.QColor(251, 146, 60)),
            ("Val Part Dice", QtGui.QColor(52, 211, 153)),
            ("Warp Sil Dice", QtGui.QColor(192, 132, 252)),
        )
        lx = pad_l
        for label_txt, col in legend_items:
            painter.setPen(col)
            painter.drawText(lx, 15, f"■ {label_txt}")
            lx += 108


class _PreviewImageBox(QtWidgets.QGroupBox):
    """Framed dark diagnostic preview tile scaling RGB numpy arrays cleanly."""

    def __init__(self, title: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(title, parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 8, 6, 6)
        self._label = QtWidgets.QLabel(self.tr("No preview yet"))
        self._label.setAlignment(QtCore.Qt.AlignCenter)
        self._label.setMinimumSize(180, 150)
        self._label.setStyleSheet(
            "background-color: #161a22; color: #94a3b8; border-radius: 4px;"
        )
        layout.addWidget(self._label, 1)
        self._pixmap: Optional[QtGui.QPixmap] = None

    def set_rgb_image(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is None or rgb.size == 0:
            self._pixmap = None
            self._label.setPixmap(QtGui.QPixmap())
            self._label.setText(self.tr("No preview"))
            return
        qimg = numpy_to_qimage(np.ascontiguousarray(rgb))
        self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self._refresh_scaled()

    def _refresh_scaled(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        target_sz = self._label.size()
        if target_sz.width() < 20 or target_sz.height() < 20:
            return
        scaled = self._pixmap.scaled(
            target_sz,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self._label.setPixmap(scaled)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh_scaled()


def _extract_canvas_frame_and_instances(
    window: Any,
    *,
    selected_instance: Optional[str] = None,
) -> Tuple[
    Optional[np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, List[Tuple[float, float]]],
    Dict[str, Optional[int | str]],
    Dict[str, Dict[str, Tuple[float, float]]],
]:
    """Read current frame RGB and Cutie/polygon instance masks from ``AnnolidWindow``."""
    if window is None:
        return None, {}, {}, {}, {}

    frame_rgb: Optional[np.ndarray] = None
    qt_img = getattr(window, "image", None)
    if qt_img is not None and hasattr(qt_img, "isNull") and not qt_img.isNull():
        arr = convert_qt_image_to_rgb_cv_image(qt_img)
        if arr.size > 0:
            frame_rgb = arr
    if frame_rgb is None:
        vloader = getattr(window, "video_loader", None)
        fnum = getattr(window, "frame_number", None)
        if vloader is not None and fnum is not None:
            try:
                frame_rgb = vloader.load_frame(int(fnum))
            except Exception:
                frame_rgb = None
    if frame_rgb is None:
        return None, {}, {}, {}, {}

    H, W = frame_rgb.shape[:2]
    canvas = getattr(window, "canvas", None)
    shapes = list(getattr(canvas, "shapes", ()) or ())
    if not shapes:
        return frame_rgb, {}, {}, {}, {}

    instance_masks: Dict[str, np.ndarray] = {}
    parent_polys: Dict[str, List[Tuple[float, float]]] = {}
    group_ids: Dict[str, Optional[int | str]] = {}
    keypoints_by_inst: Dict[str, Dict[str, Tuple[float, float]]] = {}

    used_names: Dict[str, int] = {}
    for sh in shapes:
        if is_zone_shape_payload(sh) or is_body_part_shape_payload(sh):
            continue
        stype = str(getattr(sh, "shape_type", "polygon") or "polygon").strip().lower()
        if stype not in {"polygon", "mask", "rectangle"}:
            continue
        raw_lbl = str(getattr(sh, "label", "") or "mouse").strip() or "mouse"
        gid = getattr(sh, "group_id", None)
        other = getattr(sh, "other_data", None) or {}
        inst_lbl = (
            str(
                other.get("instance_label") or other.get("instance_name") or raw_lbl
            ).strip()
            or raw_lbl
        )
        if inst_lbl in instance_masks:
            if gid is not None and group_ids.get(inst_lbl) != gid:
                inst_lbl = f"{inst_lbl}_{gid}"
            if inst_lbl in instance_masks:
                used_names[inst_lbl] = used_names.get(inst_lbl, 1) + 1
                inst_lbl = f"{inst_lbl}_{used_names[inst_lbl]}"

        pts_raw = getattr(sh, "points", None) or []
        mask = np.zeros((H, W), dtype=np.uint8)
        poly_pts: List[Tuple[float, float]] = []
        if (
            stype == "mask"
            and getattr(sh, "mask", None) is not None
            and len(pts_raw) >= 2
        ):
            sh_m = np.asarray(sh.mask, dtype=bool)
            x0 = max(0, int(round(min(pts_raw[0].x(), pts_raw[1].x()))))
            y0 = max(0, int(round(min(pts_raw[0].y(), pts_raw[1].y()))))
            mh, mw = sh_m.shape[:2]
            y1 = min(H, y0 + mh)
            x1 = min(W, x0 + mw)
            if y1 > y0 and x1 > x0:
                mask[y0:y1, x0:x1] = sh_m[: y1 - y0, : x1 - x0].astype(np.uint8)
        elif stype == "rectangle" and len(pts_raw) >= 2:
            x0, y0 = float(pts_raw[0].x()), float(pts_raw[0].y())
            x1, y1 = float(pts_raw[1].x()), float(pts_raw[1].y())
            poly_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            arr = np.rint(np.asarray(poly_pts, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(mask, [arr], 1)
        elif len(pts_raw) >= 3:
            poly_pts = [(float(pt.x()), float(pt.y())) for pt in pts_raw]
            arr = np.rint(np.asarray(poly_pts, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(mask, [arr], 1)

        if int(np.count_nonzero(mask)) < 12:
            continue
        instance_masks[inst_lbl] = mask.astype(bool)
        if poly_pts:
            parent_polys[inst_lbl] = poly_pts
        group_ids[inst_lbl] = gid

    # Collect existing manual/external point keypoints inside each instance mask
    for sh in shapes:
        stype = str(getattr(sh, "shape_type", "") or "").strip().lower()
        if stype != "point":
            continue
        if str(getattr(sh, "description", "") or "") == "Mouse3DAtlasKeypoint":
            continue
        pts_raw = getattr(sh, "points", None) or []
        if not pts_raw:
            continue
        px, py = float(pts_raw[0].x()), float(pts_raw[0].y())
        kp_lbl = str(getattr(sh, "label", "") or "").strip()
        if not kp_lbl:
            continue
        ix = int(np.clip(round(px), 0, W - 1))
        iy = int(np.clip(round(py), 0, H - 1))
        for inst_lbl, msk in instance_masks.items():
            if msk[iy, ix]:
                keypoints_by_inst.setdefault(inst_lbl, {})[kp_lbl] = (px, py)
                break

    if selected_instance and selected_instance in instance_masks:
        instance_masks = {selected_instance: instance_masks[selected_instance]}
        parent_polys = (
            {selected_instance: parent_polys[selected_instance]}
            if selected_instance in parent_polys
            else {}
        )
        group_ids = {selected_instance: group_ids.get(selected_instance)}
        keypoints_by_inst = (
            {selected_instance: keypoints_by_inst[selected_instance]}
            if selected_instance in keypoints_by_inst
            else {}
        )

    return frame_rgb, instance_masks, parent_polys, group_ids, keypoints_by_inst


class MouseBodyPartStudioDialog(QtWidgets.QDialog):
    """Guided 3-tab studio for 3D Mouse Atlas ANTs SyN & MousePartMorphNet."""

    applyToCanvasRequested = QtCore.Signal(object, object)
    jumpToFrameRequested = QtCore.Signal(int)

    def __init__(
        self,
        *,
        main_window: Optional[Any] = None,
        initial_video_path: Optional[str | Path] = None,
        initial_annotation_dir: Optional[str | Path] = None,
        initial_instance_label: Optional[str] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._main_window = main_window
        self._worker: Optional[_MousePartTaskWorker] = None
        self._last_frame_result: Optional[FramePartEstimationResult] = None
        self._last_batch_uncertain_frames: List[int] = []
        self._last_trained_checkpoint: Optional[str] = None

        self.setWindowTitle(
            self.tr("3D Mouse Body-Part Registration & MorphNet Studio")
        )
        self.resize(1140, 790)

        self._build_ui()
        self._populate_checkpoints()
        self._prefill_paths(initial_video_path, initial_annotation_dir)
        self.refresh_instances_from_canvas(preferred_label=initial_instance_label)
        self._sync_method_controls()
        self._update_preset_hint()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(8)
        root.setContentsMargins(12, 12, 12, 12)

        # Header banner
        header = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_lbl = QtWidgets.QLabel(
            self.tr(
                "3D Mouse Body-Part Estimation (ANTs 3D Atlas SyN + Small MorphNet)"
            )
        )
        tf = title_lbl.font()
        tf.setPointSize(max(12, tf.pointSize() + 3))
        tf.setBold(True)
        title_lbl.setFont(tf)
        subtitle = QtWidgets.QLabel(
            self.tr(
                "Decompose Cutie / SAM / YOLO mouse instance masks into anatomical body parts "
                "via zero-shot ANTs-inspired 3D Mouse Atlas diffeomorphic registration or a "
                "compact, locally trainable VoxelMorph+Segmentation network."
            )
        )
        subtitle.setWordWrap(True)
        title_box.addWidget(title_lbl)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        root.addLayout(header)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(
            self._build_preview_tab(), self.tr("1. Register && Preview (Current Frame)")
        )
        self.tabs.addTab(
            self._build_batch_tab(), self.tr("2. Batch Video (Cutie Masks)")
        )
        self.tabs.addTab(
            self._build_train_tab(), self.tr("3. Design && Train Small Network")
        )
        root.addWidget(self.tabs, 1)

        # Bottom status bar + close button
        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel(self.tr("Ready."))
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        self.cancel_btn = QtWidgets.QPushButton(self.tr("Cancel"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active_worker)
        close_btn = QtWidgets.QPushButton(self.tr("Close"))
        close_btn.clicked.connect(self.close)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.progress_bar)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_preview_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        outer = QtWidgets.QHBoxLayout(page)
        outer.setSpacing(10)

        # Left control column inside scroll area
        ctrl_container = QtWidgets.QWidget(page)
        ctrl = QtWidgets.QVBoxLayout(ctrl_container)
        ctrl.setSpacing(8)

        # Target instance selection
        inst_grp = QtWidgets.QGroupBox(self.tr("Canvas Cutie / Polygon Instance(s)"))
        inst_lay = QtWidgets.QHBoxLayout(inst_grp)
        self.instance_combo = QtWidgets.QComboBox()
        self.refresh_canvas_btn = QtWidgets.QPushButton(self.tr("Refresh"))
        self.refresh_canvas_btn.clicked.connect(
            lambda: self.refresh_instances_from_canvas()
        )
        inst_lay.addWidget(self.instance_combo, 1)
        inst_lay.addWidget(self.refresh_canvas_btn)
        ctrl.addWidget(inst_grp)

        # Method & Anatomy config
        cfg_grp = QtWidgets.QGroupBox(self.tr("Registration / Model Configuration"))
        form = QtWidgets.QFormLayout(cfg_grp)

        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItem(
            self.tr("3D Mouse Atlas (ANTs SyN — zero-shot)"), "atlas_3d_syn"
        )
        self.method_combo.addItem(
            self.tr("Small Network (MousePartMorphNet — fast)"), "morph_net"
        )
        self.method_combo.addItem(
            self.tr("Hybrid (MorphNet + SyN Refinement)"), "atlas_hybrid"
        )
        self.method_combo.currentIndexChanged.connect(self._sync_method_controls)
        form.addRow(self.tr("Method:"), self.method_combo)

        ckpt_row = QtWidgets.QHBoxLayout()
        self.ckpt_combo = QtWidgets.QComboBox()
        self.ckpt_combo.setEditable(True)
        self.ckpt_browse_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        self.ckpt_browse_btn.clicked.connect(self._browse_checkpoint)
        ckpt_row.addWidget(self.ckpt_combo, 1)
        ckpt_row.addWidget(self.ckpt_browse_btn)
        form.addRow(self.tr("MorphNet Checkpoint:"), ckpt_row)

        self.auto_bootstrap_cb = QtWidgets.QCheckBox(
            self.tr("Auto-bootstrap default MorphNet if no checkpoint selected")
        )
        self.auto_bootstrap_cb.setChecked(True)
        form.addRow(self.auto_bootstrap_cb)

        self.view_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Auto (Top / Oblique / Side)", "auto"),
            ("Top-Down (Dorsal)", "top"),
            ("Oblique (45°)", "oblique"),
            ("Side (Lateral)", "side"),
            ("Bottom (Ventral)", "bottom"),
        ):
            self.view_combo.addItem(self.tr(label_txt), val)
        form.addRow(self.tr("Camera View:"), self.view_combo)

        self.granularity_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Semantic 5-part (head, snout, ear, torso, tail)", "semantic"),
            ("Coarse 3-part (head, torso, tail)", "coarse"),
            ("Coarse + Limbs (head, torso, limbs, tail)", "coarse_limbs"),
            ("Fine 11-part 3D Mouse (L/R ears, neck, limbs)", "fine"),
        ):
            self.granularity_combo.addItem(self.tr(label_txt), val)
        form.addRow(self.tr("Body-Part Schema:"), self.granularity_combo)

        self.tail_mode_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Auto-detect tail in mask", "auto"),
            ("Include tail", "include"),
            ("Body only (exclude tail)", "exclude"),
        ):
            self.tail_mode_combo.addItem(self.tr(label_txt), val)
        form.addRow(self.tr("Tail Handling:"), self.tail_mode_combo)

        self.polarity_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Auto", "auto"),
            ("Keep PCA Polarity", "keep"),
            ("Flip 180° (Swap Head/Tail)", "flip"),
        ):
            self.polarity_combo.addItem(self.tr(label_txt), val)
        form.addRow(self.tr("Head/Tail Polarity:"), self.polarity_combo)

        ctrl.addWidget(cfg_grp)

        # ANTs SyN advanced params
        syn_grp = QtWidgets.QGroupBox(self.tr("ANTs SyN & Output Options"))
        syn_form = QtWidgets.QFormLayout(syn_grp)

        self.work_size_combo = QtWidgets.QComboBox()
        for lbl_txt, sz in (
            ("64 px (Fast)", 64),
            ("96 px (Balanced)", 96),
            ("128 px (Detailed)", 128),
        ):
            self.work_size_combo.addItem(self.tr(lbl_txt), sz)
        self.work_size_combo.setCurrentIndex(1)
        syn_form.addRow(self.tr("Registration Grid:"), self.work_size_combo)

        iter_row = QtWidgets.QHBoxLayout()
        self.syn_coarse_spin = QtWidgets.QSpinBox()
        self.syn_coarse_spin.setRange(0, 40)
        self.syn_coarse_spin.setValue(18)
        self.syn_fine_spin = QtWidgets.QSpinBox()
        self.syn_fine_spin.setRange(0, 40)
        self.syn_fine_spin.setValue(12)
        iter_row.addWidget(QtWidgets.QLabel(self.tr("Coarse:")))
        iter_row.addWidget(self.syn_coarse_spin)
        iter_row.addWidget(QtWidgets.QLabel(self.tr("Fine:")))
        iter_row.addWidget(self.syn_fine_spin)
        syn_form.addRow(self.tr("SyN Iterations:"), iter_row)

        self.syn_sigma_spin = QtWidgets.QDoubleSpinBox()
        self.syn_sigma_spin.setRange(0.8, 6.0)
        self.syn_sigma_spin.setSingleStep(0.2)
        self.syn_sigma_spin.setValue(2.6)
        syn_form.addRow(self.tr("Fluid Smoothness σ:"), self.syn_sigma_spin)

        self.boundary_refine_cb = QtWidgets.QCheckBox(
            self.tr("Edge-preserving Guided Filter + Potts refinement")
        )
        self.boundary_refine_cb.setChecked(True)
        syn_form.addRow(self.boundary_refine_cb)

        self.emit_keypoints_cb = QtWidgets.QCheckBox(
            self.tr("Also emit estimated 2D anatomical mouse keypoints")
        )
        self.emit_keypoints_cb.setChecked(False)
        syn_form.addRow(self.emit_keypoints_cb)

        self.qualify_labels_cb = QtWidgets.QCheckBox(
            self.tr("Qualify labels as <instance>:<part>")
        )
        self.qualify_labels_cb.setChecked(False)
        syn_form.addRow(self.qualify_labels_cb)

        ctrl.addWidget(syn_grp)

        # Action buttons
        self.run_preview_btn = QtWidgets.QPushButton(
            self.tr("Run Registration Preview on Frame")
        )
        self.run_preview_btn.setMinimumHeight(34)
        self.run_preview_btn.clicked.connect(self._on_run_preview_clicked)
        ctrl.addWidget(self.run_preview_btn)

        btn_row = QtWidgets.QHBoxLayout()
        self.flip_polarity_btn = QtWidgets.QPushButton(self.tr("Flip 180° && Re-run"))
        self.flip_polarity_btn.clicked.connect(self._on_flip_polarity_clicked)
        self.apply_canvas_btn = QtWidgets.QPushButton(
            self.tr("Apply Body Parts to Canvas")
        )
        self.apply_canvas_btn.setEnabled(False)
        self.apply_canvas_btn.clicked.connect(self._on_apply_to_canvas_clicked)
        btn_row.addWidget(self.flip_polarity_btn)
        btn_row.addWidget(self.apply_canvas_btn)
        ctrl.addLayout(btn_row)
        ctrl.addStretch(1)

        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(ctrl_container)
        scroll.setMinimumWidth(365)
        scroll.setMaximumWidth(425)
        outer.addWidget(scroll)

        # Right 4-panel diagnostics grid
        diag_col = QtWidgets.QVBoxLayout()
        diag_top = QtWidgets.QHBoxLayout()
        diag_top.addWidget(QtWidgets.QLabel(self.tr("Inspect Instance:")))
        self.diag_instance_combo = QtWidgets.QComboBox()
        self.diag_instance_combo.currentIndexChanged.connect(
            self._display_selected_instance_diagnostics
        )
        diag_top.addWidget(self.diag_instance_combo, 1)
        self.legend_label = QtWidgets.QLabel("")
        self.legend_label.setTextFormat(QtCore.Qt.RichText)
        diag_top.addWidget(self.legend_label)
        diag_col.addLayout(diag_top)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)
        self.preview_parts_box = _PreviewImageBox(
            self.tr("1. Cutie Mask → Estimated Body Parts")
        )
        self.preview_atlas_box = _PreviewImageBox(
            self.tr("2. 3D Mouse Atlas (Rigid Fit | SyN Warped)")
        )
        self.preview_grid_box = _PreviewImageBox(
            self.tr("3. ANTs SyN Warp Grid & Jacobian det(J)")
        )
        metrics_grp = QtWidgets.QGroupBox(
            self.tr("4. Registration QC Metrics & Fitted 3D Pose")
        )
        m_lay = QtWidgets.QVBoxLayout(metrics_grp)
        self.metrics_text = QtWidgets.QPlainTextEdit()
        self.metrics_text.setReadOnly(True)
        self.metrics_text.setPlaceholderText(
            self.tr(
                "Click 'Run Registration Preview on Frame' to inspect Dice, SDF NCC, "
                "Jacobian folding checks, fitted 3D pose, and per-part coverage."
            )
        )
        m_lay.addWidget(self.metrics_text)

        grid.addWidget(self.preview_parts_box, 0, 0)
        grid.addWidget(self.preview_atlas_box, 0, 1)
        grid.addWidget(self.preview_grid_box, 1, 0)
        grid.addWidget(metrics_grp, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        diag_col.addLayout(grid, 1)

        outer.addLayout(diag_col, 1)
        return page

    def _build_batch_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(8)

        src_grp = QtWidgets.QGroupBox(self.tr("Tracked Video & Cutie Annotations"))
        src_form = QtWidgets.QFormLayout(src_grp)

        vid_row = QtWidgets.QHBoxLayout()
        self.batch_video_edit = QtWidgets.QLineEdit()
        vid_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        vid_btn.clicked.connect(self._browse_batch_video)
        vid_row.addWidget(self.batch_video_edit, 1)
        vid_row.addWidget(vid_btn)
        src_form.addRow(self.tr("Source Video:"), vid_row)

        dir_row = QtWidgets.QHBoxLayout()
        self.batch_ann_dir_edit = QtWidgets.QLineEdit()
        dir_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        dir_btn.clicked.connect(self._browse_batch_ann_dir)
        dir_row.addWidget(self.batch_ann_dir_edit, 1)
        dir_row.addWidget(dir_btn)
        src_form.addRow(self.tr("Tracked Results Folder:"), dir_row)

        range_row = QtWidgets.QHBoxLayout()
        self.batch_start_spin = QtWidgets.QSpinBox()
        self.batch_start_spin.setRange(0, 10_000_000)
        self.batch_end_spin = QtWidgets.QSpinBox()
        self.batch_end_spin.setRange(-1, 10_000_000)
        self.batch_end_spin.setValue(-1)
        self.batch_end_spin.setSpecialValueText(self.tr("End of video"))
        self.batch_step_spin = QtWidgets.QSpinBox()
        self.batch_step_spin.setRange(1, 1000)
        self.batch_step_spin.setValue(1)
        range_row.addWidget(QtWidgets.QLabel(self.tr("Start:")))
        range_row.addWidget(self.batch_start_spin)
        range_row.addWidget(QtWidgets.QLabel(self.tr("End:")))
        range_row.addWidget(self.batch_end_spin)
        range_row.addWidget(QtWidgets.QLabel(self.tr("Step:")))
        range_row.addWidget(self.batch_step_spin)
        range_row.addStretch(1)
        src_form.addRow(self.tr("Frame Range:"), range_row)
        lay.addWidget(src_grp)

        opt_grp = QtWidgets.QGroupBox(
            self.tr(
                "Batch Export & Storage Options (uses Tab 1 method/anatomy settings)"
            )
        )
        opt_lay = QtWidgets.QGridLayout(opt_grp)
        self.batch_persist_json_cb = QtWidgets.QCheckBox(
            self.tr("Write per-frame LabelMe .json files alongside AnnotationStore")
        )
        self.batch_export_csv_cb = QtWidgets.QCheckBox(
            self.tr("Export hierarchical *_tracking.csv (<instance>:<part>)")
        )
        self.batch_export_csv_cb.setChecked(True)
        self.batch_export_ethogram_cb = QtWidgets.QCheckBox(
            self.tr("Export body-part posture & social-contact ethogram CSV/JSON")
        )
        opt_lay.addWidget(self.batch_persist_json_cb, 0, 0)
        opt_lay.addWidget(self.batch_export_csv_cb, 0, 1)
        opt_lay.addWidget(self.batch_export_ethogram_cb, 1, 0, 1, 2)
        lay.addWidget(opt_grp)

        act_row = QtWidgets.QHBoxLayout()
        self.run_batch_btn = QtWidgets.QPushButton(
            self.tr("Run Batch Registration Across Video")
        )
        self.run_batch_btn.setMinimumHeight(34)
        self.run_batch_btn.clicked.connect(self._on_run_batch_clicked)
        self.jump_uncertain_btn = QtWidgets.QPushButton(
            self.tr("Jump to Most Uncertain Frame")
        )
        self.jump_uncertain_btn.setEnabled(False)
        self.jump_uncertain_btn.clicked.connect(self._on_jump_uncertain_clicked)
        act_row.addWidget(self.run_batch_btn, 1)
        act_row.addWidget(self.jump_uncertain_btn)
        lay.addLayout(act_row)

        self.batch_log = QtWidgets.QPlainTextEdit()
        self.batch_log.setReadOnly(True)
        lay.addWidget(self.batch_log, 1)
        return page

    def _build_train_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        outer = QtWidgets.QHBoxLayout(page)
        outer.setSpacing(10)

        left_w = QtWidgets.QWidget(page)
        left = QtWidgets.QVBoxLayout(left_w)
        left.setSpacing(8)

        arch_grp = QtWidgets.QGroupBox(
            self.tr("Compact Network Architecture (MousePartMorphNet)")
        )
        arch_form = QtWidgets.QFormLayout(arch_grp)

        self.train_preset_combo = QtWidgets.QComboBox()
        self.train_preset_combo.addItem(self.tr("Micro (~87K params, 64px)"), "micro")
        self.train_preset_combo.addItem(
            self.tr("Balanced (~190K params, 64px)"), "balanced"
        )
        self.train_preset_combo.addItem(
            self.tr("High Detail (~334K params, 96px)"), "high_detail"
        )
        self.train_preset_combo.setCurrentIndex(1)
        self.train_preset_combo.currentIndexChanged.connect(self._update_preset_hint)
        arch_form.addRow(self.tr("Architecture Preset:"), self.train_preset_combo)

        self.preset_hint_label = QtWidgets.QLabel("")
        self.preset_hint_label.setWordWrap(True)
        arch_form.addRow(self.preset_hint_label)

        self.train_granularity_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Semantic 5-part (head, snout, ear, torso, tail)", "semantic"),
            ("Coarse 3-part (head, torso, tail)", "coarse"),
            ("Coarse + Limbs", "coarse_limbs"),
            ("Fine 11-part 3D Mouse", "fine"),
        ):
            self.train_granularity_combo.addItem(self.tr(label_txt), val)
        arch_form.addRow(self.tr("Target Part Schema:"), self.train_granularity_combo)

        self.train_view_combo = QtWidgets.QComboBox()
        for label_txt, val in (
            ("Top-Down (Dorsal)", "top"),
            ("Auto (Multi-View)", "auto"),
            ("Oblique (45°)", "oblique"),
            ("Side (Lateral)", "side"),
            ("Bottom (Ventral)", "bottom"),
        ):
            self.train_view_combo.addItem(self.tr(label_txt), val)
        arch_form.addRow(self.tr("Camera Distribution:"), self.train_view_combo)

        self.train_use_rgb_cb = QtWidgets.QCheckBox(
            self.tr("Use Mask + SDF + Appearance RGB (8ch; untick for 5ch Mask-Only)")
        )
        self.train_use_rgb_cb.setChecked(True)
        arch_form.addRow(self.train_use_rgb_cb)
        left.addWidget(arch_grp)

        hp_grp = QtWidgets.QGroupBox(
            self.tr("3D Atlas Synthetic Data & Cutie-Mask Adaptation")
        )
        hp_form = QtWidgets.QFormLayout(hp_grp)

        samp_row = QtWidgets.QHBoxLayout()
        self.train_samples_spin = QtWidgets.QSpinBox()
        self.train_samples_spin.setRange(32, 3000)
        self.train_samples_spin.setValue(320)
        self.val_samples_spin = QtWidgets.QSpinBox()
        self.val_samples_spin.setRange(16, 600)
        self.val_samples_spin.setValue(64)
        samp_row.addWidget(QtWidgets.QLabel(self.tr("Train:")))
        samp_row.addWidget(self.train_samples_spin)
        samp_row.addWidget(QtWidgets.QLabel(self.tr("Val:")))
        samp_row.addWidget(self.val_samples_spin)
        hp_form.addRow(self.tr("3D Atlas Samples:"), samp_row)

        ep_row = QtWidgets.QHBoxLayout()
        self.train_epochs_spin = QtWidgets.QSpinBox()
        self.train_epochs_spin.setRange(1, 200)
        self.train_epochs_spin.setValue(18)
        self.train_batch_spin = QtWidgets.QSpinBox()
        self.train_batch_spin.setRange(4, 128)
        self.train_batch_spin.setValue(16)
        ep_row.addWidget(QtWidgets.QLabel(self.tr("Epochs:")))
        ep_row.addWidget(self.train_epochs_spin)
        ep_row.addWidget(QtWidgets.QLabel(self.tr("Batch:")))
        ep_row.addWidget(self.train_batch_spin)
        hp_form.addRow(self.tr("Schedule:"), ep_row)

        opt_row = QtWidgets.QHBoxLayout()
        self.train_lr_spin = QtWidgets.QDoubleSpinBox()
        self.train_lr_spin.setDecimals(5)
        self.train_lr_spin.setRange(0.00005, 0.05)
        self.train_lr_spin.setSingleStep(0.0005)
        self.train_lr_spin.setValue(0.0025)
        self.train_device_combo = QtWidgets.QComboBox()
        for lbl_txt, val in (
            ("Auto", ""),
            ("CPU", "cpu"),
            ("Apple MPS", "mps"),
            ("CUDA GPU", "cuda"),
        ):
            self.train_device_combo.addItem(self.tr(lbl_txt), val)
        opt_row.addWidget(self.train_lr_spin)
        opt_row.addWidget(QtWidgets.QLabel(self.tr("Device:")))
        opt_row.addWidget(self.train_device_combo)
        hp_form.addRow(self.tr("Learning Rate:"), opt_row)

        adapt_row = QtWidgets.QHBoxLayout()
        self.train_adapt_cutie_cb = QtWidgets.QCheckBox(
            self.tr("Distill ANTs SyN on current video's Cutie masks")
        )
        self.train_adapt_crops_spin = QtWidgets.QSpinBox()
        self.train_adapt_crops_spin.setRange(8, 200)
        self.train_adapt_crops_spin.setValue(40)
        adapt_row.addWidget(self.train_adapt_cutie_cb, 1)
        adapt_row.addWidget(self.train_adapt_crops_spin)
        hp_form.addRow(adapt_row)

        save_row = QtWidgets.QHBoxLayout()
        self.train_save_edit = QtWidgets.QLineEdit()
        self.train_save_edit.setPlaceholderText(
            self.tr("Default: ~/.annolid/models/mouse_part_morph/...")
        )
        save_browse = QtWidgets.QPushButton(self.tr("Save As…"))
        save_browse.clicked.connect(self._browse_train_save_path)
        save_row.addWidget(self.train_save_edit, 1)
        save_row.addWidget(save_browse)
        hp_form.addRow(self.tr("Checkpoint Path:"), save_row)

        self.train_export_onnx_cb = QtWidgets.QCheckBox(
            self.tr("Also export companion .onnx model for lightweight deployment")
        )
        hp_form.addRow(self.train_export_onnx_cb)
        left.addWidget(hp_grp)

        tbtn_row = QtWidgets.QHBoxLayout()
        self.start_train_btn = QtWidgets.QPushButton(
            self.tr("Train / Optimize Small Network")
        )
        self.start_train_btn.setMinimumHeight(34)
        self.start_train_btn.clicked.connect(self._on_start_training_clicked)
        self.use_trained_btn = QtWidgets.QPushButton(self.tr("Use Trained Model"))
        self.use_trained_btn.setEnabled(False)
        self.use_trained_btn.clicked.connect(self._on_use_trained_model_clicked)
        tbtn_row.addWidget(self.start_train_btn, 1)
        tbtn_row.addWidget(self.use_trained_btn)
        left.addLayout(tbtn_row)
        left.addStretch(1)

        left_scroll = QtWidgets.QScrollArea(page)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        left_scroll.setWidget(left_w)
        left_scroll.setMinimumWidth(400)
        left_scroll.setMaximumWidth(465)
        outer.addWidget(left_scroll)

        right_col = QtWidgets.QVBoxLayout()
        right_col.addWidget(
            QtWidgets.QLabel(self.tr("Live Training & Validation Curves"))
        )
        self.curve_widget = _MorphNetCurveWidget(page)
        right_col.addWidget(self.curve_widget)
        right_col.addWidget(QtWidgets.QLabel(self.tr("Training Log")))
        self.train_log = QtWidgets.QPlainTextEdit()
        self.train_log.setReadOnly(True)
        right_col.addWidget(self.train_log, 1)
        outer.addLayout(right_col, 1)
        return page

    # ------------------------------------------------------------------ #
    # State Helpers & Controls Sync
    # ------------------------------------------------------------------ #

    def _prefill_paths(
        self,
        video_path: Optional[str | Path],
        ann_dir: Optional[str | Path],
    ) -> None:
        v_str = str(
            video_path or getattr(self._main_window, "video_file", "") or ""
        ).strip()
        d_str = str(
            ann_dir or getattr(self._main_window, "video_results_folder", "") or ""
        ).strip()
        if not d_str and v_str:
            cand = Path(v_str).with_suffix("")
            if cand.is_dir():
                d_str = str(cand)
        if v_str:
            self.batch_video_edit.setText(v_str)
        if d_str:
            self.batch_ann_dir_edit.setText(d_str)

    def _populate_checkpoints(self) -> None:
        current = self.ckpt_combo.currentText().strip()
        self.ckpt_combo.clear()
        ckpt_dir = Path.home() / ".annolid" / "models" / "mouse_part_morph"
        found: List[Path] = []
        if ckpt_dir.is_dir():
            candidates = list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.onnx"))
            found = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
        for p in found:
            self.ckpt_combo.addItem(str(p))
        if current and self.ckpt_combo.findText(current) < 0:
            self.ckpt_combo.insertItem(0, current)
            self.ckpt_combo.setCurrentIndex(0)

    def refresh_instances_from_canvas(
        self,
        *,
        preferred_label: Optional[str] = None,
    ) -> None:
        self.instance_combo.clear()
        self.instance_combo.addItem(self.tr("All instances on current frame"), "")
        _rgb, masks, _polys, _gids, _kps = _extract_canvas_frame_and_instances(
            self._main_window
        )
        for lbl in masks:
            self.instance_combo.addItem(str(lbl), str(lbl))
        if preferred_label:
            idx = self.instance_combo.findData(str(preferred_label))
            if idx >= 0:
                self.instance_combo.setCurrentIndex(idx)

    def _sync_method_controls(self) -> None:
        method = str(self.method_combo.currentData() or "atlas_3d_syn")
        needs_ckpt = method in {"morph_net", "atlas_hybrid"}
        uses_syn = method in {"atlas_3d_syn", "atlas_hybrid"}
        self.ckpt_combo.setEnabled(needs_ckpt)
        self.ckpt_browse_btn.setEnabled(needs_ckpt)
        self.auto_bootstrap_cb.setEnabled(needs_ckpt)
        self.work_size_combo.setEnabled(uses_syn)
        self.syn_coarse_spin.setEnabled(uses_syn)
        self.syn_fine_spin.setEnabled(uses_syn)
        self.syn_sigma_spin.setEnabled(uses_syn)

    def _update_preset_hint(self) -> None:
        key = str(self.train_preset_combo.currentData() or "balanced")
        self.preset_hint_label.setText(self.tr(_PRESET_DESCRIPTIONS.get(key, "")))

    def _build_current_request(self) -> MouseBodyPartEstimationRequest:
        method = str(self.method_combo.currentData() or "atlas_3d_syn")
        ckpt = self.ckpt_combo.currentText().strip() or None
        return MouseBodyPartEstimationRequest(
            method=method,
            camera_view=str(self.view_combo.currentData() or "auto"),
            granularity=str(self.granularity_combo.currentData() or "semantic"),
            tail_mode=str(self.tail_mode_combo.currentData() or "auto"),
            polarity_override=str(self.polarity_combo.currentData() or "auto"),
            work_size=int(self.work_size_combo.currentData() or 96),
            syn_iterations=(
                int(self.syn_coarse_spin.value()),
                int(self.syn_fine_spin.value()),
            ),
            syn_grad_sigma=float(self.syn_sigma_spin.value()),
            boundary_refine=self.boundary_refine_cb.isChecked(),
            potts_refine=self.boundary_refine_cb.isChecked(),
            qualify_label_with_instance=self.qualify_labels_cb.isChecked(),
            emit_estimated_keypoints=self.emit_keypoints_cb.isChecked(),
            morph_checkpoint_path=ckpt
            if method in {"morph_net", "atlas_hybrid"}
            else None,
            auto_bootstrap_morph_net=self.auto_bootstrap_cb.isChecked(),
        )

    def _set_busy(self, busy: bool, status_msg: str = "") -> None:
        for btn in (
            self.run_preview_btn,
            self.flip_polarity_btn,
            self.run_batch_btn,
            self.start_train_btn,
        ):
            btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if status_msg:
            self.status_label.setText(status_msg)
        if not busy and self.progress_bar.value() < 100:
            self.progress_bar.setValue(0)

    def _launch_worker(
        self,
        fn: Callable[..., Any],
        *,
        on_success: Callable[[Any], None],
        on_log: Optional[Callable[[str], None]] = None,
        start_status: str = "Running…",
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Task Already Running"),
                self.tr("Please wait for the active task to finish or click Cancel."),
            )
            return
        self._set_busy(True, start_status)
        self.progress_bar.setValue(5)
        worker = _MousePartTaskWorker(fn, parent=self)
        self._worker = worker
        if on_log is not None:
            worker.logLine.connect(on_log)
        worker.progressChanged.connect(self._on_worker_progress)

        def _handle_ok(res: Any) -> None:
            self._set_busy(False, self.tr("Done."))
            on_success(res)

        def _handle_err(exc: Any) -> None:
            self._set_busy(False, self.tr("Stopped / Error."))
            if isinstance(exc, InterruptedError):
                self.status_label.setText(self.tr("Cancelled."))
                return
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Operation Failed"),
                str(exc),
            )

        def _cleanup() -> None:
            self._worker = None
            worker.deleteLater()

        worker.succeeded.connect(_handle_ok)
        worker.failed.connect(_handle_err)
        worker.finished.connect(_cleanup)
        worker.start()

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(int(max(0, min(100, pct))))
        if msg:
            self.status_label.setText(str(msg))

    def _cancel_active_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.status_label.setText(self.tr("Cancelling…"))

    # ------------------------------------------------------------------ #
    # Tab 1: Interactive Registration & Preview Actions
    # ------------------------------------------------------------------ #

    def _on_run_preview_clicked(self) -> None:
        selected_inst = str(self.instance_combo.currentData() or "").strip() or None
        rgb, masks, polys, gids, kps = _extract_canvas_frame_and_instances(
            self._main_window,
            selected_instance=selected_inst,
        )
        if rgb is None or not masks:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("No Instance Masks on Current Frame"),
                self.tr(
                    "Open a frame with at least one Cutie / polygon instance mask first, "
                    "then click Refresh and Run Registration Preview."
                ),
            )
            return

        req = self._build_current_request()
        if (
            req.method == "morph_net"
            and not req.morph_checkpoint_path
            and not req.auto_bootstrap_morph_net
        ):
            QtWidgets.QMessageBox.information(
                self,
                self.tr("MorphNet Checkpoint Required"),
                self.tr(
                    "Select a trained MousePartMorphNet .pt/.onnx checkpoint, enable "
                    "'Auto-bootstrap default MorphNet', or train one in Tab 3."
                ),
            )
            return

        def _task(
            log_callback=None, progress_callback=None, cancel_event=None
        ) -> FramePartEstimationResult:
            _ = (log_callback, cancel_event)
            if progress_callback is not None:
                progress_callback(20, "Registering 3D mouse model to Cutie mask(s)…")
            res = estimate_mouse_body_parts_on_frame(
                rgb,
                masks,
                request=req,
                parent_polygons=polys,
                group_ids=gids,
                keypoints_by_instance=kps,
                render_diagnostics=True,
            )
            if progress_callback is not None:
                progress_callback(100, "Preview complete.")
            return res

        self._launch_worker(
            _task,
            on_success=self._on_preview_finished,
            start_status=self.tr("Running 3D mouse body-part estimation…"),
        )

    def _on_flip_polarity_clicked(self) -> None:
        cur = str(self.polarity_combo.currentData() or "auto")
        next_val = "keep" if cur == "flip" else "flip"
        idx = self.polarity_combo.findData(next_val)
        if idx >= 0:
            self.polarity_combo.setCurrentIndex(idx)
        self._on_run_preview_clicked()

    def _on_preview_finished(self, result: FramePartEstimationResult) -> None:
        self._last_frame_result = result
        self.apply_canvas_btn.setEnabled(bool(result.all_part_shapes))
        self.diag_instance_combo.blockSignals(True)
        self.diag_instance_combo.clear()
        for inst_lbl in result.instances:
            self.diag_instance_combo.addItem(inst_lbl, inst_lbl)
        self.diag_instance_combo.blockSignals(False)
        self._display_selected_instance_diagnostics()
        summary = result.summary
        self.status_label.setText(
            self.tr(
                "Estimated {parts} body-part polygon(s) across {inst} instance(s) "
                "(mean Dice {dice:.3f}, {ms:.1f} ms)."
            ).format(
                parts=int(summary.get("part_shape_count", 0)),
                inst=int(summary.get("instance_count", 0)),
                dice=float(summary.get("mean_dice", 0.0)),
                ms=float(summary.get("total_runtime_ms", 0.0)),
            )
        )

    def _display_selected_instance_diagnostics(self) -> None:
        res = self._last_frame_result
        if res is None or not res.instances:
            return
        inst_lbl = str(self.diag_instance_combo.currentData() or "")
        est: Optional[InstancePartEstimate] = res.instances.get(inst_lbl)
        if est is None:
            est = next(iter(res.instances.values()))

        self.preview_parts_box.set_rgb_image(est.part_overlay_rgb)
        self.preview_atlas_box.set_rgb_image(est.atlas_preview_rgb)
        self.preview_grid_box.set_rgb_image(est.deformation_grid_rgb)

        # Build compact color legend
        chips = []
        for pname in est.part_predictions:
            r, g, b = MOUSE_PART_COLORS_RGB.get(pname, (148, 163, 184))
            chips.append(
                f"<span style='color:rgb({r},{g},{b});font-weight:600;'>■ {pname}</span>"
            )
        self.legend_label.setText("&nbsp;&nbsp;".join(chips))

        # Format quantitative registration QC + fitted 3D pose card
        m = est.metrics
        p = est.pose_dict
        lines = [
            f"Instance: {est.instance_label}   |   Method: {est.method}",
            "─" * 48,
            f"Mask Dice (Rigid → SyN):  {m.get('dice_rigid', 0):.3f} → {m.get('dice_final', 0):.3f}  (IoU {m.get('iou_final', 0):.3f})",
            f"SDF NCC   (Rigid → SyN):  {m.get('ncc_sdf_rigid', 0):.3f} → {m.get('ncc_sdf_final', 0):.3f}",
            f"Jacobian det(J):          min={m.get('min_jacobian', 1):.3f}, mean={m.get('mean_jacobian', 1):.3f}, folded={100.0 * float(m.get('folded_pixel_ratio', 0)):.2f}%",
            f"Displacement (px):        mean={m.get('mean_displacement_px', 0):.2f}, max={m.get('max_displacement_px', 0):.2f}",
            f"Confidence / Runtime:     {m.get('confidence', 0):.3f}  |  {m.get('runtime_ms', 0):.1f} ms",
            f"Polarity Margin / Cue:    {m.get('polarity_margin', 1.0):.3f}  ({m.get('polarity_cue_used', 'geometry')})"
            + (
                "  [AMBIGUOUS — check Flip 180°]"
                if m.get("polarity_ambiguous")
                else "  [OK]"
            ),
            "─" * 48,
            f"3D Mouse Pose: yaw={p.get('yaw_deg', 0):.1f}°, elev={p.get('elevation_deg', 90):.1f}°, "
            f"spine_bend={p.get('spine_bend', 0):.2f} rad, head_yaw={p.get('head_yaw', 0):.2f} rad",
            f"Body scale={p.get('scale', 1):.2f}, elong={p.get('body_elongation', 1):.2f}, "
            f"tail_len={p.get('tail_length_ratio', 0):.2f}, tail_curl={p.get('tail_curl', 0):.2f}",
            "─" * 48,
            "Predicted Body Parts:",
        ]
        for pname, pred in est.part_predictions.items():
            lines.append(
                f"  • {pname:14s}: area={pred.area_px:4d} px ({pred.area_ratio * 100:4.1f}%), conf={pred.confidence:.3f}"
            )
        if est.keypoints_full:
            lines.append(
                f"Estimated Keypoints ({len(est.keypoints_full)}): "
                + ", ".join(sorted(est.keypoints_full.keys()))
            )
        self.metrics_text.setPlainText("\n".join(lines))

    def _on_apply_to_canvas_clicked(self) -> None:
        res = self._last_frame_result
        if res is None or not res.all_part_shapes:
            return
        self.applyToCanvasRequested.emit(
            list(res.all_part_shapes), list(res.all_keypoint_shapes)
        )
        self.status_label.setText(
            self.tr("Applied {n} body-part shape(s) to current canvas frame.").format(
                n=len(res.all_part_shapes)
            )
        )

    # ------------------------------------------------------------------ #
    # Tab 2: Batch Video Propagation
    # ------------------------------------------------------------------ #

    def _browse_batch_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Source Video"),
            self.batch_video_edit.text().strip(),
            self.tr("Videos (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)"),
        )
        if path:
            self.batch_video_edit.setText(path)
            if not self.batch_ann_dir_edit.text().strip():
                cand = Path(path).with_suffix("")
                if cand.is_dir():
                    self.batch_ann_dir_edit.setText(str(cand))

    def _browse_batch_ann_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            self.tr("Select Tracked Annotation Directory"),
            self.batch_ann_dir_edit.text().strip(),
        )
        if d:
            self.batch_ann_dir_edit.setText(d)

    def _on_run_batch_clicked(self) -> None:
        video_path = self.batch_video_edit.text().strip()
        ann_dir = self.batch_ann_dir_edit.text().strip() or None
        if not video_path or not Path(video_path).is_file():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Video Required"),
                self.tr("Please select a valid source video file."),
            )
            return
        req = self._build_current_request()
        if (
            req.method == "morph_net"
            and not req.morph_checkpoint_path
            and not req.auto_bootstrap_morph_net
        ):
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("MorphNet Checkpoint Required"),
                self.tr(
                    "Select a MousePartMorphNet .pt/.onnx checkpoint, enable "
                    "'Auto-bootstrap default MorphNet', or train one in Tab 3."
                ),
            )
            return

        start_f = int(self.batch_start_spin.value())
        end_raw = int(self.batch_end_spin.value())
        end_f = None if end_raw < 0 else end_raw
        step_f = int(self.batch_step_spin.value())
        persist_json = self.batch_persist_json_cb.isChecked()
        export_csv = self.batch_export_csv_cb.isChecked()
        export_eth = self.batch_export_ethogram_cb.isChecked()
        self.batch_log.clear()

        def _task(log_callback=None, progress_callback=None, cancel_event=None):
            return run_mouse_body_part_video_registration(
                video_path,
                annotation_dir=ann_dir,
                request=req,
                start_frame=start_f,
                end_frame=end_f,
                step=step_f,
                persist_json=persist_json,
                export_csv=export_csv,
                export_ethogram=export_eth,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        self._launch_worker(
            _task,
            on_success=self._on_batch_finished,
            on_log=self.batch_log.appendPlainText,
            start_status=self.tr("Running batch mouse body-part registration…"),
        )

    def _on_batch_finished(self, report: Mapping[str, Any]) -> None:
        uncertain = [int(f) for f in (report.get("uncertain_frames") or ())]
        self._last_batch_uncertain_frames = uncertain
        self.jump_uncertain_btn.setEnabled(bool(uncertain))
        self.batch_log.appendPlainText(
            f"\nSummary: frames={report.get('frames_processed', 0)}, "
            f"instances={report.get('instances_segmented', 0)}, "
            f"parts={report.get('parts_emitted', 0)}, "
            f"mean_dice={report.get('mean_registration_dice')}"
        )
        if report.get("polarity_anchor_frame") is not None:
            self.batch_log.appendPlainText(
                f"Bidirectional Polarity Anchor Frame: {report['polarity_anchor_frame']}"
            )
        if report.get("polarity_ambiguous_frames"):
            self.batch_log.appendPlainText(
                f"Ambiguous Polarity Frames Flagged: {report['polarity_ambiguous_frames']}"
            )
        if report.get("tracking_csv"):
            self.batch_log.appendPlainText(f"Tracking CSV: {report['tracking_csv']}")
        if report.get("ethogram_json"):
            self.batch_log.appendPlainText(f"Ethogram JSON: {report['ethogram_json']}")
        if uncertain:
            self.batch_log.appendPlainText(
                f"Top uncertain frames for optional review: {uncertain}"
            )
        self.status_label.setText(
            str(report.get("message") or self.tr("Batch complete."))
        )

    def _on_jump_uncertain_clicked(self) -> None:
        if self._last_batch_uncertain_frames:
            self.jumpToFrameRequested.emit(int(self._last_batch_uncertain_frames[0]))

    # ------------------------------------------------------------------ #
    # Tab 3: Design & Train Small Network (MousePartMorphNet)
    # ------------------------------------------------------------------ #

    def _browse_checkpoint(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Trained MousePartMorphNet Checkpoint"),
            str(Path.home() / ".annolid" / "models" / "mouse_part_morph"),
            self.tr("MorphNet Checkpoints (*.pt *.pth *.onnx);;All Files (*)"),
        )
        if path:
            if self.ckpt_combo.findText(path) < 0:
                self.ckpt_combo.insertItem(0, path)
            self.ckpt_combo.setCurrentText(path)

    def _browse_train_save_path(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Save MousePartMorphNet Checkpoint As"),
            str(
                Path.home()
                / ".annolid"
                / "models"
                / "mouse_part_morph"
                / "mouse_morph_custom.pt"
            ),
            self.tr("PyTorch Checkpoint (*.pt)"),
        )
        if path:
            self.train_save_edit.setText(path)

    def _on_start_training_clicked(self) -> None:
        preset = str(self.train_preset_combo.currentData() or "balanced")
        gran = str(self.train_granularity_combo.currentData() or "semantic")
        view = str(self.train_view_combo.currentData() or "top")
        use_rgb = self.train_use_rgb_cb.isChecked()
        n_train = int(self.train_samples_spin.value())
        n_val = int(self.val_samples_spin.value())
        epochs = int(self.train_epochs_spin.value())
        bs = int(self.train_batch_spin.value())
        lr = float(self.train_lr_spin.value())
        device = str(self.train_device_combo.currentData() or "").strip() or None
        save_path = self.train_save_edit.text().strip() or None
        export_onnx = (
            str(Path(save_path).with_suffix(".onnx"))
            if (self.train_export_onnx_cb.isChecked() and save_path)
            else None
        )
        adapt_video = (
            self.batch_video_edit.text().strip() or None
            if self.train_adapt_cutie_cb.isChecked()
            else None
        )
        adapt_dir = (
            self.batch_ann_dir_edit.text().strip() or None
            if self.train_adapt_cutie_cb.isChecked()
            else None
        )
        max_adapt = int(self.train_adapt_crops_spin.value())

        self.train_log.clear()
        self.curve_widget.clear_history()
        self.use_trained_btn.setEnabled(False)
        live_history: List[Dict[str, float]] = []

        def _on_train_log(line: str) -> None:
            self.train_log.appendPlainText(line)
            # Parse live per-epoch metrics to animate pure-Qt curve widget
            if line.startswith("Epoch ") and "val_dice=" in line:
                try:
                    parts = {
                        tok.split("=")[0]: float(tok.split("=")[1])
                        for tok in line.replace("|", " ").split()
                        if "=" in tok
                    }
                    live_history.append(
                        {
                            "train_loss": parts.get("train_loss", 0.0),
                            "val_loss": parts.get("val_loss", 0.0),
                            "val_dice": parts.get("val_dice", 0.0),
                            "val_sil_dice": parts.get("warp_sil_dice", 0.0),
                        }
                    )
                    self.curve_widget.set_history(live_history)
                except (ValueError, IndexError):
                    pass

        def _task(log_callback=None, progress_callback=None, cancel_event=None):
            return train_mouse_part_morph_net_service(
                preset=preset,
                granularity=gran,
                camera_view=view,
                use_rgb=use_rgb,
                num_train_samples=n_train,
                num_val_samples=n_val,
                epochs=epochs,
                batch_size=bs,
                learning_rate=lr,
                device=device,
                adaptation_video_path=adapt_video,
                adaptation_annotation_dir=adapt_dir,
                max_adaptation_crops=max_adapt,
                save_path=save_path,
                export_onnx_path=export_onnx,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        self._launch_worker(
            _task,
            on_success=self._on_training_finished,
            on_log=_on_train_log,
            start_status=self.tr("Training MousePartMorphNet…"),
        )

    def _on_training_finished(self, report: Mapping[str, Any]) -> None:
        hist = report.get("history") or []
        if hist:
            self.curve_widget.set_history(hist)
        ckpt = str(report.get("checkpoint_path") or "").strip()
        if ckpt:
            self._last_trained_checkpoint = ckpt
            self._populate_checkpoints()
            if self.ckpt_combo.findText(ckpt) < 0:
                self.ckpt_combo.insertItem(0, ckpt)
            self.ckpt_combo.setCurrentText(ckpt)
            self.use_trained_btn.setEnabled(True)
        self.status_label.setText(
            self.tr(
                "Trained MousePartMorphNet ({params:,} params, {kb:.1f} KB) — best val Dice {dice:.3f}."
            ).format(
                params=int(report.get("param_count", 0)),
                kb=float(report.get("checkpoint_size_kb", 0.0)),
                dice=float(report.get("best_val_dice", 0.0)),
            )
        )

    def _on_use_trained_model_clicked(self) -> None:
        if not self._last_trained_checkpoint:
            return
        idx = self.method_combo.findData("morph_net")
        if idx >= 0:
            self.method_combo.setCurrentIndex(idx)
        self.ckpt_combo.setCurrentText(self._last_trained_checkpoint)
        self._sync_method_controls()
        self.tabs.setCurrentIndex(0)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(1500)
        super().closeEvent(event)


__all__ = ["MouseBodyPartStudioDialog"]
