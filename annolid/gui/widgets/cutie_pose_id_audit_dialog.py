"""Interactive Cutie Mask -> Pose ID Auto-Correction & Minimal-Effort Audit UI.

Pure ``qtpy`` + NumPy implementation (zero eager ``pandas`` / ``matplotlib`` /
``torch`` imports) so it stays compatible with lean ``annolid[gui]`` and frozen
desktop bundles.

Provides:
- ``CutiePoseOverlayPreviewCanvas``: lightweight ``QPainter`` frame overlay
  rendering Cutie tracked instance masks, pose skeletons, and chimera foreign
  keypoint rings (with optional dimmed video frame backdrop).
- ``CutiePoseIDAuditWidget``: embeddable panel (used in Pose Estimation
  Workbench Tab 7 and standalone ``CutiePoseIDAuditDialog``) with dry-run
  preview, review-burden KPI meter, ranked span table, one-click span triage
  (Approve, Swap / Swap Forward, Revert, Override, Skip, Next Pending),
  resumable audit decision JSON save/load, and Label Queue export.
- ``CutiePoseIDAuditDialog``: non-modal top-level dialog wrapper.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets._qc_ui_helpers import (
    SortableTableWidgetItem,
    apply_severity_style,
    apply_status_label_style,
    infer_sort_key,
)
from annolid.postprocessing.cutie_pose_id_correction import (
    AuditDecision,
    AuditSpan,
    CutiePoseIDConfig,
    CutiePoseIDCorrectionResult,
    FrameCorrectionRecord,
    FrameOverlayPreview,
    load_audit_decisions,
    load_frame_overlay_preview,
    recompute_result_with_decisions,
    save_audit_decisions,
    write_cutie_pose_audit_report,
)
from annolid.utils.logger import logger

__all__ = [
    "CutiePoseOverlayPreviewCanvas",
    "CutiePoseIDAuditWidget",
    "CutiePoseIDAuditDialog",
]

_PALETTE: Tuple[str, ...] = (
    "#38bdf8",  # sky
    "#f97316",  # orange
    "#4ade80",  # green
    "#e879f9",  # fuchsia
    "#facc15",  # yellow
    "#2dd4bf",  # teal
    "#fb7185",  # rose
    "#a78bfa",  # violet
)

_RETIRING_AUDIT_WORKERS: List[QtCore.QThread] = []


class _AuditBackgroundWorker(QtCore.QThread):
    """Background worker so long multi-thousand-frame audits never block Qt."""

    finishedResult = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[[], Any],
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._task_name = str(task_name)
        self._fn = fn

    def run(self) -> None:  # noqa: N802
        try:
            res = self._fn()
        except Exception as exc:
            logger.error(
                "Cutie pose ID audit task '%s' failed: %s",
                self._task_name,
                exc,
                exc_info=True,
            )
            self.failed.emit(self._task_name, str(exc))
            return
        self.finishedResult.emit(self._task_name, res)


class CutiePoseOverlayPreviewCanvas(QtWidgets.QWidget):
    """Lightweight ``QPainter`` canvas overlaying Cutie masks and pose skeletons."""

    def __init__(
        self,
        title: str,
        *,
        show_corrected: bool = False,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._show_corrected = bool(show_corrected)
        self._preview: Optional[FrameOverlayPreview] = None
        self._backdrop_image: Optional[QtGui.QImage] = None
        self._color_map: Dict[str, QtGui.QColor] = {}
        self.setMinimumSize(260, 175)

    def set_preview(
        self,
        preview: Optional[FrameOverlayPreview],
        *,
        backdrop_image: Optional[QtGui.QImage] = None,
        canonical_ids: Sequence[str] = (),
    ) -> None:
        self._preview = preview
        self._backdrop_image = backdrop_image
        ordered_ids: List[str] = list(canonical_ids)
        if preview is not None:
            for mid, _ in preview.masks:
                if mid not in ordered_ids:
                    ordered_ids.append(mid)
            poses = (
                preview.corrected_poses
                if self._show_corrected
                else preview.original_poses
            )
            for pid, _, _ in poses:
                if pid not in ordered_ids:
                    ordered_ids.append(pid)
        self._color_map = {
            ident: QtGui.QColor(_PALETTE[idx % len(_PALETTE)])
            for idx, ident in enumerate(ordered_ids)
        }
        self.update()

    def _color_for(self, ident: str) -> QtGui.QColor:
        if ident not in self._color_map:
            self._color_map[ident] = QtGui.QColor(
                _PALETTE[len(self._color_map) % len(_PALETTE)]
            )
        return QtGui.QColor(self._color_map[ident])

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        hdr = (
            f"{self._title} — Frame {self._preview.frame_number}"
            if self._preview is not None
            else self._title
        )
        painter.setPen(QtGui.QColor("#e2e8f0"))
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(8, 17, hdr)
        font.setBold(False)
        painter.setFont(font)

        if self._preview is None:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                rect, QtCore.Qt.AlignCenter, "Select an audit span to inspect overlay"
            )
            return

        img_w = max(1.0, float(self._preview.image_size[0]))
        img_h = max(1.0, float(self._preview.image_size[1]))
        pad_x = 12.0
        pad_top = 24.0
        pad_bot = 10.0
        avail_w = max(20.0, float(rect.width()) - 2.0 * pad_x)
        avail_h = max(20.0, float(rect.height()) - pad_top - pad_bot)
        scale = min(avail_w / img_w, avail_h / img_h)
        ox = pad_x + 0.5 * (avail_w - img_w * scale)
        oy = pad_top + 0.5 * (avail_h - img_h * scale)

        def _tx(x: float, y: float) -> QtCore.QPointF:
            return QtCore.QPointF(ox + float(x) * scale, oy + float(y) * scale)

        # Optional dimmed video frame backdrop
        if self._backdrop_image is not None and not self._backdrop_image.isNull():
            target_rect = QtCore.QRectF(ox, oy, img_w * scale, img_h * scale)
            painter.save()
            painter.setOpacity(0.55)
            painter.drawImage(target_rect, self._backdrop_image)
            painter.restore()

        # 1. Draw Cutie instance masks (translucent fill + dashed boundary + badge)
        for mask_id, poly_pts in self._preview.masks:
            if len(poly_pts) < 2:
                continue
            col = self._color_for(mask_id)
            fill = QtGui.QColor(col)
            fill.setAlpha(68)
            pen = QtGui.QPen(col, 1.8, QtCore.Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(fill)
            qpts = [_tx(x, y) for x, y in poly_pts]
            if len(qpts) >= 3:
                painter.drawPolygon(QtGui.QPolygonF(qpts))
            else:
                painter.drawRect(QtCore.QRectF(qpts[0], qpts[1]))
            min_y_pt = min(qpts, key=lambda p: p.y())
            painter.setPen(col)
            painter.drawText(
                QtCore.QPointF(
                    min_y_pt.x() + 2.0, max(pad_top + 10.0, min_y_pt.y() - 3.0)
                ),
                f"M:{mask_id}",
            )

        # 2. Draw Pose skeletons (bones + keypoints + pose ID badge)
        poses = (
            self._preview.corrected_poses
            if self._show_corrected
            else self._preview.original_poses
        )
        for pose_id, kp_coords, edges in poses:
            if not kp_coords:
                continue
            p_col = self._color_for(pose_id)
            painter.setPen(QtGui.QPen(p_col, 2.2))
            for a_kp, b_kp in edges:
                pa = kp_coords.get(a_kp)
                pb = kp_coords.get(b_kp)
                if pa is not None and pb is not None:
                    painter.drawLine(_tx(pa[0], pa[1]), _tx(pb[0], pb[1]))

            painter.setBrush(p_col)
            painter.setPen(QtGui.QPen(QtGui.QColor("#0f172a"), 1.0))
            pts_screen: List[QtCore.QPointF] = []
            for _kp_name, (kx, ky) in kp_coords.items():
                sp = _tx(kx, ky)
                pts_screen.append(sp)
                painter.drawEllipse(sp, 3.6, 3.6)

            if pts_screen:
                cx = sum(p.x() for p in pts_screen) / float(len(pts_screen))
                cy = sum(p.y() for p in pts_screen) / float(len(pts_screen))
                painter.setPen(QtGui.QColor("#ffffff"))
                painter.drawText(QtCore.QPointF(cx + 5.0, cy + 4.0), f"P:{pose_id}")

        # 3. Highlight chimera foreign keypoints (crimson) and rescued keypoints (emerald)
        foreign_list = (
            self._preview.corrected_foreign_keypoints
            if self._show_corrected
            else self._preview.foreign_keypoints
        )
        if foreign_list:
            warn_pen = QtGui.QPen(QtGui.QColor("#ef4444"), 2.2)
            painter.setPen(warn_pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            for fx, fy, kp_name, f_mask in foreign_list:
                sp = _tx(fx, fy)
                painter.drawEllipse(sp, 7.5, 7.5)
                painter.drawText(
                    QtCore.QPointF(sp.x() + 9.0, sp.y() - 2.0),
                    f"!{kp_name}∈{f_mask}",
                )
        if self._show_corrected and self._preview.rescued_keypoints:
            ok_pen = QtGui.QPen(QtGui.QColor("#22c55e"), 2.2)
            painter.setPen(ok_pen)
            painter.setBrush(QtCore.Qt.NoBrush)
            for rx, ry, kp_name, _from_id, to_id in self._preview.rescued_keypoints:
                sp = _tx(rx, ry)
                painter.drawEllipse(sp, 7.5, 7.5)
                painter.drawText(
                    QtCore.QPointF(sp.x() + 9.0, sp.y() - 2.0),
                    f"✓{kp_name}->{to_id}",
                )


class _OverrideMappingDialog(QtWidgets.QDialog):
    """Quick dialog for custom pose-ID -> Cutie-mask-ID overrides on a span."""

    def __init__(
        self,
        span: AuditSpan,
        canonical_mask_ids: Sequence[str],
        *,
        existing_override: Optional[Dict[str, str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            f"Override Pose IDs — Frames {span.frame_start}–{span.frame_end}"
        )
        self.setMinimumWidth(360)
        self._combos: Dict[str, QtWidgets.QComboBox] = {}

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            f"Choose the authoritative instance ID for each observed pose across frames "
            f"{span.frame_start}–{span.frame_end}:",
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QtWidgets.QFormLayout()
        choices = sorted(
            set(canonical_mask_ids)
            | set(span.affected_mask_ids)
            | set(span.observed_pose_ids)
        )
        for obs_id in sorted(span.observed_pose_ids or span.proposed_mapping.keys()):
            combo = QtWidgets.QComboBox(self)
            combo.setEditable(True)
            for ch in choices:
                combo.addItem(ch)
            initial = (existing_override or {}).get(
                obs_id, span.proposed_mapping.get(obs_id, obs_id)
            )
            idx = combo.findText(initial)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setEditText(initial)
            self._combos[obs_id] = combo
            form.addRow(f"Pose '{obs_id}' ->", combo)
        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def mapping(self) -> Dict[str, str]:
        return {
            obs_id: combo.currentText().strip()
            for obs_id, combo in self._combos.items()
            if combo.currentText().strip()
        }


class CutiePoseIDAuditWidget(QtWidgets.QWidget):
    """Minimal-effort audit & auto-correction workbench for Cutie mask-guided pose IDs."""

    jumpToFrameRequested = QtCore.Signal(int)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    correctionApplied = QtCore.Signal(object)

    _MAX_PREVIEW_CACHE = 64

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_mask_source: Optional[str | Path] = None,
        initial_pose_source: Optional[str | Path] = None,
        pose_schema_provider: Optional[Callable[[], Optional[str]]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._pose_schema_provider = pose_schema_provider
        self._active_worker: Optional[_AuditBackgroundWorker] = None
        self._base_result: Optional[CutiePoseIDCorrectionResult] = None
        self._effective_result: Optional[CutiePoseIDCorrectionResult] = None
        self._decisions: Dict[str, AuditDecision] = {}
        self._visible_spans: List[AuditSpan] = []
        self._preview_cache: "OrderedDict[Tuple[int, str], FrameOverlayPreview]" = (
            OrderedDict()
        )
        self._current_preview_frame: Optional[int] = None

        self._build_ui()
        self._setup_shortcuts()
        self.apply_owner_context()
        if initial_mask_source:
            self.mask_src_edit.setText(str(Path(initial_mask_source).expanduser()))
        if initial_pose_source:
            self.pose_src_edit.setText(str(Path(initial_pose_source).expanduser()))

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        intro = QtWidgets.QLabel(
            "Anchor multi-animal pose instance IDs to Cutie tracked instance masks. "
            "High-confidence frames are auto-corrected automatically; only ambiguous overlaps, "
            "chimeras, flickers, or suspect Cutie frames are compressed into ranked audit spans.",
            self,
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        # Source path selectors
        src_grid = QtWidgets.QGridLayout()
        src_grid.setSpacing(5)

        src_grid.addWidget(QtWidgets.QLabel("Cutie Masks:", self), 0, 0)
        self.mask_src_edit = QtWidgets.QLineEdit(self)
        self.mask_src_edit.setPlaceholderText(
            "LabelMe / AnnotationStore folder or *_tracking.csv with Cutie tracked masks"
        )
        mask_dir_btn = QtWidgets.QPushButton("Folder…", self)
        mask_dir_btn.clicked.connect(
            lambda: self._browse_dir(self.mask_src_edit, "Select Cutie Mask Folder")
        )
        mask_file_btn = QtWidgets.QPushButton("CSV…", self)
        mask_file_btn.clicked.connect(
            lambda: self._browse_file(
                self.mask_src_edit,
                "Select Cutie Tracking CSV",
                "CSV Files (*.csv);;All Files (*)",
            )
        )
        src_grid.addWidget(self.mask_src_edit, 0, 1)
        src_grid.addWidget(mask_dir_btn, 0, 2)
        src_grid.addWidget(mask_file_btn, 0, 3)

        src_grid.addWidget(QtWidgets.QLabel("Pose Source:", self), 1, 0)
        self.pose_src_edit = QtWidgets.QLineEdit(self)
        self.pose_src_edit.setPlaceholderText(
            "(Optional — blank uses Cutie Masks folder in co-located mode; or choose SLEAP / DLC / COCO / LabelMe)"
        )
        pose_dir_btn = QtWidgets.QPushButton("Folder…", self)
        pose_dir_btn.clicked.connect(
            lambda: self._browse_dir(self.pose_src_edit, "Select Pose Folder")
        )
        pose_file_btn = QtWidgets.QPushButton("File…", self)
        pose_file_btn.clicked.connect(
            lambda: self._browse_file(
                self.pose_src_edit,
                "Select Pose File",
                "Pose Files (*.slp *.h5 *.hdf5 *.csv *.json);;All Files (*)",
            )
        )
        src_grid.addWidget(self.pose_src_edit, 1, 1)
        src_grid.addWidget(pose_dir_btn, 1, 2)
        src_grid.addWidget(pose_file_btn, 1, 3)

        src_grid.addWidget(QtWidgets.QLabel("Output Path:", self), 2, 0)
        self.output_edit = QtWidgets.QLineEdit(self)
        self.output_edit.setPlaceholderText(
            "(Optional — blank updates LabelMe folder in place on Apply; set path for non-destructive export)"
        )
        out_dir_btn = QtWidgets.QPushButton("Folder…", self)
        out_dir_btn.clicked.connect(
            lambda: self._browse_dir(self.output_edit, "Select Output Folder")
        )
        out_file_btn = QtWidgets.QPushButton("Save As…", self)
        out_file_btn.clicked.connect(
            lambda: self._browse_save_file(
                self.output_edit,
                "Save Corrected Pose File",
                "Pose Export (*.csv *.json *.h5 *.slp);;All Files (*)",
            )
        )
        src_grid.addWidget(self.output_edit, 2, 1)
        src_grid.addWidget(out_dir_btn, 2, 2)
        src_grid.addWidget(out_file_btn, 2, 3)
        root.addLayout(src_grid)

        # Collapsible thresholds & tuning bar
        opts_toggle_row = QtWidgets.QHBoxLayout()
        self.options_toggle_btn = QtWidgets.QToolButton(self)
        self.options_toggle_btn.setText("Thresholds && Options ▸")
        self.options_toggle_btn.setCheckable(True)
        self.options_toggle_btn.toggled.connect(self._toggle_options_box)
        opts_toggle_row.addWidget(self.options_toggle_btn)

        self.preview_btn = QtWidgets.QPushButton("Preview && Audit (Dry-Run)", self)
        self.preview_btn.clicked.connect(self.run_preview)
        self.apply_btn = QtWidgets.QPushButton("Apply Corrections && Decisions", self)
        self.apply_btn.setEnabled(False)
        self.apply_btn.setStyleSheet(
            "QPushButton { background-color: #b43f3f; color: white; font-weight: 600; }"
        )
        self.apply_btn.clicked.connect(self.run_apply)

        self.load_decisions_btn = QtWidgets.QPushButton("Load Decisions…", self)
        self.load_decisions_btn.clicked.connect(self._load_decisions_dialog)
        self.save_decisions_btn = QtWidgets.QPushButton("Save Decisions…", self)
        self.save_decisions_btn.setEnabled(False)
        self.save_decisions_btn.clicked.connect(self._save_decisions_dialog)
        self.export_report_btn = QtWidgets.QPushButton("Export Report…", self)
        self.export_report_btn.setEnabled(False)
        self.export_report_btn.clicked.connect(self._export_report_dialog)

        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedWidth(120)
        self.progress_bar.setVisible(False)

        opts_toggle_row.addWidget(self.preview_btn)
        opts_toggle_row.addWidget(self.apply_btn)
        opts_toggle_row.addWidget(self.load_decisions_btn)
        opts_toggle_row.addWidget(self.save_decisions_btn)
        opts_toggle_row.addWidget(self.export_report_btn)
        opts_toggle_row.addWidget(self.progress_bar)
        opts_toggle_row.addStretch(1)
        root.addLayout(opts_toggle_row)

        self.options_box = QtWidgets.QGroupBox("Matching & Audit Thresholds", self)
        og = QtWidgets.QGridLayout(self.options_box)
        og.setSpacing(6)

        self.min_cont_spin = QtWidgets.QDoubleSpinBox(self)
        self.min_cont_spin.setRange(0.0, 1.0)
        self.min_cont_spin.setSingleStep(0.05)
        self.min_cont_spin.setDecimals(2)
        self.min_cont_spin.setValue(0.50)

        self.min_margin_spin = QtWidgets.QDoubleSpinBox(self)
        self.min_margin_spin.setRange(0.0, 1.0)
        self.min_margin_spin.setSingleStep(0.05)
        self.min_margin_spin.setDecimals(2)
        self.min_margin_spin.setValue(0.25)

        self.max_dist_spin = QtWidgets.QDoubleSpinBox(self)
        self.max_dist_spin.setRange(0.0, 500.0)
        self.max_dist_spin.setSingleStep(5.0)
        self.max_dist_spin.setDecimals(1)
        self.max_dist_spin.setSuffix(" px")
        self.max_dist_spin.setValue(40.0)

        self.overlap_iou_spin = QtWidgets.QDoubleSpinBox(self)
        self.overlap_iou_spin.setRange(0.05, 1.0)
        self.overlap_iou_spin.setSingleStep(0.05)
        self.overlap_iou_spin.setDecimals(2)
        self.overlap_iou_spin.setValue(0.20)

        self.span_gap_spin = QtWidgets.QSpinBox(self)
        self.span_gap_spin.setRange(0, 100)
        self.span_gap_spin.setValue(3)

        self.naming_combo = QtWidgets.QComboBox(self)
        self.naming_combo.addItem("Preserve existing", "preserve")
        self.naming_combo.addItem("Prefixed (id_kp)", "prefixed")
        self.naming_combo.addItem("Plain (kp + metadata)", "plain")

        self.start_frame_spin = QtWidgets.QSpinBox(self)
        self.start_frame_spin.setRange(0, 10_000_000)
        self.start_frame_spin.setValue(0)
        self.end_frame_spin = QtWidgets.QSpinBox(self)
        self.end_frame_spin.setRange(-1, 10_000_000)
        self.end_frame_spin.setSpecialValueText("All")
        self.end_frame_spin.setValue(-1)

        self.stabilize_flicker_cb = QtWidgets.QCheckBox(
            "Stabilize short low-margin flickers (<=2f)", self
        )
        self.stabilize_flicker_cb.setChecked(True)
        self.check_cutie_health_cb = QtWidgets.QCheckBox(
            "Audit Cutie mask health (recovery/jumps/swaps)", self
        )
        self.check_cutie_health_cb.setChecked(True)
        self.exclude_occluded_cb = QtWidgets.QCheckBox(
            "Exclude occluded keypoints from scoring", self
        )
        self.exclude_occluded_cb.setChecked(True)
        self.auto_rescue_chimeras_cb = QtWidgets.QCheckBox(
            "Auto-rescue non-colliding chimera keypoints", self
        )
        self.auto_rescue_chimeras_cb.setChecked(False)
        self.auto_rescue_chimeras_cb.setToolTip(
            "Opt-in: automatically transfer or mutually swap foreign chimera keypoints to their owning Cutie masks when non-colliding."
        )

        og.addWidget(QtWidgets.QLabel("Min In-Mask:"), 0, 0)
        og.addWidget(self.min_cont_spin, 0, 1)
        og.addWidget(QtWidgets.QLabel("Min Margin:"), 0, 2)
        og.addWidget(self.min_margin_spin, 0, 3)
        og.addWidget(QtWidgets.QLabel("Max Dist:"), 0, 4)
        og.addWidget(self.max_dist_spin, 0, 5)
        og.addWidget(QtWidgets.QLabel("Overlap IoU:"), 0, 6)
        og.addWidget(self.overlap_iou_spin, 0, 7)

        og.addWidget(QtWidgets.QLabel("Span Gap:"), 1, 0)
        og.addWidget(self.span_gap_spin, 1, 1)
        og.addWidget(QtWidgets.QLabel("Naming:"), 1, 2)
        og.addWidget(self.naming_combo, 1, 3)
        og.addWidget(QtWidgets.QLabel("Start:"), 1, 4)
        og.addWidget(self.start_frame_spin, 1, 5)
        og.addWidget(QtWidgets.QLabel("End:"), 1, 6)
        og.addWidget(self.end_frame_spin, 1, 7)

        cb_row = QtWidgets.QHBoxLayout()
        cb_row.addWidget(self.stabilize_flicker_cb)
        cb_row.addWidget(self.check_cutie_health_cb)
        cb_row.addWidget(self.exclude_occluded_cb)
        cb_row.addWidget(self.auto_rescue_chimeras_cb)
        cb_row.addStretch(1)
        og.addLayout(cb_row, 2, 0, 1, 8)

        self.options_box.setVisible(False)
        root.addWidget(self.options_box)

        # KPI / Review-Burden Summary Banner
        self.summary_label = QtWidgets.QLabel(
            "Click 'Preview & Audit (Dry-Run)' to compute Cutie mask-guided pose ID corrections and review burden.",
            self,
        )
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        # Filter + Rapid Triage Toolbar
        filter_row = QtWidgets.QHBoxLayout()
        filter_row.addWidget(QtWidgets.QLabel("Show:", self))
        self.filter_combo = QtWidgets.QComboBox(self)
        self.filter_combo.addItem("Needs Review Only (Minimal Effort)", "needs_review")
        self.filter_combo.addItem("Pending Decisions Only", "pending")
        self.filter_combo.addItem("Needs Review + Switch Spot-Checks", "all")
        self.filter_combo.currentIndexChanged.connect(self._render_spans_table)
        filter_row.addWidget(self.filter_combo)

        self.search_edit = QtWidgets.QLineEdit(self)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Filter by frame, issue, or animal ID…")
        self.search_edit.textChanged.connect(lambda _t: self._render_spans_table())
        filter_row.addWidget(self.search_edit, 1)

        self.decisions_counter_label = QtWidgets.QLabel("0 / 0 spans decided", self)
        filter_row.addWidget(self.decisions_counter_label)
        root.addLayout(filter_row)

        triage_row = QtWidgets.QHBoxLayout()
        self.approve_btn = QtWidgets.QPushButton("Approve (A)", self)
        self.approve_btn.setToolTip(
            "Accept Cutie auto-correction for this span and advance to next pending span (A)"
        )
        self.approve_btn.clicked.connect(self.approve_selected_span)

        self.swap_btn = QtWidgets.QPushButton("Swap IDs (S)", self)
        self.swap_btn.setToolTip("Swap the two conflicting animal IDs on this span (S)")
        self.swap_btn.clicked.connect(self.swap_selected_span)

        self.propagate_swap_cb = QtWidgets.QCheckBox("Swap forward", self)
        self.propagate_swap_cb.setToolTip(
            "When checked, Swap IDs propagates from this span's start frame to the end of the video"
        )

        self.revert_btn = QtWidgets.QPushButton("Revert Original (R)", self)
        self.revert_btn.setToolTip(
            "Keep original pose IDs for this span (override Cutie mask) (R)"
        )
        self.revert_btn.clicked.connect(self.revert_selected_span)

        self.override_btn = QtWidgets.QPushButton("Override… (O)", self)
        self.override_btn.setToolTip(
            "Assign a custom pose-ID -> Cutie-ID mapping for this span (O)"
        )
        self.override_btn.clicked.connect(self.override_selected_span)

        self.rescue_chimera_btn = QtWidgets.QPushButton("Rescue Chimera (C)", self)
        self.rescue_chimera_btn.setToolTip(
            "Safely transfer or mutually swap foreign chimera keypoints to their owning Cutie masks on this span (C)"
        )
        self.rescue_chimera_btn.clicked.connect(self.rescue_chimera_selected_span)

        self.skip_btn = QtWidgets.QPushButton("Defer (K)", self)
        self.skip_btn.setToolTip("Defer this span for manual canvas editing (K)")
        self.skip_btn.clicked.connect(self.skip_selected_span)

        self.prev_span_btn = QtWidgets.QPushButton("◀ Prev", self)
        self.prev_span_btn.clicked.connect(lambda: self._step_span(-1))
        self.next_pending_btn = QtWidgets.QPushButton("Next Pending ▶ (N)", self)
        self.next_pending_btn.clicked.connect(self.jump_next_pending)

        self.approve_all_btn = QtWidgets.QPushButton("Approve All Pending", self)
        self.approve_all_btn.clicked.connect(self.approve_all_pending)

        self.send_queue_btn = QtWidgets.QPushButton("Send Pending to Queue", self)
        self.send_queue_btn.setToolTip(
            "Send only the key frame of each pending audit span to Annolid's Frame Selection Queue"
        )
        self.send_queue_btn.clicked.connect(self.send_pending_to_queue)

        for btn in (
            self.approve_btn,
            self.swap_btn,
            self.revert_btn,
            self.override_btn,
            self.rescue_chimera_btn,
            self.skip_btn,
            self.prev_span_btn,
            self.next_pending_btn,
            self.approve_all_btn,
            self.send_queue_btn,
        ):
            btn.setEnabled(False)

        triage_row.addWidget(self.approve_btn)
        triage_row.addWidget(self.swap_btn)
        triage_row.addWidget(self.propagate_swap_cb)
        triage_row.addWidget(self.revert_btn)
        triage_row.addWidget(self.override_btn)
        triage_row.addWidget(self.rescue_chimera_btn)
        triage_row.addWidget(self.skip_btn)
        triage_row.addSpacing(8)
        triage_row.addWidget(self.prev_span_btn)
        triage_row.addWidget(self.next_pending_btn)
        triage_row.addStretch(1)
        triage_row.addWidget(self.approve_all_btn)
        triage_row.addWidget(self.send_queue_btn)
        root.addLayout(triage_row)

        # Vertical splitter: Audit Span Table (top) + Live Before/After Visual Overlay (bottom)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)

        self.spans_table = QtWidgets.QTableWidget(0, 10, self)
        self.spans_table.setHorizontalHeaderLabels(
            [
                "Decision",
                "Rank",
                "Frame Span",
                "Key Frame",
                "Severity",
                "Primary Issue",
                "Proposed Mapping",
                "Min Margin",
                "In-Mask",
                "Summary",
            ]
        )
        self.spans_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.spans_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.spans_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.spans_table.setAlternatingRowColors(True)
        self.spans_table.setSortingEnabled(True)
        self.spans_table.horizontalHeader().setStretchLastSection(True)
        self.spans_table.setToolTip(
            "Click a span to preview Before vs. After below; double-click to jump the main canvas to Key Frame."
        )
        self.spans_table.itemSelectionChanged.connect(self._on_span_selection_changed)
        self.spans_table.cellDoubleClicked.connect(self._on_span_double_clicked)
        splitter.addWidget(self.spans_table)

        preview_container = QtWidgets.QWidget(self)
        pv_layout = QtWidgets.QVBoxLayout(preview_container)
        pv_layout.setContentsMargins(0, 4, 0, 0)
        pv_layout.setSpacing(4)

        scrub_row = QtWidgets.QHBoxLayout()
        self.frame_prev_btn = QtWidgets.QPushButton("◀ -1f", self)
        self.frame_prev_btn.setEnabled(False)
        self.frame_prev_btn.clicked.connect(lambda: self._step_preview_frame(-1))
        self.frame_key_btn = QtWidgets.QPushButton("Key Frame", self)
        self.frame_key_btn.setEnabled(False)
        self.frame_key_btn.clicked.connect(self._jump_preview_to_key_frame)
        self.frame_next_btn = QtWidgets.QPushButton("+1f ▶", self)
        self.frame_next_btn.setEnabled(False)
        self.frame_next_btn.clicked.connect(lambda: self._step_preview_frame(1))
        self.jump_canvas_btn = QtWidgets.QPushButton("Jump Main Canvas", self)
        self.jump_canvas_btn.setEnabled(False)
        self.jump_canvas_btn.clicked.connect(self._emit_jump_preview_frame)

        self.video_backdrop_cb = QtWidgets.QCheckBox("Video backdrop", self)
        self.video_backdrop_cb.setChecked(False)
        self.video_backdrop_cb.toggled.connect(
            lambda _c: self._refresh_preview_canvas()
        )

        self.preview_info_label = QtWidgets.QLabel(
            "Select a span above to compare Original vs. Cutie-Corrected pose IDs.",
            self,
        )
        self.preview_info_label.setWordWrap(True)

        scrub_row.addWidget(self.frame_prev_btn)
        scrub_row.addWidget(self.frame_key_btn)
        scrub_row.addWidget(self.frame_next_btn)
        scrub_row.addWidget(self.jump_canvas_btn)
        scrub_row.addWidget(self.video_backdrop_cb)
        scrub_row.addWidget(self.preview_info_label, 1)
        pv_layout.addLayout(scrub_row)

        canvas_row = QtWidgets.QHBoxLayout()
        self.orig_preview_canvas = CutiePoseOverlayPreviewCanvas(
            "Before (Original Pose IDs + Cutie Masks)",
            show_corrected=False,
            parent=self,
        )
        self.corr_preview_canvas = CutiePoseOverlayPreviewCanvas(
            "After (Cutie-Corrected / Audited Pose IDs)",
            show_corrected=True,
            parent=self,
        )
        canvas_row.addWidget(self.orig_preview_canvas, 1)
        canvas_row.addWidget(self.corr_preview_canvas, 1)
        pv_layout.addLayout(canvas_row, 1)
        splitter.addWidget(preview_container)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

    def _setup_shortcuts(self) -> None:
        # Always scope shortcuts to this widget subtree so main-window shortcuts stay safe.
        bindings = (
            ("A", self.approve_selected_span),
            ("S", self.swap_selected_span),
            ("R", self.revert_selected_span),
            ("O", self.override_selected_span),
            ("C", self.rescue_chimera_selected_span),
            ("K", self.skip_selected_span),
            ("N", self.jump_next_pending),
        )
        self._shortcuts: List[QtWidgets.QShortcut] = []
        for key, slot in bindings:
            sc = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    # ------------------------------------------------------------------
    # Owner Context & File Browsers
    # ------------------------------------------------------------------
    def apply_owner_context(self) -> None:
        owner = self._owner_window
        if owner is None:
            return
        cand_dir: Optional[Path] = None
        for attr in ("video_results_folder", "annotation_dir"):
            raw = getattr(owner, attr, None)
            if raw and str(raw).strip():
                p = Path(str(raw)).expanduser()
                if p.is_dir():
                    cand_dir = p.resolve()
                    break
        if cand_dir is None:
            vfile = getattr(owner, "video_file", None)
            if vfile and Path(str(vfile)).is_file():
                maybe = Path(str(vfile)).with_suffix("")
                if maybe.is_dir():
                    cand_dir = maybe.resolve()
        if cand_dir is not None and not self.mask_src_edit.text().strip():
            self.mask_src_edit.setText(str(cand_dir))

    def _owner_pose_schema(self) -> Optional[str]:
        if callable(self._pose_schema_provider):
            provided = self._pose_schema_provider()
            if provided:
                return str(provided)
        owner = self._owner_window
        if owner is not None:
            ps = getattr(owner, "pose_schema_path", None)
            if ps:
                return str(ps)
        return None

    def _owner_video_path(self) -> Optional[str]:
        owner = self._owner_window
        if owner is not None:
            vp = getattr(owner, "video_file", None)
            if vp and Path(str(vp)).is_file():
                return str(vp)
        return None

    def _toggle_options_box(self, checked: bool) -> None:
        self.options_box.setVisible(bool(checked))
        self.options_toggle_btn.setText(
            "Thresholds && Options ▾" if checked else "Thresholds && Options ▸"
        )

    def _browse_dir(self, edit: QtWidgets.QLineEdit, title: str) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, edit.text().strip() or str(Path.cwd())
        )
        if chosen:
            edit.setText(chosen)

    def _browse_file(self, edit: QtWidgets.QLineEdit, title: str, filt: str) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, edit.text().strip() or str(Path.cwd()), filt
        )
        if chosen:
            edit.setText(chosen)

    def _browse_save_file(
        self, edit: QtWidgets.QLineEdit, title: str, filt: str
    ) -> None:
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, edit.text().strip() or str(Path.cwd()), filt
        )
        if chosen:
            edit.setText(chosen)

    def build_config(self) -> CutiePoseIDConfig:
        start_val = int(self.start_frame_spin.value())
        end_raw = int(self.end_frame_spin.value())
        return CutiePoseIDConfig(
            min_containment_fraction=float(self.min_cont_spin.value()),
            min_assignment_margin=float(self.min_margin_spin.value()),
            max_boundary_distance_px=float(self.max_dist_spin.value()),
            mask_overlap_iou_threshold=float(self.overlap_iou_spin.value()),
            stabilize_flicker=bool(self.stabilize_flicker_cb.isChecked()),
            check_cutie_mask_health=bool(self.check_cutie_health_cb.isChecked()),
            exclude_occluded_keypoints=bool(self.exclude_occluded_cb.isChecked()),
            auto_rescue_chimeras=bool(self.auto_rescue_chimeras_cb.isChecked()),
            span_merge_gap_frames=int(self.span_gap_spin.value()),
            start_frame=start_val if start_val > 0 else None,
            end_frame=end_raw if end_raw >= 0 else None,
            keypoint_naming_style=str(self.naming_combo.currentData() or "preserve"),
        )

    # ------------------------------------------------------------------
    # Execution (Background Worker + Synchronous Helper for Tests)
    # ------------------------------------------------------------------
    def _set_running(self, running: bool, label: str = "") -> None:
        self.preview_btn.setEnabled(not running)
        self.apply_btn.setEnabled(not running and self._base_result is not None)
        self.progress_bar.setVisible(running)
        if running and label:
            self.summary_label.setText(label)

    def _start_worker(self, task_name: str, fn: Callable[[], Any], status: str) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Audit Running",
                "A Cutie pose ID audit task is already running. Please wait for it to finish.",
            )
            return
        self._set_running(True, status)
        worker = _AuditBackgroundWorker(task_name, fn, parent=self)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_cleanup)
        self._active_worker = worker
        worker.start()

    def _on_worker_cleanup(self) -> None:
        self._set_running(False)
        if self._active_worker is not None:
            self._active_worker.deleteLater()
            self._active_worker = None

    def _on_worker_failed(self, task_name: str, err: str) -> None:
        self.summary_label.setText(f"{task_name} failed: {err}")
        apply_status_label_style(self.summary_label, "error")
        QtWidgets.QMessageBox.warning(self, "Cutie Pose ID Audit Failed", err)

    def _on_worker_finished(self, task_name: str, result: Any) -> None:
        if task_name == "preview":
            self._set_preview_result(result)
        elif task_name == "apply":
            self._on_apply_completed(result)

    def run_preview(
        self, *, synchronous: bool = False
    ) -> Optional[CutiePoseIDCorrectionResult]:
        mask_src = self.mask_src_edit.text().strip()
        if not mask_src:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Cutie Mask Source",
                "Please select a Cutie-tracked annotation folder or *_tracking.csv first.",
            )
            return None
        pose_src = self.pose_src_edit.text().strip() or None
        cfg = self.build_config()
        ps = self._owner_pose_schema()

        def _job() -> CutiePoseIDCorrectionResult:
            from annolid.services.track_analytics import run_cutie_pose_id_correction

            return run_cutie_pose_id_correction(
                mask_src,
                pose_src,
                pose_schema=ps,
                config=cfg,
                apply_changes=False,
            )

        if synchronous:
            res = _job()
            self._set_preview_result(res)
            return self._effective_result

        self._start_worker(
            "preview",
            _job,
            "Scanning Cutie masks and pose instances for auto-correction & audit…",
        )
        return None

    def run_apply(
        self, *, synchronous: bool = False, confirm: bool = True
    ) -> Optional[CutiePoseIDCorrectionResult]:
        mask_src = self.mask_src_edit.text().strip()
        if not mask_src or self._base_result is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Preview Required",
                "Run 'Preview & Audit (Dry-Run)' first so you can review the auto-corrections.",
            )
            return None
        eff = self._effective_result or self._base_result
        pending_cnt = eff.audit_decisions_needed
        out_path = self.output_edit.text().strip() or None

        if confirm:
            dest_desc = out_path or eff.pose_source
            warn_pending = (
                f"\nNote: {pending_cnt} needs-review span(s) are still pending and will use Cutie auto-correction."
                if pending_cnt > 0
                else "\nAll needs-review spans have been audited."
            )
            reply = QtWidgets.QMessageBox.question(
                self,
                "Apply Cutie Pose ID Corrections",
                (
                    f"Write corrected pose IDs to:\n{dest_desc}\n\n"
                    f"Reassigned pose instances: {eff.pose_instances_reassigned}\n"
                    f"Human audit decisions recorded: {len(self._decisions)}"
                    f"{warn_pending}\n\nProceed?"
                ),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return None

        pose_src = self.pose_src_edit.text().strip() or None
        cfg = self.build_config()
        ps = self._owner_pose_schema()
        decisions_list = list(self._decisions.values())
        if out_path:
            out_p = Path(out_path).expanduser().resolve()
            report_dir = out_p.parent if out_p.suffix else out_p
        else:
            src_p = Path(eff.pose_source).expanduser().resolve()
            report_dir = src_p if src_p.is_dir() else src_p.parent
        report_target = report_dir / "cutie_pose_id_audit_report.json"

        def _job() -> CutiePoseIDCorrectionResult:
            from annolid.services.track_analytics import run_cutie_pose_id_correction

            return run_cutie_pose_id_correction(
                mask_src,
                pose_src,
                pose_schema=ps,
                config=cfg,
                decisions=decisions_list or None,
                apply_changes=True,
                output_path=out_path,
                report_path=report_target,
            )

        if synchronous:
            res = _job()
            self._on_apply_completed(res, show_message=False)
            return res

        self._start_worker(
            "apply",
            _job,
            "Applying Cutie mask-guided pose ID corrections & human audit decisions…",
        )
        return None

    # ------------------------------------------------------------------
    # Result Rendering & Live In-Memory Decision Composition
    # ------------------------------------------------------------------
    @property
    def base_result(self) -> Optional[CutiePoseIDCorrectionResult]:
        return self._base_result

    @property
    def effective_result(self) -> Optional[CutiePoseIDCorrectionResult]:
        return self._effective_result

    @property
    def decisions(self) -> Dict[str, AuditDecision]:
        return dict(self._decisions)

    def _set_preview_result(self, result: CutiePoseIDCorrectionResult) -> None:
        self._base_result = result
        valid_ids = {sp.span_id for sp in result.audit_spans}
        self._decisions = {
            sid: dec for sid, dec in self._decisions.items() if sid in valid_ids
        }
        self._preview_cache.clear()
        self._recompute_live_result()
        self.apply_btn.setEnabled(True)
        self.save_decisions_btn.setEnabled(True)
        self.export_report_btn.setEnabled(True)
        if self.spans_table.rowCount() > 0:
            self.spans_table.selectRow(0)
        else:
            self._refresh_preview_canvas()

    def _on_apply_completed(
        self, result: CutiePoseIDCorrectionResult, *, show_message: bool = True
    ) -> None:
        self._effective_result = result
        self._update_summary_banner()
        self.correctionApplied.emit(result)
        if show_message:
            QtWidgets.QMessageBox.information(
                self,
                "Corrections Applied",
                (
                    f"Cutie mask-guided pose ID correction complete.\n\n"
                    f"Updated files: {result.updated_files}\n"
                    f"Updated keypoint shapes: {result.updated_shapes}\n"
                    f"Output: {result.output_path}\n"
                    f"Audit report: {result.report_path}"
                ),
            )

    def _recompute_live_result(self) -> None:
        if self._base_result is None:
            return
        if self._decisions:
            self._effective_result = recompute_result_with_decisions(
                self._base_result, list(self._decisions.values())
            )
        else:
            self._effective_result = self._base_result
        self._update_summary_banner()
        self._render_spans_table()
        self._refresh_preview_canvas()

    def _span_has_rescue_collision(self, span: AuditSpan) -> bool:
        eff = self._effective_result
        if eff is None:
            return False
        return any(
            "chimera_rescue_collision" in r.issues
            for r in eff.frame_records
            if span.frame_start <= r.frame_number <= span.frame_end
        )

    def _update_summary_banner(self) -> None:
        res = self._effective_result
        if res is None:
            return
        total_review_spans = len(res.needs_review_spans)
        decided_review = max(0, total_review_spans - int(res.audit_decisions_needed))
        self.decisions_counter_label.setText(
            f"{decided_review} / {total_review_spans} review spans decided"
        )
        chimera_part = (
            f" · Rescued: {res.chimera_keypoints_rescued} chimera kp(s)"
            if res.chimera_keypoints_rescued > 0
            else ""
        )
        warn_part = f" | Note: {'; '.join(res.warnings)}" if res.warnings else ""
        self.summary_label.setText(
            f"Auto-handled: {res.auto_handled_pct:.1f}% "
            f"({res.auto_verified_frames} verified + {res.auto_corrected_frames} auto-corrected / "
            f"{res.frames_aligned} aligned frames) · "
            f"Review burden: {res.review_burden_pct:.1f}% "
            f"({res.needs_review_frames}f → {res.audit_decisions_needed} pending span(s), "
            f"{res.review_compression_ratio:.1f}x compression) · "
            f"Reassigned: {res.pose_instances_reassigned} pose(s) across "
            f"{res.id_switch_bouts_corrected} switch bout(s){chimera_part}{warn_part}"
        )
        apply_status_label_style(
            self.summary_label,
            "passed" if res.audit_decisions_needed == 0 else "warning",
        )

    def _decision_badge(self, span: AuditSpan) -> Tuple[str, str]:
        dec = self._decisions.get(span.span_id)
        if dec is None:
            if span.kind == "auto_corrected_switch":
                return "Auto (spot-check)", "info"
            return "Pending", "warning"
        if dec.action == "approve":
            return "Approved", "passed"
        if dec.action == "revert":
            return "Reverted", "info"
        if dec.action == "swap":
            suffix = " (fwd)" if dec.propagate_forward else ""
            pair_txt = (
                f"{dec.swap_pair[0]}<->{dec.swap_pair[1]}" if dec.swap_pair else ""
            )
            return f"Swapped{suffix} {pair_txt}".strip(), "passed"
        if dec.action == "override":
            return "Overridden", "passed"
        if dec.action == "rescue_chimera":
            if self._span_has_rescue_collision(span):
                return "Rescue (collision)", "warning"
            return "Chimera Rescued", "passed"
        return "Deferred", "warning"

    def _render_spans_table(self) -> None:
        res = self._base_result
        if res is None:
            self.spans_table.setRowCount(0)
            self._visible_spans = []
            self._update_triage_buttons()
            return

        selected_span = self._selected_span()
        selected_id = selected_span.span_id if selected_span is not None else None

        filter_mode = str(self.filter_combo.currentData() or "needs_review")
        query = self.search_edit.text().strip().lower()

        visible: List[AuditSpan] = []
        for sp in res.audit_spans:
            dec = self._decisions.get(sp.span_id)
            if filter_mode == "needs_review" and sp.kind != "needs_review":
                continue
            if filter_mode == "pending":
                if sp.kind != "needs_review":
                    continue
                if dec is not None and dec.action != "skip":
                    if not (
                        dec.action == "rescue_chimera"
                        and self._span_has_rescue_collision(sp)
                    ):
                        continue
            if query:
                hay = " ".join(
                    [
                        sp.span_id,
                        str(sp.frame_start),
                        str(sp.frame_end),
                        str(sp.key_frame),
                        sp.primary_issue,
                        " ".join(sp.issue_codes),
                        " ".join(sp.affected_mask_ids),
                        " ".join(sp.observed_pose_ids),
                        sp.summary,
                    ]
                ).lower()
                if query not in hay:
                    continue
            visible.append(sp)

        self._visible_spans = visible
        was_sorting = self.spans_table.isSortingEnabled()
        self.spans_table.setSortingEnabled(False)
        self.spans_table.setRowCount(len(visible))

        restore_row = -1
        for row_idx, sp in enumerate(visible):
            if selected_id is not None and sp.span_id == selected_id:
                restore_row = row_idx
            badge_txt, badge_sev = self._decision_badge(sp)
            map_txt = ", ".join(
                f"{k}->{v}" for k, v in sorted(sp.proposed_mapping.items())
            )
            cells: Tuple[Tuple[str, Any, Optional[str]], ...] = (
                (badge_txt, badge_txt.lower(), badge_sev),
                (str(sp.rank), float(sp.rank), None),
                (
                    f"{sp.frame_start}–{sp.frame_end} ({sp.frame_count}f)",
                    float(sp.frame_start),
                    None,
                ),
                (str(sp.key_frame), float(sp.key_frame), None),
                (
                    sp.severity.upper(),
                    infer_sort_key(sp.severity, is_severity=True),
                    sp.severity,
                ),
                (sp.primary_issue, sp.primary_issue, None),
                (map_txt or "—", map_txt.lower(), None),
                (f"{sp.min_margin:.2f}", float(sp.min_margin), None),
                (f"{sp.min_containment * 100.0:.0f}%", float(sp.min_containment), None),
                (sp.summary, sp.summary.lower(), None),
            )
            for col_idx, (txt, skey, sev_style) in enumerate(cells):
                item = SortableTableWidgetItem(txt, sort_key=skey)
                if col_idx == 0:
                    item.setData(QtCore.Qt.UserRole, sp.span_id)
                    item.setData(QtCore.Qt.UserRole + 1, sp)
                if sev_style is not None:
                    apply_severity_style(item, sev_style, widget=self.spans_table)
                self.spans_table.setItem(row_idx, col_idx, item)

        self.spans_table.resizeColumnsToContents()
        self.spans_table.setSortingEnabled(was_sorting)
        if restore_row >= 0:
            self.spans_table.selectRow(restore_row)
        self._update_triage_buttons()

    def _span_for_row(self, row: int) -> Optional[AuditSpan]:
        if row < 0 or row >= self.spans_table.rowCount():
            return None
        item = self.spans_table.item(row, 0)
        if item is not None:
            sp = item.data(QtCore.Qt.UserRole + 1)
            if isinstance(sp, AuditSpan):
                return sp
        return None

    def _selected_span(self) -> Optional[AuditSpan]:
        return self._span_for_row(self.spans_table.currentRow())

    def _span_has_chimera_or_foreign(self, span: Optional[AuditSpan]) -> bool:
        if span is None:
            return False
        if "chimera_pose" in span.issue_codes or (
            "chimera_rescue_collision" in span.issue_codes
        ):
            return True
        base = self._base_result
        if base is None:
            return False
        for rec in base.frame_records:
            if span.frame_start <= rec.frame_number <= span.frame_end:
                if any(a.foreign_keypoints for a in rec.assignments):
                    return True
        return False

    def _update_triage_buttons(self) -> None:
        has_rows = self.spans_table.rowCount() > 0
        sel_span = self._selected_span()
        has_sel = sel_span is not None
        has_pending = bool(
            self._effective_result is not None
            and self._effective_result.audit_decisions_needed > 0
        )
        for btn in (
            self.approve_btn,
            self.swap_btn,
            self.revert_btn,
            self.override_btn,
            self.skip_btn,
        ):
            btn.setEnabled(has_sel)
        self.rescue_chimera_btn.setEnabled(self._span_has_chimera_or_foreign(sel_span))
        self.prev_span_btn.setEnabled(has_rows)
        self.next_pending_btn.setEnabled(has_rows)
        self.approve_all_btn.setEnabled(has_pending)
        self.send_queue_btn.setEnabled(has_pending or has_rows)

    # ------------------------------------------------------------------
    # Live Before / After Frame Overlay Preview
    # ------------------------------------------------------------------
    def _on_span_selection_changed(self) -> None:
        sp = self._selected_span()
        self._update_triage_buttons()
        if sp is None:
            self._current_preview_frame = None
            self.orig_preview_canvas.set_preview(None)
            self.corr_preview_canvas.set_preview(None)
            for btn in (
                self.frame_prev_btn,
                self.frame_key_btn,
                self.frame_next_btn,
                self.jump_canvas_btn,
            ):
                btn.setEnabled(False)
            return
        self._current_preview_frame = int(sp.key_frame)
        for btn in (
            self.frame_prev_btn,
            self.frame_key_btn,
            self.frame_next_btn,
            self.jump_canvas_btn,
        ):
            btn.setEnabled(True)
        self._refresh_preview_canvas()

    def _step_preview_frame(self, delta: int) -> None:
        sp = self._selected_span()
        if sp is None or self._current_preview_frame is None:
            return
        nxt = max(
            int(sp.frame_start),
            min(int(sp.frame_end), self._current_preview_frame + int(delta)),
        )
        self._current_preview_frame = nxt
        self._refresh_preview_canvas()

    def _jump_preview_to_key_frame(self) -> None:
        sp = self._selected_span()
        if sp is None:
            return
        self._current_preview_frame = int(sp.key_frame)
        self._refresh_preview_canvas()

    def _emit_jump_preview_frame(self) -> None:
        if self._current_preview_frame is not None:
            self.jumpToFrameRequested.emit(max(0, int(self._current_preview_frame)))

    def _on_span_double_clicked(self, row: int, _col: int) -> None:
        sp = self._span_for_row(row)
        if sp is not None:
            self.jumpToFrameRequested.emit(max(0, int(sp.key_frame)))

    def _load_video_backdrop(self, frame_number: int) -> Optional[QtGui.QImage]:
        if not self.video_backdrop_cb.isChecked():
            return None
        vpath = self._owner_video_path()
        if not vpath:
            return None
        try:
            import cv2
            import numpy as np

            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                return None
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_number)))
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    return None
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                h, w = rgb.shape[:2]
                return QtGui.QImage(
                    rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888
                ).copy()
            finally:
                cap.release()
        except Exception:
            return None

    def _refresh_preview_canvas(self) -> None:
        eff = self._effective_result
        sp = self._selected_span()
        if eff is None or sp is None or self._current_preview_frame is None:
            self.orig_preview_canvas.set_preview(None)
            self.corr_preview_canvas.set_preview(None)
            return

        fnum = int(self._current_preview_frame)
        f_rec: Optional[FrameCorrectionRecord] = next(
            (r for r in eff.frame_records if r.frame_number == fnum), None
        )
        mapping_sig = (
            ",".join(
                f"{a.pose_index}:{a.assigned_mask_id}:"
                + ";".join(
                    f"{k}={v}" for k, v in sorted(a.keypoint_reassignments.items())
                )
                for a in (f_rec.assignments if f_rec is not None else ())
            )
            if f_rec is not None
            else ""
        )
        cache_key = (fnum, mapping_sig)
        preview = self._preview_cache.get(cache_key)
        if preview is None:
            try:
                preview = load_frame_overlay_preview(
                    eff.mask_source,
                    None if eff.co_located else eff.pose_source,
                    fnum,
                    frame_record=f_rec,
                    pose_schema=self._owner_pose_schema(),
                )
            except Exception as exc:
                self.preview_info_label.setText(
                    f"Preview unavailable for frame {fnum}: {exc}"
                )
                return
            self._preview_cache[cache_key] = preview
            while len(self._preview_cache) > self._MAX_PREVIEW_CACHE:
                self._preview_cache.popitem(last=False)

        backdrop = self._load_video_backdrop(fnum)
        self.orig_preview_canvas.set_preview(
            preview, backdrop_image=backdrop, canonical_ids=eff.canonical_mask_ids
        )
        self.corr_preview_canvas.set_preview(
            preview, backdrop_image=backdrop, canonical_ids=eff.canonical_mask_ids
        )

        map_txt = (
            ", ".join(f"{k}->{v}" for k, v in sorted(f_rec.mapping.items()))
            if f_rec is not None and f_rec.mapping
            else "none"
        )
        issues_txt = (
            ", ".join(f_rec.issues) if f_rec is not None and f_rec.issues else "clean"
        )
        rescued_kps = (
            ", ".join(
                f"{kp}->{mid}"
                for a in f_rec.assignments
                for kp, mid in sorted(a.keypoint_reassignments.items())
            )
            if f_rec is not None
            else ""
        )
        rescue_part = f" | Rescued kps: {rescued_kps}" if rescued_kps else ""
        self.preview_info_label.setText(
            f"Frame {fnum} (span {sp.frame_start}–{sp.frame_end}, key={sp.key_frame}) | "
            f"Effective map: {map_txt}{rescue_part} | Issues: {issues_txt}"
        )

    # ------------------------------------------------------------------
    # Rapid Span Triage Decisions
    # ------------------------------------------------------------------
    def _record_decision(
        self, decision: AuditDecision, *, auto_advance: bool = True
    ) -> None:
        validated = decision.validated()
        self._decisions[validated.span_id] = validated
        self._recompute_live_result()
        if auto_advance:
            self.jump_next_pending()

    def approve_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None:
            return
        self._record_decision(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="approve",
            )
        )

    def revert_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None:
            return
        self._record_decision(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="revert",
            )
        )

    def swap_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None:
            return
        pair_candidates = list(
            dict.fromkeys(
                list(sp.proposed_mapping.values())
                + list(sp.affected_mask_ids)
                + list(sp.observed_pose_ids)
            )
        )
        if len(pair_candidates) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Swap Unavailable",
                "Swap IDs requires at least two distinct animal IDs on the selected span. "
                "Use Override… for custom single-animal reassignment.",
            )
            return
        pair = (pair_candidates[0], pair_candidates[1])
        self._record_decision(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="swap",
                swap_pair=pair,
                propagate_forward=bool(self.propagate_swap_cb.isChecked()),
            )
        )

    def override_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None or self._base_result is None:
            return
        existing = self._decisions.get(sp.span_id)
        dlg = _OverrideMappingDialog(
            sp,
            self._base_result.canonical_mask_ids,
            existing_override=(existing.override_mapping if existing else None),
            parent=self,
        )
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            custom_map = dlg.mapping()
            if custom_map:
                self._record_decision(
                    AuditDecision(
                        span_id=sp.span_id,
                        frame_start=sp.frame_start,
                        frame_end=sp.frame_end,
                        action="override",
                        override_mapping=custom_map,
                    )
                )

    def rescue_chimera_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None or not self._span_has_chimera_or_foreign(sp):
            return
        self._record_decision(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="rescue_chimera",
            ),
            auto_advance=False,
        )
        eff = self._effective_result
        if eff is not None:
            has_collision = any(
                "chimera_rescue_collision" in r.issues
                for r in eff.frame_records
                if sp.frame_start <= r.frame_number <= sp.frame_end
            )
            if not has_collision:
                self.jump_next_pending()

    def skip_selected_span(self) -> None:
        sp = self._selected_span()
        if sp is None:
            return
        self._record_decision(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="skip",
            )
        )

    def approve_all_pending(self) -> None:
        if self._base_result is None:
            return
        changed = False
        for sp in self._base_result.needs_review_spans:
            if sp.span_id not in self._decisions:
                self._decisions[sp.span_id] = AuditDecision(
                    span_id=sp.span_id,
                    frame_start=sp.frame_start,
                    frame_end=sp.frame_end,
                    action="approve",
                ).validated()
                changed = True
        if changed:
            self._recompute_live_result()

    def _step_span(self, delta: int) -> None:
        count = self.spans_table.rowCount()
        if count <= 0:
            return
        cur = self.spans_table.currentRow()
        nxt = (cur + delta) % count if cur >= 0 else 0
        self.spans_table.selectRow(nxt)

    def jump_next_pending(self) -> None:
        count = self.spans_table.rowCount()
        if count <= 0:
            return
        start = max(0, self.spans_table.currentRow() + 1)
        for offset in range(count):
            row = (start + offset) % count
            sp = self._span_for_row(row)
            if sp is None:
                continue
            dec = self._decisions.get(sp.span_id)
            if sp.kind == "needs_review" and (dec is None or dec.action == "skip"):
                self.spans_table.selectRow(row)
                return

    def send_pending_to_queue(self) -> None:
        if self._base_result is None:
            return
        targets = [
            sp
            for sp in self._base_result.needs_review_spans
            if (
                sp.span_id not in self._decisions
                or self._decisions[sp.span_id].action == "skip"
            )
        ]
        if not targets:
            targets = list(self._visible_spans)
        if not targets:
            return
        ordered_frames: List[int] = []
        reasons: Dict[int, str] = {}
        seen: set[int] = set()
        for sp in targets:
            kf = int(sp.key_frame)
            if kf not in seen:
                seen.add(kf)
                ordered_frames.append(kf)
            reasons[kf] = f"[Cutie Pose Audit] {sp.primary_issue}: {sp.summary}"
        video_path = self._owner_video_path() or ""
        self.queueFramesRequested.emit(ordered_frames, video_path, reasons)
        self.preview_info_label.setText(
            f"Queued {len(ordered_frames)} audit key frame(s) in Frame Selection Queue."
        )

    # ------------------------------------------------------------------
    # Save / Load Decisions & Export Report
    # ------------------------------------------------------------------
    def _save_decisions_dialog(self) -> None:
        if self._base_result is None:
            return
        default_dir = (
            Path(self._base_result.pose_source)
            if Path(self._base_result.pose_source).is_dir()
            else Path(self._base_result.pose_source).parent
        )
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Cutie Pose ID Audit Decisions",
            str(default_dir / "cutie_pose_id_audit_state.json"),
            "JSON Files (*.json)",
        )
        if not chosen:
            return
        try:
            save_audit_decisions(
                list(self._decisions.values()),
                chosen,
                mask_source=self._base_result.mask_source,
                pose_source=self._base_result.pose_source,
            )
            self.preview_info_label.setText(
                f"Saved {len(self._decisions)} audit decision(s) to {chosen}"
            )
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Save Failed", f"Could not save audit decisions:\n{exc}"
            )

    def _load_decisions_dialog(self) -> None:
        start_dir = self.mask_src_edit.text().strip() or str(Path.cwd())
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Cutie Pose ID Audit Decisions",
            start_dir,
            "JSON Files (*.json)",
        )
        if not chosen:
            return
        try:
            loaded = load_audit_decisions(chosen)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Load Failed", f"Could not load audit decisions:\n{exc}"
            )
            return
        for dec in loaded:
            self._decisions[dec.span_id] = dec
        if self._base_result is not None:
            self._recompute_live_result()
        self.preview_info_label.setText(
            f"Loaded {len(loaded)} audit decision(s) from {chosen}"
        )

    def _export_report_dialog(self) -> None:
        eff = self._effective_result
        if eff is None:
            return
        base_dir = (
            str(Path(eff.pose_source))
            if Path(eff.pose_source).is_dir()
            else str(Path(eff.pose_source).parent)
        )
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Cutie Pose ID Audit Report", base_dir
        )
        if not out_dir:
            return
        try:
            artifacts = write_cutie_pose_audit_report(eff, out_dir)
            self.preview_info_label.setText(
                f"Audit report exported to {artifacts['json']} and {artifacts['csv']}"
            )
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Failed", f"Could not export audit report:\n{exc}"
            )

    def shutdown_workers(self, timeout_ms: int = 3000) -> None:
        worker = self._active_worker
        self._active_worker = None
        if worker is None:
            return
        for sig, slot in (
            (worker.finishedResult, self._on_worker_finished),
            (worker.failed, self._on_worker_failed),
            (worker.finished, self._on_worker_cleanup),
        ):
            with contextlib.suppress(Exception):
                sig.disconnect(slot)
        if worker.isRunning() and not worker.wait(timeout_ms):
            worker.setParent(None)
            _RETIRING_AUDIT_WORKERS.append(worker)

            def _drop(w: QtCore.QThread = worker) -> None:
                with contextlib.suppress(ValueError):
                    _RETIRING_AUDIT_WORKERS.remove(w)
                with contextlib.suppress(Exception):
                    w.deleteLater()

            with contextlib.suppress(Exception):
                worker.finished.connect(_drop)


class CutiePoseIDAuditDialog(QtWidgets.QDialog):
    """Non-modal top-level dialog wrapping ``CutiePoseIDAuditWidget``."""

    jumpToFrameRequested = QtCore.Signal(int)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    correctionApplied = QtCore.Signal(object)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_mask_source: Optional[str | Path] = None,
        initial_pose_source: Optional[str | Path] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cutie Mask -> Pose ID Auto-Correction & Audit")
        self.resize(1060, 760)
        self.setModal(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.audit_widget = CutiePoseIDAuditWidget(
            owner_window=owner_window,
            initial_mask_source=initial_mask_source,
            initial_pose_source=initial_pose_source,
            parent=self,
        )
        self.audit_widget.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        self.audit_widget.queueFramesRequested.connect(self.queueFramesRequested.emit)
        self.audit_widget.correctionApplied.connect(self.correctionApplied.emit)
        layout.addWidget(self.audit_widget)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.audit_widget.shutdown_workers()
        super().closeEvent(event)
