"""Interactive GUI dialog for comparing two dual-storage annotation/tracking runs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.infrastructure import atomic_write_json
from annolid.services.annotation_ops import (
    AnnotationDiffReport,
    diff_annotation_runs,
    load_run_frame_shapes,
    write_diff_report_html,
    write_diff_review_csv,
)
from annolid.utils.logger import logger

__all__ = ["AnnotationDiffDialog"]


def _fmt_metric(value: Optional[float], *, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


class AnnotationDiffDialog(QtWidgets.QDialog):
    """Compare two annotation/tracking runs and jump directly to top divergent frames."""

    frame_jump_requested = QtCore.Signal(int)
    diff_ghost_requested = QtCore.Signal(int, list)
    diff_ghost_cleared = QtCore.Signal()
    adopt_run_b_requested = QtCore.Signal(int, list, str)

    def __init__(
        self,
        *,
        initial_run_a: Optional[str | Path] = None,
        initial_run_b: Optional[str | Path] = None,
        task_manager: Optional[BackgroundTaskManager] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Annotation Runs (Diff)")
        self.resize(900, 600)

        self._owns_manager = task_manager is None
        self._task_manager = task_manager or BackgroundTaskManager(self)
        self._manager_shutdown = False
        self._active_task_id: Optional[str] = None
        self._last_report: Optional[AnnotationDiffReport] = None
        self._ghost_shape_cache: dict[tuple[str, int, tuple[str, ...]], list[dict]] = {}
        self._closed = False

        layout = QtWidgets.QVBoxLayout(self)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("Run A (Baseline):", self), 0, 0)
        self.run_a_edit = QtWidgets.QLineEdit(
            str(initial_run_a) if initial_run_a else "", self
        )
        self.run_a_edit.setPlaceholderText(
            "Baseline results directory or *_annotations.ndjson store"
        )
        form.addWidget(self.run_a_edit, 0, 1)
        self.browse_a_dir_btn = QtWidgets.QPushButton("Folder…", self)
        self.browse_a_dir_btn.clicked.connect(
            lambda _checked=False: self._browse_dir(self.run_a_edit)
        )
        form.addWidget(self.browse_a_dir_btn, 0, 2)
        self.browse_a_file_btn = QtWidgets.QPushButton("NDJSON…", self)
        self.browse_a_file_btn.clicked.connect(
            lambda _checked=False: self._browse_store(self.run_a_edit)
        )
        form.addWidget(self.browse_a_file_btn, 0, 3)

        form.addWidget(QtWidgets.QLabel("Run B (Candidate):", self), 1, 0)
        self.run_b_edit = QtWidgets.QLineEdit(
            str(initial_run_b) if initial_run_b else "", self
        )
        self.run_b_edit.setPlaceholderText(
            "Candidate results directory or *_annotations.ndjson store"
        )
        form.addWidget(self.run_b_edit, 1, 1)
        self.browse_b_dir_btn = QtWidgets.QPushButton("Folder…", self)
        self.browse_b_dir_btn.clicked.connect(
            lambda _checked=False: self._browse_dir(self.run_b_edit)
        )
        form.addWidget(self.browse_b_dir_btn, 1, 2)
        self.browse_b_file_btn = QtWidgets.QPushButton("NDJSON…", self)
        self.browse_b_file_btn.clicked.connect(
            lambda _checked=False: self._browse_store(self.run_b_edit)
        )
        form.addWidget(self.browse_b_file_btn, 1, 3)
        layout.addLayout(form)

        opts_row = QtWidgets.QHBoxLayout()
        opts_row.addWidget(QtWidgets.QLabel("IoU threshold:", self))
        self.iou_spin = QtWidgets.QDoubleSpinBox(self)
        self.iou_spin.setRange(0.0, 1.0)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.50)
        opts_row.addWidget(self.iou_spin)

        opts_row.addWidget(QtWidgets.QLabel("KP sigma (px):", self))
        self.sigma_spin = QtWidgets.QDoubleSpinBox(self)
        self.sigma_spin.setRange(0.5, 500.0)
        self.sigma_spin.setSingleStep(1.0)
        self.sigma_spin.setValue(10.0)
        opts_row.addWidget(self.sigma_spin)

        opts_row.addWidget(QtWidgets.QLabel("Top-K:", self))
        self.top_k_spin = QtWidgets.QSpinBox(self)
        self.top_k_spin.setRange(1, 500)
        self.top_k_spin.setValue(25)
        opts_row.addWidget(self.top_k_spin)

        opts_row.addWidget(QtWidgets.QLabel("Labels:", self))
        self.labels_edit = QtWidgets.QLineEdit(self)
        self.labels_edit.setPlaceholderText("Optional comma-separated filter")
        opts_row.addWidget(self.labels_edit, 1)

        self.bbox_only_checkbox = QtWidgets.QCheckBox("BBox only", self)
        self.bbox_only_checkbox.setChecked(False)
        opts_row.addWidget(self.bbox_only_checkbox)

        self.ghost_overlay_checkbox = QtWidgets.QCheckBox(
            "Show Run B ghost overlay", self
        )
        self.ghost_overlay_checkbox.setChecked(True)
        self.ghost_overlay_checkbox.toggled.connect(self._on_ghost_overlay_toggled)
        opts_row.addWidget(self.ghost_overlay_checkbox)
        layout.addLayout(opts_row)

        actions_row = QtWidgets.QHBoxLayout()
        self.compare_btn = QtWidgets.QPushButton("Compare Runs", self)
        self.compare_btn.clicked.connect(lambda _checked=False: self.start_diff())
        actions_row.addWidget(self.compare_btn)

        self.cancel_btn = QtWidgets.QPushButton("Cancel", self)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active)
        actions_row.addWidget(self.cancel_btn)

        self.jump_btn = QtWidgets.QPushButton("Jump to Selected Frame", self)
        self.jump_btn.setEnabled(False)
        self.jump_btn.clicked.connect(self._jump_to_selected_frame)
        actions_row.addWidget(self.jump_btn)

        self.prev_divergent_btn = QtWidgets.QPushButton("◀ Prev", self)
        self.prev_divergent_btn.setToolTip(
            "Jump to previous divergent frame (Alt+Left)"
        )
        self.prev_divergent_btn.setEnabled(False)
        self.prev_divergent_btn.clicked.connect(
            lambda _checked=False: self.step_divergent_frame(-1)
        )
        actions_row.addWidget(self.prev_divergent_btn)

        self.next_divergent_btn = QtWidgets.QPushButton("Next ▶", self)
        self.next_divergent_btn.setToolTip("Jump to next divergent frame (Alt+Right)")
        self.next_divergent_btn.setEnabled(False)
        self.next_divergent_btn.clicked.connect(
            lambda _checked=False: self.step_divergent_frame(1)
        )
        actions_row.addWidget(self.next_divergent_btn)

        self.clear_ghost_btn = QtWidgets.QPushButton("Clear Ghost Overlay", self)
        self.clear_ghost_btn.clicked.connect(self._clear_ghost_overlay)
        actions_row.addWidget(self.clear_ghost_btn)
        actions_row.addStretch(1)
        layout.addLayout(actions_row)

        resolve_row = QtWidgets.QHBoxLayout()
        resolve_row.addWidget(QtWidgets.QLabel("Adopt mode:", self))
        self.adopt_mode_combo = QtWidgets.QComboBox(self)
        self.adopt_mode_combo.addItem(
            "Replace matching labels", "replace_matching_labels"
        )
        self.adopt_mode_combo.addItem("Replace all frame shapes", "replace_all")
        resolve_row.addWidget(self.adopt_mode_combo)

        self.adopt_btn = QtWidgets.QPushButton("Adopt Run B on Frame", self)
        self.adopt_btn.setEnabled(False)
        self.adopt_btn.setToolTip(
            "Copy Run B shapes for the selected frame onto the main canvas (Undoable with Ctrl+Z)."
        )
        self.adopt_btn.clicked.connect(self._adopt_selected_frame_run_b)
        resolve_row.addWidget(self.adopt_btn)

        self.export_csv_btn = QtWidgets.QPushButton("Export Review CSV…", self)
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self._export_review_csv)
        resolve_row.addWidget(self.export_csv_btn)

        self.export_html_btn = QtWidgets.QPushButton("Export HTML…", self)
        self.export_html_btn.setEnabled(False)
        self.export_html_btn.clicked.connect(self._export_html)
        resolve_row.addWidget(self.export_html_btn)

        self.export_json_btn = QtWidgets.QPushButton("Export JSON…", self)
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self._export_json)
        resolve_row.addWidget(self.export_json_btn)
        resolve_row.addStretch(1)
        layout.addLayout(resolve_row)

        self._prev_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Alt+Left"), self)
        self._prev_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._prev_shortcut.activated.connect(lambda: self.step_divergent_frame(-1))

        self._next_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Alt+Right"), self)
        self._next_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._next_shortcut.activated.connect(lambda: self.step_divergent_frame(1))

        self.summary_label = QtWidgets.QLabel("Ready to compare two runs.", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.tabs = QtWidgets.QTabWidget(self)
        self.frames_table = QtWidgets.QTableWidget(0, 9, self)
        self.frames_table.setHorizontalHeaderLabels(
            [
                "Frame",
                "Status",
                "Divergence",
                "Shapes A/B",
                "BBox IoU",
                "Mask IoU",
                "KP Dist (px)",
                "Missing Labels",
                "Extra Labels",
            ]
        )
        self.frames_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.frames_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.frames_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.frames_table.verticalHeader().setVisible(False)
        self.frames_table.horizontalHeader().setStretchLastSection(True)
        self.frames_table.itemSelectionChanged.connect(self._update_jump_button_state)
        self.frames_table.cellDoubleClicked.connect(self._on_frame_row_activated)
        self.tabs.addTab(self.frames_table, "Top Divergent Frames")

        self.labels_table = QtWidgets.QTableWidget(0, 8, self)
        self.labels_table.setHorizontalHeaderLabels(
            [
                "Label",
                "Frames A/B",
                "Matched",
                "Unmatched A/B",
                "BBox IoU",
                "Mask IoU",
                "KP Dist (px)",
                "KP OKS",
            ]
        )
        self.labels_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.labels_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.labels_table.verticalHeader().setVisible(False)
        self.labels_table.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.labels_table, "Per-Label Agreement")
        layout.addWidget(self.tabs, 1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def last_report(self) -> Optional[AnnotationDiffReport]:
        return self._last_report

    def _browse_dir(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Annotation Results Folder", start_dir
        )
        if selected:
            target_edit.setText(selected)

    def _browse_store(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Annotation NDJSON Store",
            start_dir,
            "Annotation Stores (*_annotations.ndjson *.ndjson);;All Files (*)",
        )
        if selected:
            target_edit.setText(selected)

    def _set_running_state(self, running: bool) -> None:
        try:
            self.compare_btn.setEnabled(not running)
            self.browse_a_dir_btn.setEnabled(not running)
            self.browse_a_file_btn.setEnabled(not running)
            self.browse_b_dir_btn.setEnabled(not running)
            self.browse_b_file_btn.setEnabled(not running)
            self.cancel_btn.setEnabled(running)
        except RuntimeError:
            logger.debug(
                "Ignored AnnotationDiffDialog button update after teardown.",
                exc_info=True,
            )

    def _cancel_active(self) -> None:
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)

    def start_diff(self) -> Optional[str]:
        run_a = self.run_a_edit.text().strip()
        run_b = self.run_b_edit.text().strip()
        if not run_a or not run_b:
            self.summary_label.setText(
                "Please provide both Run A (Baseline) and Run B (Candidate) paths."
            )
            return None

        iou_threshold = float(self.iou_spin.value())
        sigma_px = float(self.sigma_spin.value())
        top_k = int(self.top_k_spin.value())
        raw_labels = self.labels_edit.text().strip()
        labels = (
            [tok.strip() for tok in raw_labels.split(",") if tok.strip()]
            if raw_labels
            else None
        )
        compute_mask_iou = not self.bbox_only_checkbox.isChecked()

        self._ghost_shape_cache.clear()
        self._set_running_state(True)
        self.summary_label.setText("Comparing annotation runs...")

        def _worker(cancel_event, report_progress) -> AnnotationDiffReport:
            return diff_annotation_runs(
                run_a,
                run_b,
                iou_threshold=iou_threshold,
                keypoint_sigma_px=sigma_px,
                top_k=top_k,
                labels=labels,
                compute_mask_iou=compute_mask_iou,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(report: AnnotationDiffReport) -> None:
            if self._closed:
                return
            self._last_report = report
            try:
                self._populate_report(report)
            except RuntimeError:
                logger.debug("Ignored AnnotationDiffDialog result after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.summary_label.setText(f"Diff failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored AnnotationDiffDialog error after teardown.")

        def _on_finished(rec) -> None:
            rec_id = getattr(rec, "task_id", None)
            if (
                rec_id is not None
                and self._active_task_id is not None
                and rec_id != self._active_task_id
            ):
                return
            self._active_task_id = None
            if self._closed:
                return
            if getattr(rec, "status", None) == "cancelled":
                try:
                    self.summary_label.setText("Diff cancelled.")
                except RuntimeError:
                    logger.debug(
                        "Ignored AnnotationDiffDialog cancel status after teardown."
                    )
            self._set_running_state(False)

        if self._owns_manager and self._manager_shutdown:
            self._task_manager = BackgroundTaskManager(self)
            self._manager_shutdown = False

        self._active_task_id = self._task_manager.submit(
            "Annotation Run Diff",
            _worker,
            category="diff",
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def _populate_report(self, report: AnnotationDiffReport) -> None:
        s = report.summary
        self.summary_label.setText(
            f"Frames: A={s['frames_in_a']}, B={s['frames_in_b']}, "
            f"both={s['frames_in_both']}, matched={s['matched_frames']}, "
            f"divergent={s['divergent_frames']} | "
            f"BBox IoU={_fmt_metric(s.get('mean_bbox_iou'))}, "
            f"Mask IoU={_fmt_metric(s.get('mean_mask_iou'))}, "
            f"KP Dist={_fmt_metric(s.get('mean_keypoint_distance_px'), digits=2)} px, "
            f"KP OKS={_fmt_metric(s.get('mean_keypoint_oks'))}"
        )

        self.frames_table.setRowCount(0)
        for row_data in report.top_divergent_frames:
            r = self.frames_table.rowCount()
            self.frames_table.insertRow(r)
            frame_item = QtWidgets.QTableWidgetItem(str(row_data.frame))
            frame_item.setData(QtCore.Qt.UserRole, int(row_data.frame))
            self.frames_table.setItem(r, 0, frame_item)
            self.frames_table.setItem(r, 1, QtWidgets.QTableWidgetItem(row_data.status))
            self.frames_table.setItem(
                r, 2, QtWidgets.QTableWidgetItem(f"{row_data.divergence_score:.3f}")
            )
            self.frames_table.setItem(
                r,
                3,
                QtWidgets.QTableWidgetItem(
                    f"{row_data.shapes_a} / {row_data.shapes_b}"
                ),
            )
            self.frames_table.setItem(
                r, 4, QtWidgets.QTableWidgetItem(_fmt_metric(row_data.mean_bbox_iou))
            )
            self.frames_table.setItem(
                r, 5, QtWidgets.QTableWidgetItem(_fmt_metric(row_data.mean_mask_iou))
            )
            self.frames_table.setItem(
                r,
                6,
                QtWidgets.QTableWidgetItem(
                    _fmt_metric(row_data.mean_keypoint_distance_px, digits=2)
                ),
            )
            self.frames_table.setItem(
                r, 7, QtWidgets.QTableWidgetItem(", ".join(row_data.missing_labels))
            )
            self.frames_table.setItem(
                r, 8, QtWidgets.QTableWidgetItem(", ".join(row_data.extra_labels))
            )

        self.labels_table.setRowCount(0)
        for lbl in report.per_label:
            r = self.labels_table.rowCount()
            self.labels_table.insertRow(r)
            self.labels_table.setItem(r, 0, QtWidgets.QTableWidgetItem(lbl.label))
            self.labels_table.setItem(
                r,
                1,
                QtWidgets.QTableWidgetItem(f"{lbl.frames_in_a} / {lbl.frames_in_b}"),
            )
            self.labels_table.setItem(
                r, 2, QtWidgets.QTableWidgetItem(str(lbl.matched_pairs))
            )
            self.labels_table.setItem(
                r,
                3,
                QtWidgets.QTableWidgetItem(
                    f"{lbl.unmatched_in_a} / {lbl.unmatched_in_b}"
                ),
            )
            self.labels_table.setItem(
                r, 4, QtWidgets.QTableWidgetItem(_fmt_metric(lbl.mean_bbox_iou))
            )
            self.labels_table.setItem(
                r, 5, QtWidgets.QTableWidgetItem(_fmt_metric(lbl.mean_mask_iou))
            )
            self.labels_table.setItem(
                r,
                6,
                QtWidgets.QTableWidgetItem(
                    _fmt_metric(lbl.mean_keypoint_distance_px, digits=2)
                ),
            )
            self.labels_table.setItem(
                r, 7, QtWidgets.QTableWidgetItem(_fmt_metric(lbl.mean_keypoint_oks))
            )

        self.export_csv_btn.setEnabled(True)
        self.export_html_btn.setEnabled(True)
        self.export_json_btn.setEnabled(True)
        if self.frames_table.rowCount() > 0:
            self.frames_table.selectRow(0)
        self._update_jump_button_state()

    def _selected_frame_number(self) -> Optional[int]:
        row = self.frames_table.currentRow()
        if row < 0:
            return None
        item = self.frames_table.item(row, 0)
        if item is None:
            return None
        raw = item.data(QtCore.Qt.UserRole)
        try:
            return int(raw) if raw is not None else int(item.text())
        except (TypeError, ValueError):
            return None

    def _update_jump_button_state(self) -> None:
        has_selection = self._selected_frame_number() is not None
        row_count = self.frames_table.rowCount()
        self.jump_btn.setEnabled(has_selection)
        self.adopt_btn.setEnabled(has_selection)
        self.prev_divergent_btn.setEnabled(row_count > 0)
        self.next_divergent_btn.setEnabled(row_count > 0)

    def step_divergent_frame(self, delta: int) -> Optional[int]:
        """Select and jump to the previous (-1) or next (+1) divergent frame."""
        row_count = self.frames_table.rowCount()
        if row_count <= 0:
            return None
        current = self.frames_table.currentRow()
        if current < 0:
            target_row = 0 if delta >= 0 else row_count - 1
        else:
            target_row = (current + int(delta)) % row_count
        self.frames_table.selectRow(target_row)
        frame = self._selected_frame_number()
        if frame is not None:
            self._emit_jump_with_optional_ghost(frame)
        return frame

    def _adopt_selected_frame_run_b(self) -> int:
        """Emit Run B shapes for the selected frame so the host canvas adopts them undoably."""
        frame = self._selected_frame_number()
        if frame is None:
            return 0
        shapes = self._load_ghost_shapes_for_frame(frame)
        mode = str(self.adopt_mode_combo.currentData() or "replace_matching_labels")
        if not shapes and mode != "replace_all":
            self.summary_label.setText(
                f"Run B has no matching shapes to adopt on frame {frame}."
            )
            return 0
        self.adopt_run_b_requested.emit(frame, shapes, mode)
        self.summary_label.setText(
            f"Requested adopting {len(shapes)} Run B shape(s) on frame {frame} ({mode})."
        )
        return len(shapes)

    def _load_ghost_shapes_for_frame(self, frame: int) -> list[dict]:
        run_b = self.run_b_edit.text().strip()
        if not run_b:
            return []
        raw_labels = self.labels_edit.text().strip()
        labels = (
            [tok.strip() for tok in raw_labels.split(",") if tok.strip()]
            if raw_labels
            else None
        )
        cache_key = (run_b, int(frame), tuple(labels or ()))
        if cache_key in self._ghost_shape_cache:
            return [dict(s) for s in self._ghost_shape_cache[cache_key]]
        if self._last_report is not None and str(Path(run_b).expanduser()) == str(
            self._last_report.run_b
        ):
            for row in self._last_report.top_divergent_frames:
                if int(row.frame) == int(frame) and int(row.shapes_b) == 0:
                    self._ghost_shape_cache[cache_key] = []
                    return []
        try:
            shapes = load_run_frame_shapes(run_b, frame, labels=labels)
        except Exception:
            logger.debug(
                "Failed loading Run B ghost overlay shapes for frame %s",
                frame,
                exc_info=True,
            )
            return []
        self._ghost_shape_cache[cache_key] = [dict(s) for s in shapes]
        return shapes

    def _emit_jump_with_optional_ghost(self, frame: int) -> None:
        if self.ghost_overlay_checkbox.isChecked():
            ghosts = self._load_ghost_shapes_for_frame(frame)
            self.diff_ghost_requested.emit(frame, ghosts)
        else:
            self.diff_ghost_cleared.emit()
        self.frame_jump_requested.emit(frame)

    def _on_ghost_overlay_toggled(self, _checked: bool = False) -> None:
        if not self.ghost_overlay_checkbox.isChecked():
            self.diff_ghost_cleared.emit()
            return
        frame = self._selected_frame_number()
        if frame is not None:
            ghosts = self._load_ghost_shapes_for_frame(frame)
            self.diff_ghost_requested.emit(frame, ghosts)

    def _clear_ghost_overlay(self) -> None:
        self.diff_ghost_cleared.emit()

    def _on_frame_row_activated(self, row: int, _col: int) -> None:
        item = self.frames_table.item(row, 0)
        if item is None:
            return
        raw = item.data(QtCore.Qt.UserRole)
        try:
            frame = int(raw) if raw is not None else int(item.text())
        except (TypeError, ValueError):
            return
        self._emit_jump_with_optional_ghost(frame)

    def _jump_to_selected_frame(self) -> None:
        frame = self._selected_frame_number()
        if frame is not None:
            self._emit_jump_with_optional_ghost(frame)

    def _export_review_csv(self) -> None:
        if self._last_report is None:
            return
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Divergent Frames Review CSV",
            "annotation_diff_review.csv",
            "CSV Files (*.csv)",
        )
        if not file_path:
            return
        try:
            write_diff_review_csv(self._last_report, file_path)
            self.summary_label.setText(f"Exported review CSV to {file_path}")
        except OSError as exc:
            self.summary_label.setText(f"Failed to export review CSV: {exc}")

    def _export_html(self) -> None:
        if self._last_report is None:
            return
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Annotation Diff HTML Report",
            "annotation_diff_report.html",
            "HTML Files (*.html *.htm)",
        )
        if not file_path:
            return
        try:
            write_diff_report_html(self._last_report, file_path)
            self.summary_label.setText(f"Exported diff HTML report to {file_path}")
        except OSError as exc:
            self.summary_label.setText(f"Failed to export diff HTML report: {exc}")

    def _export_json(self) -> None:
        if self._last_report is None:
            return
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Annotation Diff JSON",
            "annotation_diff_report.json",
            "JSON Files (*.json)",
        )
        if not file_path:
            return
        try:
            atomic_write_json(Path(file_path), self._last_report.to_dict())
            self.summary_label.setText(f"Exported diff JSON to {file_path}")
        except OSError as exc:
            self.summary_label.setText(f"Failed to export diff JSON: {exc}")

    def showEvent(self, event: QtCore.QEvent) -> None:
        self._closed = False
        if self._owns_manager and self._manager_shutdown:
            self._task_manager = BackgroundTaskManager(self)
            self._manager_shutdown = False
        super().showEvent(event)

    def _cleanup_on_close(self) -> None:
        self._closed = True
        self.diff_ghost_cleared.emit()
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)
            self._active_task_id = None
        if self._owns_manager and not self._manager_shutdown:
            self._task_manager.shutdown(wait_ms=1000)
            self._manager_shutdown = True

    def done(self, result: int) -> None:
        self._cleanup_on_close()
        super().done(result)

    def closeEvent(self, event: QtCore.QEvent) -> None:
        self._cleanup_on_close()
        super().closeEvent(event)
