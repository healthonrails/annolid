"""GUI dialog for dual-storage NDJSON <-> JSON sync (materialize) and multi-annotator run merge."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.services.annotation_ops import (
    MaterializeResult,
    MergeResult,
    format_materialize_result,
    format_merge_result,
    materialize_annotation_store,
    merge_annotation_runs,
)
from annolid.utils.logger import logger

__all__ = ["AnnotationStorageToolsDialog"]


class AnnotationStorageToolsDialog(QtWidgets.QDialog):
    """Non-blocking dual-storage Sync (Materialize) and Multi-Annotator Merge dialog."""

    def __init__(
        self,
        *,
        initial_path: Optional[str | Path] = None,
        initial_tab: int = 0,
        task_manager: Optional[BackgroundTaskManager] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sync & Merge Annotation Stores")
        self.resize(840, 560)

        self._owns_manager = task_manager is None
        self._task_manager = task_manager or BackgroundTaskManager(self)
        self._active_task_id: Optional[str] = None
        self._last_materialize_result: Optional[MaterializeResult] = None
        self._last_merge_result: Optional[MergeResult] = None
        self._last_output_path: Optional[str] = None
        self._closed = False

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget(self)
        self._build_materialize_tab(initial_path=initial_path)
        self._build_merge_tab(initial_path=initial_path)
        self.tabs.setCurrentIndex(max(0, min(1, int(initial_tab))))
        layout.addWidget(self.tabs, 1)

        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Ready.", self)
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)

        self.open_output_btn = QtWidgets.QPushButton("Open Output Folder", self)
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self._open_last_output)
        footer.addWidget(self.open_output_btn)

        self.cancel_btn = QtWidgets.QPushButton("Cancel", self)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active)
        footer.addWidget(self.cancel_btn)

        close_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, self)
        close_box.rejected.connect(self.reject)
        footer.addWidget(close_box)
        layout.addLayout(footer)

    @property
    def last_materialize_result(self) -> Optional[MaterializeResult]:
        return self._last_materialize_result

    @property
    def last_merge_result(self) -> Optional[MergeResult]:
        return self._last_merge_result

    def _build_materialize_tab(self, *, initial_path: Optional[str | Path]) -> None:
        tab = QtWidgets.QWidget(self)
        vbox = QtWidgets.QVBoxLayout(tab)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("Source folder / NDJSON:", tab), 0, 0)
        self.sync_source_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", tab
        )
        self.sync_source_edit.setPlaceholderText(
            "Results folder or *_annotations.ndjson store"
        )
        form.addWidget(self.sync_source_edit, 0, 1)
        self.sync_src_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.sync_src_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.sync_source_edit)
        )
        form.addWidget(self.sync_src_dir_btn, 0, 2)
        self.sync_src_file_btn = QtWidgets.QPushButton("NDJSON…", tab)
        self.sync_src_file_btn.clicked.connect(
            lambda _c=False: self._browse_store(self.sync_source_edit)
        )
        form.addWidget(self.sync_src_file_btn, 0, 3)

        form.addWidget(QtWidgets.QLabel("Output (optional):", tab), 1, 0)
        self.sync_output_edit = QtWidgets.QLineEdit("", tab)
        self.sync_output_edit.setPlaceholderText(
            "Defaults to source folder (or canonical *_annotations.ndjson)"
        )
        form.addWidget(self.sync_output_edit, 1, 1)
        self.sync_out_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.sync_out_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.sync_output_edit)
        )
        form.addWidget(self.sync_out_dir_btn, 1, 2)
        vbox.addLayout(form)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("Direction:", tab))
        self.sync_direction_combo = QtWidgets.QComboBox(tab)
        self.sync_direction_combo.addItem("NDJSON → per-frame .json", "to-json")
        self.sync_direction_combo.addItem("per-frame .json → NDJSON", "to-ndjson")
        opts.addWidget(self.sync_direction_combo)

        self.sync_overwrite_cb = QtWidgets.QCheckBox("Overwrite existing frames", tab)
        self.sync_overwrite_cb.setChecked(False)
        opts.addWidget(self.sync_overwrite_cb)

        self.sync_backup_cb = QtWidgets.QCheckBox("Create .bak backup", tab)
        self.sync_backup_cb.setChecked(True)
        opts.addWidget(self.sync_backup_cb)
        opts.addStretch(1)
        vbox.addLayout(opts)

        btns = QtWidgets.QHBoxLayout()
        self.sync_preview_btn = QtWidgets.QPushButton("Preview Sync (Dry Run)", tab)
        self.sync_preview_btn.clicked.connect(
            lambda _c=False: self.start_materialize(dry_run=True)
        )
        btns.addWidget(self.sync_preview_btn)

        self.sync_apply_btn = QtWidgets.QPushButton("Run Sync", tab)
        self.sync_apply_btn.clicked.connect(
            lambda _c=False: self.start_materialize(dry_run=False)
        )
        btns.addWidget(self.sync_apply_btn)
        btns.addStretch(1)
        vbox.addLayout(btns)

        self.sync_output_view = QtWidgets.QPlainTextEdit(tab)
        self.sync_output_view.setReadOnly(True)
        vbox.addWidget(self.sync_output_view, 1)
        self.tabs.addTab(tab, "Sync / Materialize (NDJSON ↔ JSON)")

    def _build_merge_tab(self, *, initial_path: Optional[str | Path]) -> None:
        tab = QtWidgets.QWidget(self)
        vbox = QtWidgets.QVBoxLayout(tab)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("Run A (Baseline):", tab), 0, 0)
        self.merge_a_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", tab
        )
        form.addWidget(self.merge_a_edit, 0, 1)
        self.merge_a_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.merge_a_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.merge_a_edit)
        )
        form.addWidget(self.merge_a_dir_btn, 0, 2)
        self.merge_a_file_btn = QtWidgets.QPushButton("NDJSON…", tab)
        self.merge_a_file_btn.clicked.connect(
            lambda _c=False: self._browse_store(self.merge_a_edit)
        )
        form.addWidget(self.merge_a_file_btn, 0, 3)

        form.addWidget(QtWidgets.QLabel("Run B (Candidate):", tab), 1, 0)
        self.merge_b_edit = QtWidgets.QLineEdit("", tab)
        form.addWidget(self.merge_b_edit, 1, 1)
        self.merge_b_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.merge_b_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.merge_b_edit)
        )
        form.addWidget(self.merge_b_dir_btn, 1, 2)
        self.merge_b_file_btn = QtWidgets.QPushButton("NDJSON…", tab)
        self.merge_b_file_btn.clicked.connect(
            lambda _c=False: self._browse_store(self.merge_b_edit)
        )
        form.addWidget(self.merge_b_file_btn, 1, 3)

        form.addWidget(QtWidgets.QLabel("Merged Output:", tab), 2, 0)
        self.merge_out_edit = QtWidgets.QLineEdit("", tab)
        self.merge_out_edit.setPlaceholderText(
            "Destination directory or *_annotations.ndjson path"
        )
        form.addWidget(self.merge_out_edit, 2, 1)
        self.merge_out_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.merge_out_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.merge_out_edit)
        )
        form.addWidget(self.merge_out_dir_btn, 2, 2)
        vbox.addLayout(form)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("Strategy:", tab))
        self.merge_strategy_combo = QtWidgets.QComboBox(tab)
        self.merge_strategy_combo.addItem("Prefer Run A on conflicts", "prefer-a")
        self.merge_strategy_combo.addItem("Prefer Run B on conflicts", "prefer-b")
        self.merge_strategy_combo.addItem("Union (combine unique shapes)", "union")
        opts.addWidget(self.merge_strategy_combo)

        opts.addWidget(QtWidgets.QLabel("Format:", tab))
        self.merge_format_combo = QtWidgets.QComboBox(tab)
        self.merge_format_combo.addItem("NDJSON store", "ndjson")
        self.merge_format_combo.addItem("Per-frame .json", "json")
        opts.addWidget(self.merge_format_combo)

        opts.addWidget(QtWidgets.QLabel("Labels:", tab))
        self.merge_labels_edit = QtWidgets.QLineEdit("", tab)
        self.merge_labels_edit.setPlaceholderText("Optional comma-separated filter")
        opts.addWidget(self.merge_labels_edit, 1)

        self.merge_backup_cb = QtWidgets.QCheckBox("Backup", tab)
        self.merge_backup_cb.setChecked(True)
        opts.addWidget(self.merge_backup_cb)
        vbox.addLayout(opts)

        btns = QtWidgets.QHBoxLayout()
        self.merge_preview_btn = QtWidgets.QPushButton(
            "Preview Conflicts (Dry Run)", tab
        )
        self.merge_preview_btn.clicked.connect(
            lambda _c=False: self.start_merge(dry_run=True)
        )
        btns.addWidget(self.merge_preview_btn)

        self.merge_apply_btn = QtWidgets.QPushButton("Merge Runs", tab)
        self.merge_apply_btn.clicked.connect(
            lambda _c=False: self.start_merge(dry_run=False)
        )
        btns.addWidget(self.merge_apply_btn)
        btns.addStretch(1)
        vbox.addLayout(btns)

        self.merge_summary_view = QtWidgets.QPlainTextEdit(tab)
        self.merge_summary_view.setReadOnly(True)
        self.merge_summary_view.setMaximumHeight(90)
        vbox.addWidget(self.merge_summary_view)

        self.conflicts_table = QtWidgets.QTableWidget(0, 4, tab)
        self.conflicts_table.setHorizontalHeaderLabels(
            ["Frame", "Run A Shapes", "Run B Shapes", "Resolution"]
        )
        self.conflicts_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.conflicts_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.conflicts_table.verticalHeader().setVisible(False)
        self.conflicts_table.horizontalHeader().setStretchLastSection(True)
        vbox.addWidget(self.conflicts_table, 1)
        self.tabs.addTab(tab, "Merge Annotation Runs")

    def _browse_dir(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Annotation Directory", start_dir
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
            for btn in (
                self.sync_preview_btn,
                self.sync_apply_btn,
                self.merge_preview_btn,
                self.merge_apply_btn,
            ):
                btn.setEnabled(not running)
            self.cancel_btn.setEnabled(running)
        except RuntimeError:
            logger.debug(
                "Ignored AnnotationStorageToolsDialog state update after teardown.",
                exc_info=True,
            )

    def _cancel_active(self) -> None:
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)

    def _open_last_output(self) -> bool:
        if not self._last_output_path:
            return False
        target = Path(self._last_output_path).expanduser()
        if not target.exists():
            return False
        folder = target if target.is_dir() else target.parent
        return bool(
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(folder.resolve()))
            )
        )

    def start_materialize(self, *, dry_run: bool = False) -> Optional[str]:
        source = self.sync_source_edit.text().strip()
        if not source:
            self.status_label.setText("Please select a source folder or NDJSON store.")
            return None
        raw_out = self.sync_output_edit.text().strip() or None
        direction = str(self.sync_direction_combo.currentData() or "to-json")
        overwrite = self.sync_overwrite_cb.isChecked()
        backup = self.sync_backup_cb.isChecked()
        title = (
            f"Preview Sync ({direction})"
            if dry_run
            else f"Sync Annotations ({direction})"
        )

        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> MaterializeResult:
            return materialize_annotation_store(
                source,
                direction=direction,
                output_path=raw_out,
                overwrite=overwrite,
                dry_run=dry_run,
                backup=backup,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(res: MaterializeResult) -> None:
            if self._closed:
                return
            self._last_materialize_result = res
            self._last_output_path = res.output_path if not res.dry_run else None
            try:
                self.sync_output_view.setPlainText(format_materialize_result(res))
                self.status_label.setText(
                    f"Sync {'preview' if res.dry_run else 'complete'}: "
                    f"seen={res.frames_seen}, written={res.frames_written}, skipped={res.frames_skipped}."
                )
                self.open_output_btn.setEnabled(
                    bool(
                        self._last_output_path and Path(self._last_output_path).exists()
                    )
                )
            except RuntimeError:
                logger.debug("Ignored materialize UI update after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Sync failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored materialize error update after teardown.")

        def _on_finished(_rec) -> None:
            self._active_task_id = None
            if not self._closed:
                self._set_running_state(False)

        self._active_task_id = self._task_manager.submit(
            title,
            _worker,
            category="storage",
            output_path=raw_out or source if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def start_merge(self, *, dry_run: bool = False) -> Optional[str]:
        run_a = self.merge_a_edit.text().strip()
        run_b = self.merge_b_edit.text().strip()
        out_path = self.merge_out_edit.text().strip()
        if not run_a or not run_b or not out_path:
            self.status_label.setText(
                "Please provide Run A, Run B, and a Merged Output path."
            )
            return None
        merge_strategy = str(self.merge_strategy_combo.currentData() or "prefer-a")
        output_format = str(self.merge_format_combo.currentData() or "ndjson")
        raw_labels = self.merge_labels_edit.text().strip()
        labels = (
            [tok.strip() for tok in raw_labels.split(",") if tok.strip()]
            if raw_labels
            else None
        )
        backup = self.merge_backup_cb.isChecked()
        title = (
            f"Preview Merge ({merge_strategy})"
            if dry_run
            else f"Merge Runs ({merge_strategy})"
        )

        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> MergeResult:
            return merge_annotation_runs(
                run_a,
                run_b,
                out_path,
                strategy=merge_strategy,
                output_format=output_format,
                labels=labels,
                dry_run=dry_run,
                backup=backup,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(res: MergeResult) -> None:
            if self._closed:
                return
            self._last_merge_result = res
            self._last_output_path = res.output_path if not res.dry_run else None
            try:
                self.merge_summary_view.setPlainText(format_merge_result(res))
                self.conflicts_table.setRowCount(0)
                for conflict in res.conflicts:
                    row = self.conflicts_table.rowCount()
                    self.conflicts_table.insertRow(row)
                    self.conflicts_table.setItem(
                        row, 0, QtWidgets.QTableWidgetItem(str(conflict.frame))
                    )
                    self.conflicts_table.setItem(
                        row, 1, QtWidgets.QTableWidgetItem(str(conflict.shapes_a))
                    )
                    self.conflicts_table.setItem(
                        row, 2, QtWidgets.QTableWidgetItem(str(conflict.shapes_b))
                    )
                    self.conflicts_table.setItem(
                        row, 3, QtWidgets.QTableWidgetItem(conflict.resolution)
                    )
                self.status_label.setText(
                    f"Merge {'preview' if res.dry_run else 'complete'}: "
                    f"total={res.frames_written}, conflicts={res.frames_conflicted}."
                )
                self.open_output_btn.setEnabled(
                    bool(
                        self._last_output_path and Path(self._last_output_path).exists()
                    )
                )
            except RuntimeError:
                logger.debug("Ignored merge UI update after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Merge failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored merge error update after teardown.")

        def _on_finished(_rec) -> None:
            self._active_task_id = None
            if not self._closed:
                self._set_running_state(False)

        self._active_task_id = self._task_manager.submit(
            title,
            _worker,
            category="storage",
            output_path=out_path if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def showEvent(self, event: QtCore.QEvent) -> None:
        self._closed = False
        super().showEvent(event)

    def _cleanup_on_close(self) -> None:
        self._closed = True
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)
            self._active_task_id = None
        if self._owns_manager:
            self._task_manager.shutdown(wait_ms=1000)

    def done(self, result: int) -> None:
        self._cleanup_on_close()
        super().done(result)

    def closeEvent(self, event: QtCore.QEvent) -> None:
        self._cleanup_on_close()
        super().closeEvent(event)
