"""GUI dialog for dual-storage NDJSON <-> JSON sync, run merge, and SHA-256 snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.services.annotation_ops import (
    MaterializeResult,
    MergeResult,
    RestoreResult,
    SnapshotResult,
    create_annotation_snapshot,
    format_materialize_result,
    format_merge_result,
    format_restore_result,
    format_snapshot_result,
    materialize_annotation_store,
    merge_annotation_runs,
    restore_annotation_snapshot,
)
from annolid.services.dataset_split import (
    GroupSplitResult,
    format_split_result,
    split_dataset_by_group,
)
from annolid.utils.logger import logger

__all__ = ["AnnotationStorageToolsDialog"]


class AnnotationStorageToolsDialog(QtWidgets.QDialog):
    """Non-blocking dual-storage Sync, Multi-Annotator Merge, and Snapshot dialog."""

    split_completed = QtCore.Signal(str, str)

    def __init__(
        self,
        *,
        initial_path: Optional[str | Path] = None,
        initial_tab: int = 0,
        task_manager: Optional[BackgroundTaskManager] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annotation Storage Tools (Sync, Merge & Snapshots)")
        self.resize(860, 600)

        self._owns_manager = task_manager is None
        self._task_manager = task_manager or BackgroundTaskManager(self)
        self._manager_shutdown = False
        self._active_task_id: Optional[str] = None
        self._last_materialize_result: Optional[MaterializeResult] = None
        self._last_merge_result: Optional[MergeResult] = None
        self._last_snapshot_result: Optional[SnapshotResult] = None
        self._last_restore_result: Optional[RestoreResult] = None
        self._last_split_result: Optional[GroupSplitResult] = None
        self._last_output_path: Optional[str] = None
        self._closed = False

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget(self)
        self._build_materialize_tab(initial_path=initial_path)
        self._build_merge_tab(initial_path=initial_path)
        self._build_snapshot_tab(initial_path=initial_path)
        self._build_split_tab(initial_path=initial_path)
        self.tabs.setCurrentIndex(max(0, min(3, int(initial_tab))))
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

    @property
    def last_snapshot_result(self) -> Optional[SnapshotResult]:
        return self._last_snapshot_result

    @property
    def last_restore_result(self) -> Optional[RestoreResult]:
        return self._last_restore_result

    @property
    def last_split_result(self) -> Optional[GroupSplitResult]:
        return self._last_split_result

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

    def _build_snapshot_tab(self, *, initial_path: Optional[str | Path]) -> None:
        tab = QtWidgets.QWidget(self)
        vbox = QtWidgets.QVBoxLayout(tab)

        create_group = QtWidgets.QGroupBox("Create Checksummed Snapshot (.zip)", tab)
        create_layout = QtWidgets.QVBoxLayout(create_group)
        create_form = QtWidgets.QGridLayout()
        create_form.addWidget(
            QtWidgets.QLabel("Project / Annotations:", create_group), 0, 0
        )
        self.snap_source_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", create_group
        )
        self.snap_source_edit.setPlaceholderText(
            "Project directory, LabelMe .json, or *_annotations.ndjson"
        )
        create_form.addWidget(self.snap_source_edit, 0, 1)
        self.snap_src_dir_btn = QtWidgets.QPushButton("Folder…", create_group)
        self.snap_src_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.snap_source_edit)
        )
        create_form.addWidget(self.snap_src_dir_btn, 0, 2)
        self.snap_src_file_btn = QtWidgets.QPushButton("NDJSON…", create_group)
        self.snap_src_file_btn.clicked.connect(
            lambda _c=False: self._browse_store(self.snap_source_edit)
        )
        create_form.addWidget(self.snap_src_file_btn, 0, 3)

        create_form.addWidget(
            QtWidgets.QLabel("Output .zip (optional):", create_group), 1, 0
        )
        self.snap_output_edit = QtWidgets.QLineEdit("", create_group)
        self.snap_output_edit.setPlaceholderText(
            "Defaults to timestamped .zip archive inside source folder"
        )
        create_form.addWidget(self.snap_output_edit, 1, 1)
        self.snap_out_btn = QtWidgets.QPushButton("Save Zip…", create_group)
        self.snap_out_btn.clicked.connect(
            lambda _c=False: self._browse_save_zip(self.snap_output_edit)
        )
        create_form.addWidget(self.snap_out_btn, 1, 2)
        create_layout.addLayout(create_form)

        create_opts = QtWidgets.QHBoxLayout()
        self.snap_recursive_cb = QtWidgets.QCheckBox(
            "Include nested subfolders", create_group
        )
        self.snap_recursive_cb.setChecked(True)
        create_opts.addWidget(self.snap_recursive_cb)
        create_opts.addStretch(1)
        self.snap_preview_btn = QtWidgets.QPushButton(
            "Preview Snapshot (Dry Run)", create_group
        )
        self.snap_preview_btn.clicked.connect(
            lambda _c=False: self.start_snapshot(dry_run=True)
        )
        create_opts.addWidget(self.snap_preview_btn)
        self.snap_create_btn = QtWidgets.QPushButton(
            "Create Snapshot (.zip)", create_group
        )
        self.snap_create_btn.clicked.connect(
            lambda _c=False: self.start_snapshot(dry_run=False)
        )
        create_opts.addWidget(self.snap_create_btn)
        create_layout.addLayout(create_opts)
        vbox.addWidget(create_group)

        restore_group = QtWidgets.QGroupBox("Verify SHA-256 & Restore Snapshot", tab)
        restore_layout = QtWidgets.QVBoxLayout(restore_group)
        restore_form = QtWidgets.QGridLayout()
        restore_form.addWidget(
            QtWidgets.QLabel("Snapshot Archive (.zip):", restore_group), 0, 0
        )
        self.restore_archive_edit = QtWidgets.QLineEdit("", restore_group)
        self.restore_archive_edit.setPlaceholderText("Path to *_snapshot_*.zip")
        restore_form.addWidget(self.restore_archive_edit, 0, 1)
        self.restore_zip_btn = QtWidgets.QPushButton("Zip…", restore_group)
        self.restore_zip_btn.clicked.connect(
            lambda _c=False: self._browse_open_zip(self.restore_archive_edit)
        )
        restore_form.addWidget(self.restore_zip_btn, 0, 2)

        restore_form.addWidget(QtWidgets.QLabel("Restore Folder:", restore_group), 1, 0)
        self.restore_output_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", restore_group
        )
        self.restore_output_edit.setPlaceholderText(
            "Destination directory for verified annotation restore"
        )
        restore_form.addWidget(self.restore_output_edit, 1, 1)
        self.restore_out_btn = QtWidgets.QPushButton("Folder…", restore_group)
        self.restore_out_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.restore_output_edit)
        )
        restore_form.addWidget(self.restore_out_btn, 1, 2)
        restore_layout.addLayout(restore_form)

        restore_opts = QtWidgets.QHBoxLayout()
        self.restore_overwrite_cb = QtWidgets.QCheckBox(
            "Overwrite existing files", restore_group
        )
        self.restore_overwrite_cb.setChecked(False)
        restore_opts.addWidget(self.restore_overwrite_cb)
        self.restore_backup_cb = QtWidgets.QCheckBox(
            "Create .bak backups", restore_group
        )
        self.restore_backup_cb.setChecked(True)
        restore_opts.addWidget(self.restore_backup_cb)
        restore_opts.addStretch(1)
        self.restore_preview_btn = QtWidgets.QPushButton(
            "Verify & Preview (Dry Run)", restore_group
        )
        self.restore_preview_btn.clicked.connect(
            lambda _c=False: self.start_restore(dry_run=True)
        )
        restore_opts.addWidget(self.restore_preview_btn)
        self.restore_apply_btn = QtWidgets.QPushButton(
            "Restore Snapshot", restore_group
        )
        self.restore_apply_btn.clicked.connect(
            lambda _c=False: self.start_restore(dry_run=False)
        )
        restore_opts.addWidget(self.restore_apply_btn)
        restore_layout.addLayout(restore_opts)
        vbox.addWidget(restore_group)

        self.snapshot_output_view = QtWidgets.QPlainTextEdit(tab)
        self.snapshot_output_view.setReadOnly(True)
        vbox.addWidget(self.snapshot_output_view, 1)
        self.tabs.addTab(tab, "Snapshot & Restore (SHA-256)")

    def _build_split_tab(self, *, initial_path: Optional[str | Path]) -> None:
        tab = QtWidgets.QWidget(self)
        vbox = QtWidgets.QVBoxLayout(tab)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("Source Dataset:", tab), 0, 0)
        self.split_source_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", tab
        )
        self.split_source_edit.setPlaceholderText(
            "YOLO data.yaml / folder, COCO annotations.json / folder, or LabelMe folder"
        )
        form.addWidget(self.split_source_edit, 0, 1)
        self.split_src_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.split_src_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.split_source_edit)
        )
        form.addWidget(self.split_src_dir_btn, 0, 2)
        self.split_src_file_btn = QtWidgets.QPushButton("YAML / COCO…", tab)
        self.split_src_file_btn.clicked.connect(
            lambda _c=False: self._browse_dataset_manifest(self.split_source_edit)
        )
        form.addWidget(self.split_src_file_btn, 0, 3)

        form.addWidget(QtWidgets.QLabel("Output Folder:", tab), 1, 0)
        self.split_output_edit = QtWidgets.QLineEdit("", tab)
        self.split_output_edit.setPlaceholderText(
            "Distinct destination directory for leakage-free split"
        )
        form.addWidget(self.split_output_edit, 1, 1)
        self.split_out_dir_btn = QtWidgets.QPushButton("Folder…", tab)
        self.split_out_dir_btn.clicked.connect(
            lambda _c=False: self._browse_dir(self.split_output_edit)
        )
        form.addWidget(self.split_out_dir_btn, 1, 2)

        form.addWidget(QtWidgets.QLabel("Group Regex:", tab), 2, 0)
        self.split_group_regex_edit = QtWidgets.QLineEdit("", tab)
        self.split_group_regex_edit.setPlaceholderText(
            r"Optional regex to extract source group (uses group 1), e.g. ^(mouse\d+)_"
        )
        form.addWidget(self.split_group_regex_edit, 2, 1, 1, 3)
        vbox.addLayout(form)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("Val Ratio:", tab))
        self.split_val_ratio_spin = QtWidgets.QDoubleSpinBox(tab)
        self.split_val_ratio_spin.setRange(0.05, 0.90)
        self.split_val_ratio_spin.setSingleStep(0.05)
        self.split_val_ratio_spin.setDecimals(2)
        self.split_val_ratio_spin.setValue(0.20)
        opts.addWidget(self.split_val_ratio_spin)

        opts.addWidget(QtWidgets.QLabel("Test Ratio:", tab))
        self.split_test_ratio_spin = QtWidgets.QDoubleSpinBox(tab)
        self.split_test_ratio_spin.setRange(0.00, 0.50)
        self.split_test_ratio_spin.setSingleStep(0.05)
        self.split_test_ratio_spin.setDecimals(2)
        self.split_test_ratio_spin.setValue(0.00)
        opts.addWidget(self.split_test_ratio_spin)

        opts.addWidget(QtWidgets.QLabel("Seed:", tab))
        self.split_seed_spin = QtWidgets.QSpinBox(tab)
        self.split_seed_spin.setRange(0, 999999)
        self.split_seed_spin.setValue(42)
        opts.addWidget(self.split_seed_spin)

        opts.addWidget(QtWidgets.QLabel("Mode:", tab))
        self.split_link_mode_combo = QtWidgets.QComboBox(tab)
        self.split_link_mode_combo.addItem("Copy files (portable)", "copy")
        self.split_link_mode_combo.addItem("Hardlink (fast, same disk)", "hardlink")
        self.split_link_mode_combo.addItem("Symlink", "symlink")
        opts.addWidget(self.split_link_mode_combo)
        opts.addStretch(1)
        vbox.addLayout(opts)

        btns = QtWidgets.QHBoxLayout()
        self.split_preview_btn = QtWidgets.QPushButton("Preview Split (Dry Run)", tab)
        self.split_preview_btn.clicked.connect(
            lambda _c=False: self.start_group_split(dry_run=True)
        )
        btns.addWidget(self.split_preview_btn)
        self.split_apply_btn = QtWidgets.QPushButton("Create Leakage-Free Split", tab)
        self.split_apply_btn.clicked.connect(
            lambda _c=False: self.start_group_split(dry_run=False)
        )
        btns.addWidget(self.split_apply_btn)
        btns.addStretch(1)
        vbox.addLayout(btns)

        self.split_output_view = QtWidgets.QPlainTextEdit(tab)
        self.split_output_view.setReadOnly(True)
        vbox.addWidget(self.split_output_view, 1)
        self.tabs.addTab(tab, "Leakage-Free Split")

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

    def _browse_open_zip(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Annotation Snapshot Archive",
            start_dir,
            "Snapshot Archives (*.zip);;All Files (*)",
        )
        if selected:
            target_edit.setText(selected)

    def _browse_save_zip(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Annotation Snapshot Archive",
            start_dir,
            "Snapshot Archives (*.zip);;All Files (*)",
        )
        if selected:
            if not selected.lower().endswith(".zip"):
                selected = f"{selected}.zip"
            target_edit.setText(selected)

    def _browse_dataset_manifest(self, target_edit: QtWidgets.QLineEdit) -> None:
        start_dir = target_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select YOLO data.yaml or COCO annotations.json",
            start_dir,
            "Dataset Manifests (*.yaml *.yml *.json);;All Files (*)",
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
                self.snap_preview_btn,
                self.snap_create_btn,
                self.restore_preview_btn,
                self.restore_apply_btn,
                self.split_preview_btn,
                self.split_apply_btn,
            ):
                btn.setEnabled(not running)
            self.cancel_btn.setEnabled(running)
        except RuntimeError:
            logger.debug(
                "Ignored AnnotationStorageToolsDialog state update after teardown.",
                exc_info=True,
            )

    def _ensure_task_manager(self) -> BackgroundTaskManager:
        if self._owns_manager and self._manager_shutdown:
            self._task_manager = BackgroundTaskManager(self)
            self._manager_shutdown = False
        return self._task_manager

    def _handle_task_finished(self, rec: object, *, label: str) -> None:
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
                self.status_label.setText(f"{label} cancelled.")
            except RuntimeError:
                logger.debug("Ignored %s cancel status update after teardown.", label)
        self._set_running_state(False)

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

        def _on_finished(rec) -> None:
            self._handle_task_finished(rec, label="Sync")

        self._active_task_id = self._ensure_task_manager().submit(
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

        def _on_finished(rec) -> None:
            self._handle_task_finished(rec, label="Merge")

        self._active_task_id = self._ensure_task_manager().submit(
            title,
            _worker,
            category="storage",
            output_path=out_path if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def start_snapshot(self, *, dry_run: bool = False) -> Optional[str]:
        source = self.snap_source_edit.text().strip()
        if not source:
            self.status_label.setText(
                "Please select a project folder or annotation file to snapshot."
            )
            return None
        raw_out = self.snap_output_edit.text().strip() or None
        recursive = self.snap_recursive_cb.isChecked()
        title = (
            "Preview Annotation Snapshot"
            if dry_run
            else "Create Annotation Snapshot (.zip)"
        )

        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> SnapshotResult:
            return create_annotation_snapshot(
                source,
                output_path=raw_out,
                recursive=recursive,
                dry_run=dry_run,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(res: SnapshotResult) -> None:
            if self._closed:
                return
            self._last_snapshot_result = res
            self._last_output_path = res.archive_path if not res.dry_run else None
            try:
                self.snapshot_output_view.setPlainText(format_snapshot_result(res))
                if not res.dry_run and not self.restore_archive_edit.text().strip():
                    self.restore_archive_edit.setText(res.archive_path)
                self.status_label.setText(
                    f"Snapshot {'preview' if res.dry_run else 'complete'}: "
                    f"{res.file_count} file(s), {res.total_bytes} B raw."
                )
                self.open_output_btn.setEnabled(
                    bool(
                        self._last_output_path and Path(self._last_output_path).exists()
                    )
                )
            except RuntimeError:
                logger.debug("Ignored snapshot UI update after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Snapshot failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored snapshot error update after teardown.")

        def _on_finished(rec) -> None:
            self._handle_task_finished(rec, label="Snapshot")

        self._active_task_id = self._ensure_task_manager().submit(
            title,
            _worker,
            category="storage",
            output_path=raw_out or source if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def start_restore(self, *, dry_run: bool = False) -> Optional[str]:
        archive = self.restore_archive_edit.text().strip()
        output_dir = self.restore_output_edit.text().strip()
        if not archive or not output_dir:
            self.status_label.setText(
                "Please select both a snapshot .zip archive and a restore folder."
            )
            return None
        overwrite = self.restore_overwrite_cb.isChecked()
        backup = self.restore_backup_cb.isChecked()
        title = (
            "Verify & Preview Snapshot Restore"
            if dry_run
            else "Restore Annotation Snapshot"
        )

        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> RestoreResult:
            return restore_annotation_snapshot(
                archive,
                output_dir,
                overwrite=overwrite,
                dry_run=dry_run,
                backup=backup,
                verify_checksums=True,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(res: RestoreResult) -> None:
            if self._closed:
                return
            self._last_restore_result = res
            self._last_output_path = res.output_dir if not res.dry_run else None
            try:
                self.snapshot_output_view.setPlainText(format_restore_result(res))
                self.status_label.setText(
                    f"Restore {'preview' if res.dry_run else 'complete'} (SHA-256 verified): "
                    f"restored={res.files_restored}, skipped={res.files_skipped}."
                )
                self.open_output_btn.setEnabled(
                    bool(
                        self._last_output_path and Path(self._last_output_path).exists()
                    )
                )
            except RuntimeError:
                logger.debug("Ignored restore UI update after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Restore failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored restore error update after teardown.")

        def _on_finished(rec) -> None:
            self._handle_task_finished(rec, label="Restore")

        self._active_task_id = self._ensure_task_manager().submit(
            title,
            _worker,
            category="storage",
            output_path=output_dir if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def start_group_split(self, *, dry_run: bool = False) -> Optional[str]:
        source = self.split_source_edit.text().strip()
        output_dir = self.split_output_edit.text().strip()
        if not source or not output_dir:
            self.status_label.setText(
                "Please select both a source dataset and a distinct output folder."
            )
            return None
        val_ratio = float(self.split_val_ratio_spin.value())
        test_ratio = float(self.split_test_ratio_spin.value())
        seed = int(self.split_seed_spin.value())
        link_mode = str(self.split_link_mode_combo.currentData() or "copy")
        group_regex = self.split_group_regex_edit.text().strip() or None
        title = (
            "Preview Leakage-Free Group Split"
            if dry_run
            else "Create Leakage-Free Group Split"
        )

        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> GroupSplitResult:
            return split_dataset_by_group(
                source,
                output_dir,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
                link_mode=link_mode,
                dry_run=dry_run,
                group_regex=group_regex,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(res: GroupSplitResult) -> None:
            if self._closed:
                return
            self._last_split_result = res
            self._last_output_path = (
                res.output_dir if (not res.dry_run and not res.cancelled) else None
            )
            try:
                self.split_output_view.setPlainText(format_split_result(res))
                if res.cancelled:
                    self.status_label.setText("Group split cancelled.")
                else:
                    self.status_label.setText(
                        f"Group split {'preview' if res.dry_run else 'complete'} "
                        f"({res.dataset_format.upper()}): {res.total_images} image(s), "
                        f"{res.total_groups} group(s), zero_leakage={res.verified_zero_leakage}."
                    )
                self.open_output_btn.setEnabled(
                    bool(
                        self._last_output_path and Path(self._last_output_path).exists()
                    )
                )
                if not res.dry_run and not res.cancelled:
                    clean_target = res.data_yaml_path or res.output_dir
                    self.split_completed.emit(
                        str(clean_target), str(res.dataset_format)
                    )
            except RuntimeError:
                logger.debug("Ignored group-split UI update after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Group split failed: {msg}")
            except RuntimeError:
                logger.debug("Ignored group-split error update after teardown.")

        def _on_finished(rec) -> None:
            self._handle_task_finished(rec, label="Group split")

        self._active_task_id = self._ensure_task_manager().submit(
            title,
            _worker,
            category="storage",
            output_path=output_dir if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def showEvent(self, event: QtCore.QEvent) -> None:
        self._closed = False
        self._ensure_task_manager()
        super().showEvent(event)

    def _cleanup_on_close(self) -> None:
        self._closed = True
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
