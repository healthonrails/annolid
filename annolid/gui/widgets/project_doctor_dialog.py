"""GUI dialog for running Annolid Project & Dual-Storage Health Doctor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.infrastructure import atomic_write_json
from annolid.services.project_doctor import ProjectDoctorReport, run_project_doctor
from annolid.utils.logger import logger

__all__ = ["ProjectDoctorDialog"]


class ProjectDoctorDialog(QtWidgets.QDialog):
    """Interactive Project & Dual-Storage Health Doctor dialog."""

    def __init__(
        self,
        *,
        initial_path: Optional[str | Path] = None,
        task_manager: Optional[BackgroundTaskManager] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid Project & Storage Health Doctor")
        self.resize(780, 520)

        self._owns_manager = task_manager is None
        self._task_manager = task_manager or BackgroundTaskManager(self)
        self._active_task_id: Optional[str] = None
        self._last_report: Optional[ProjectDoctorReport] = None
        self._closed = False

        layout = QtWidgets.QVBoxLayout(self)

        path_row = QtWidgets.QHBoxLayout()
        path_row.addWidget(QtWidgets.QLabel("Target folder/store:", self))
        self.path_edit = QtWidgets.QLineEdit(
            str(initial_path) if initial_path else "", self
        )
        self.path_edit.setPlaceholderText(
            "Select a project directory, results folder, or *_annotations.ndjson file"
        )
        path_row.addWidget(self.path_edit, 1)
        self.browse_btn = QtWidgets.QPushButton("Browse…", self)
        self.browse_btn.clicked.connect(self._browse_target)
        path_row.addWidget(self.browse_btn)
        self.browse_manifest_btn = QtWidgets.QPushButton("YAML / COCO…", self)
        self.browse_manifest_btn.clicked.connect(self._browse_manifest)
        path_row.addWidget(self.browse_manifest_btn)
        layout.addLayout(path_row)

        opts_row = QtWidgets.QHBoxLayout()
        self.recursive_checkbox = QtWidgets.QCheckBox("Scan subdirectories", self)
        self.recursive_checkbox.setChecked(True)
        opts_row.addWidget(self.recursive_checkbox)

        self.backup_checkbox = QtWidgets.QCheckBox(
            "Create .bak backup before safe fix/compact", self
        )
        self.backup_checkbox.setChecked(True)
        opts_row.addWidget(self.backup_checkbox)

        self.check_images_checkbox = QtWidgets.QCheckBox("Verify imagePath files", self)
        self.check_images_checkbox.setChecked(True)
        opts_row.addWidget(self.check_images_checkbox)

        self.training_ready_checkbox = QtWidgets.QCheckBox(
            "Include training readiness", self
        )
        self.training_ready_checkbox.setChecked(False)
        opts_row.addWidget(self.training_ready_checkbox)
        opts_row.addStretch(1)
        layout.addLayout(opts_row)

        actions_row = QtWidgets.QHBoxLayout()
        self.audit_btn = QtWidgets.QPushButton("Run Health Audit", self)
        self.audit_btn.clicked.connect(
            lambda _checked=False: self.start_doctor(fix=False, compact=False)
        )
        actions_row.addWidget(self.audit_btn)

        self.preview_fix_btn = QtWidgets.QPushButton("Preview Fixes (Dry Run)", self)
        self.preview_fix_btn.clicked.connect(
            lambda _checked=False: self.start_doctor(
                fix=True, compact=True, dry_run=True
            )
        )
        actions_row.addWidget(self.preview_fix_btn)

        self.fix_btn = QtWidgets.QPushButton("Run Safe Fix && Compact", self)
        self.fix_btn.clicked.connect(
            lambda _checked=False: self.start_doctor(fix=True, compact=True)
        )
        actions_row.addWidget(self.fix_btn)

        self.cancel_btn = QtWidgets.QPushButton("Cancel", self)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active)
        actions_row.addWidget(self.cancel_btn)

        self.export_btn = QtWidgets.QPushButton("Export JSON…", self)
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_report)
        actions_row.addWidget(self.export_btn)

        self.snapshot_btn = QtWidgets.QPushButton("Snapshot Backup…", self)
        self.snapshot_btn.setToolTip(
            "Open Snapshot & Restore prefilled with the current folder before applying fixes"
        )
        self.snapshot_btn.clicked.connect(
            lambda _checked=False: self.open_storage_tools_tab(2)
        )
        actions_row.addWidget(self.snapshot_btn)

        self.fix_leakage_btn = QtWidgets.QPushButton("Fix Split Leakage…", self)
        self.fix_leakage_btn.setToolTip(
            "Open Leakage-Free Split prefilled with this dataset to rebuild group-separated splits"
        )
        self.fix_leakage_btn.setVisible(False)
        self.fix_leakage_btn.setEnabled(False)
        self.fix_leakage_btn.clicked.connect(
            lambda _checked=False: self.open_storage_tools_tab(3)
        )
        actions_row.addWidget(self.fix_leakage_btn)

        self.reaudit_split_btn = QtWidgets.QPushButton("Re-Audit Clean Split", self)
        self.reaudit_split_btn.setToolTip(
            "Switch target to the newly created leakage-free split and run a verification audit"
        )
        self.reaudit_split_btn.setVisible(False)
        self.reaudit_split_btn.setEnabled(False)
        self.reaudit_split_btn.clicked.connect(self.reaudit_last_clean_split)
        actions_row.addWidget(self.reaudit_split_btn)
        actions_row.addStretch(1)
        layout.addLayout(actions_row)
        self._last_clean_split_target: Optional[str] = None

        self.status_label = QtWidgets.QLabel("Ready.", self)
        layout.addWidget(self.status_label)

        self.output_view = QtWidgets.QPlainTextEdit(self)
        self.output_view.setReadOnly(True)
        layout.addWidget(self.output_view, 1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def last_report(self) -> Optional[ProjectDoctorReport]:
        return self._last_report

    def _browse_target(self) -> None:
        start_dir = self.path_edit.text().strip() or str(Path.home())
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Annolid Project or Results Directory",
            start_dir,
        )
        if selected:
            self.path_edit.setText(selected)

    def _browse_manifest(self) -> None:
        start_dir = self.path_edit.text().strip() or str(Path.home())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select YOLO data.yaml or COCO annotations.json",
            start_dir,
            "Dataset Manifests (*.yaml *.yml *.json);;All Files (*)",
        )
        if selected:
            self.path_edit.setText(selected)
            self.training_ready_checkbox.setChecked(True)

    def open_storage_tools_tab(self, initial_tab: int = 0):
        """Open AnnotationStorageToolsDialog prefilled with the active target path."""
        from annolid.gui.widgets.annotation_storage_tools_dialog import (
            AnnotationStorageToolsDialog,
        )

        target = self.path_edit.text().strip() or None
        if target and int(initial_tab) == 2:
            cand = Path(target).expanduser()
            if cand.is_file() and cand.suffix.lower() in {".yaml", ".yml"}:
                target = str(cand.parent)
        dlg = AnnotationStorageToolsDialog(
            initial_path=target,
            initial_tab=int(initial_tab),
            task_manager=self._task_manager,
            parent=self,
        )
        if int(initial_tab) == 3:
            dlg.split_completed.connect(self._on_clean_split_created)
        dlg.setModal(False)
        dlg.show()
        dlg.raise_()
        self._storage_tools_dialog = dlg
        return dlg

    def _on_clean_split_created(self, clean_target: str, _dataset_format: str) -> None:
        if self._closed or not clean_target:
            return
        self._last_clean_split_target = clean_target
        try:
            self.reaudit_split_btn.setVisible(True)
            self.reaudit_split_btn.setEnabled(True)
            self.status_label.setText(
                f"Clean split ready at {clean_target} — click 'Re-Audit Clean Split' to verify."
            )
        except RuntimeError:
            logger.debug("Ignored clean split signal after teardown.")

    def reaudit_last_clean_split(self) -> Optional[str]:
        """Point Doctor at the most recently created clean split and run a verification audit."""
        if not self._last_clean_split_target:
            return None
        self.path_edit.setText(self._last_clean_split_target)
        self.training_ready_checkbox.setChecked(True)
        self.reaudit_split_btn.setVisible(False)
        self.reaudit_split_btn.setEnabled(False)
        return self.start_doctor(fix=False, compact=False)

    def _set_running_state(self, running: bool) -> None:
        try:
            self.audit_btn.setEnabled(not running)
            self.preview_fix_btn.setEnabled(not running)
            self.fix_btn.setEnabled(not running)
            self.browse_btn.setEnabled(not running)
            self.browse_manifest_btn.setEnabled(not running)
            self.cancel_btn.setEnabled(running)
        except RuntimeError:
            logger.debug(
                "Ignored ProjectDoctorDialog button update after teardown.",
                exc_info=True,
            )

    def _cancel_active(self) -> None:
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)

    def start_doctor(
        self,
        *,
        fix: bool = False,
        compact: bool = False,
        dry_run: bool = False,
    ) -> Optional[str]:
        target = self.path_edit.text().strip()
        if not target:
            self.status_label.setText("Please select a target directory or store path.")
            return None

        recursive = self.recursive_checkbox.isChecked()
        backup = self.backup_checkbox.isChecked()
        check_images = self.check_images_checkbox.isChecked()
        training_ready = self.training_ready_checkbox.isChecked()
        if (fix or compact) and dry_run:
            title = "Project Doctor (Fix Dry-Run)"
        elif fix or compact:
            title = "Project Doctor (Fix)"
        else:
            title = "Project Doctor (Audit)"

        self._set_running_state(True)
        self.fix_leakage_btn.setVisible(False)
        self.fix_leakage_btn.setEnabled(False)
        self.status_label.setText(f"Running {title}...")

        def _worker(cancel_event, report_progress) -> ProjectDoctorReport:
            return run_project_doctor(
                target,
                fix=fix,
                compact=compact,
                dry_run=dry_run,
                backup=backup,
                recursive=recursive,
                check_images=check_images,
                training_ready=training_ready,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(report: ProjectDoctorReport) -> None:
            if self._closed:
                return
            self._last_report = report
            try:
                self.output_view.setPlainText(report.format_text())
                s = report.summary
                tr = s.get("training_readiness")
                tr_suffix = (
                    f", training={'READY' if tr.get('ready') else 'NOT READY'}"
                    if isinstance(tr, dict)
                    else ""
                )
                fix_txt = (
                    f"planned={s.get('fixes_planned', 0)}"
                    if s.get("dry_run")
                    else f"fixes={s.get('fixes_applied', 0)}"
                )
                self.status_label.setText(
                    f"Status: {report.status.upper()} | "
                    f"errors={s.get('error_count', 0)} "
                    f"(unresolved={s.get('unresolved_error_count', 0)}), "
                    f"warnings={s.get('warning_count', 0)}, "
                    f"{fix_txt}{tr_suffix}"
                )
                self.export_btn.setEnabled(True)
                has_leakage = bool(
                    isinstance(tr, dict)
                    and (
                        tr.get("split_duplicate_stems")
                        or tr.get("split_leakage_groups")
                    )
                ) or any(
                    issue.code
                    in {
                        "training_split_leakage",
                        "training_split_duplicate_images",
                    }
                    for issue in report.issues
                )
                self.fix_leakage_btn.setVisible(has_leakage)
                self.fix_leakage_btn.setEnabled(has_leakage)
            except RuntimeError:
                logger.debug("Ignored ProjectDoctorDialog result after teardown.")

        def _on_error(msg: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Doctor failed: {msg}")
                self.fix_leakage_btn.setVisible(False)
                self.fix_leakage_btn.setEnabled(False)
            except RuntimeError:
                logger.debug("Ignored ProjectDoctorDialog error after teardown.")

        def _on_finished(_rec) -> None:
            self._active_task_id = None
            if self._closed:
                return
            self._set_running_state(False)

        self._active_task_id = self._task_manager.submit(
            title,
            _worker,
            category="doctor",
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def _export_report(self) -> None:
        if self._last_report is None:
            return
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Project Doctor Report",
            "project_doctor_report.json",
            "JSON Files (*.json)",
        )
        if not file_path:
            return
        try:
            atomic_write_json(Path(file_path), self._last_report.to_dict())
            self.status_label.setText(f"Exported report to {file_path}")
        except OSError as exc:
            self.status_label.setText(f"Failed to export report: {exc}")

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
