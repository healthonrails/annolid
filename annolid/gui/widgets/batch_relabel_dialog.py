"""Non-blocking GUI dialog for dual-storage batch renaming of shape labels."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtWidgets

from annolid.annotation.batch_relabel import (
    BatchRelabelResult,
    collect_label_counts,
    run_batch_relabel,
)
from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.utils.logger import logger

__all__ = ["BatchRelabelDialog"]


class BatchRelabelDialog(QtWidgets.QDialog):
    """Preview and apply dual-storage label renames asynchronously via BackgroundTaskManager."""

    def __init__(
        self,
        *,
        initial_root: str | Path | None = None,
        task_manager: Optional[BackgroundTaskManager] = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Batch Rename Shape Labels")
        self.resize(760, 460)

        self._owns_manager = task_manager is None
        self._task_manager = task_manager or BackgroundTaskManager(self)
        self._manager_shutdown = False
        self._active_task_id: Optional[str] = None
        self._last_result: Optional[BatchRelabelResult] = None
        self._closed = False

        root_default = (
            str(Path(initial_root).expanduser().resolve())
            if initial_root
            else str(Path.cwd())
        )

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        root_row = QtWidgets.QHBoxLayout()
        self.root_edit = QtWidgets.QLineEdit(root_default, self)
        self.browse_btn = QtWidgets.QPushButton("Browse...", self)
        self.browse_btn.clicked.connect(self._browse_root)
        root_row.addWidget(self.root_edit, 1)
        root_row.addWidget(self.browse_btn)
        form.addRow("Root Folder:", root_row)

        self.old_label_edit = QtWidgets.QLineEdit(self)
        self.new_label_edit = QtWidgets.QLineEdit(self)
        form.addRow("From Label:", self.old_label_edit)
        form.addRow("To Label:", self.new_label_edit)

        self.include_json_check = QtWidgets.QCheckBox("Update LabelMe JSON files")
        self.include_json_check.setChecked(True)
        self.include_store_check = QtWidgets.QCheckBox(
            "Update AnnotationStore NDJSON files"
        )
        self.include_store_check.setChecked(True)
        self.backup_check = QtWidgets.QCheckBox(
            "Create timestamped .bak backup before modifying files"
        )
        self.backup_check.setChecked(True)
        form.addRow(self.include_json_check)
        form.addRow(self.include_store_check)
        form.addRow(self.backup_check)
        layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        self.preview_btn = QtWidgets.QPushButton("Preview", self)
        self.apply_btn = QtWidgets.QPushButton("Apply Rename", self)
        self.cancel_btn = QtWidgets.QPushButton("Cancel", self)
        self.cancel_btn.setEnabled(False)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.reject)
        self.preview_btn.clicked.connect(self._on_preview)
        self.apply_btn.clicked.connect(self._on_apply)
        self.cancel_btn.clicked.connect(self._cancel_active)
        btn_row.addWidget(self.preview_btn)
        btn_row.addWidget(self.apply_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self.status_label = QtWidgets.QLabel("Ready.", self)
        layout.addWidget(self.status_label)

        self.results_box = QtWidgets.QPlainTextEdit(self)
        self.results_box.setReadOnly(True)
        layout.addWidget(self.results_box, 1)

    @property
    def last_result(self) -> Optional[BatchRelabelResult]:
        return self._last_result

    def _browse_root(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select annotation root folder",
            self.root_edit.text().strip() or str(Path.cwd()),
        )
        if selected:
            self.root_edit.setText(selected)

    def _validate_inputs(self) -> tuple[Path, str, str] | None:
        root = Path(self.root_edit.text().strip() or ".").expanduser()
        old = self.old_label_edit.text().strip()
        new = self.new_label_edit.text().strip()
        if not root.exists():
            QtWidgets.QMessageBox.warning(
                self, "Invalid Folder", f"Folder not found:\n{root}"
            )
            return None
        if not old:
            QtWidgets.QMessageBox.warning(
                self, "Missing Label", "Please provide a source label."
            )
            return None
        if not new:
            QtWidgets.QMessageBox.warning(
                self, "Missing Label", "Please provide a target label."
            )
            return None
        if old == new:
            QtWidgets.QMessageBox.warning(
                self, "No-op", "Source and target labels are identical."
            )
            return None
        if (
            not self.include_json_check.isChecked()
            and not self.include_store_check.isChecked()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Nothing Selected",
                "Enable at least one target: LabelMe JSON or AnnotationStore NDJSON.",
            )
            return None
        return root, old, new

    @staticmethod
    def _format_summary(summary: BatchRelabelResult) -> str:
        return (
            f"Root: {summary.root}\n"
            f"Labels: '{summary.old_label}' -> '{summary.new_label}'\n"
            f"Mode: {'Preview' if summary.dry_run else 'Apply'}\n\n"
            f"Shapes renamed: {summary.shapes_renamed}\n"
            f"JSON files scanned/updated: {summary.json_files_scanned}/{summary.json_files_updated}\n"
            f"Store files scanned/updated: {summary.store_files_scanned}/{summary.store_files_updated}\n"
            f"Store records updated: {summary.records_updated}\n"
            f"Backups created: {summary.backups_created}\n"
        )

    @staticmethod
    def _format_histogram(
        counts: dict[str, int], *, title: str, top_k: int = 10
    ) -> str:
        if not counts:
            return f"{title}\n  (no labels found)\n"
        rows = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[
            : max(1, int(top_k))
        ]
        vmax = max(v for _, v in rows) or 1
        lines = [title]
        for label, value in rows:
            bar_len = max(1, int(round((value / vmax) * 24)))
            lines.append(f"  {label:20s} {value:6d}  {'#' * bar_len}")
        return "\n".join(lines) + "\n"

    def _set_running_state(self, running: bool) -> None:
        try:
            self.preview_btn.setEnabled(not running)
            self.apply_btn.setEnabled(not running)
            self.browse_btn.setEnabled(not running)
            self.cancel_btn.setEnabled(running)
        except RuntimeError:
            logger.debug(
                "Ignored BatchRelabelDialog state update after teardown.",
                exc_info=True,
            )

    def _cancel_active(self) -> None:
        if self._active_task_id:
            self._task_manager.cancel(self._active_task_id)

    def _format_report_text(
        self,
        summary: BatchRelabelResult,
        before_counts: dict[str, int],
        after_counts: dict[str, int],
    ) -> str:
        old = summary.old_label
        new = summary.new_label
        if summary.dry_run:
            return (
                self._format_summary(summary)
                + "\n"
                + "Focus labels (before -> after):\n"
                + f"  {old}: {int(before_counts.get(old, 0))} -> {int(after_counts.get(old, 0))}\n"
                + f"  {new}: {int(before_counts.get(new, 0))} -> {int(after_counts.get(new, 0))}\n\n"
                + self._format_histogram(before_counts, title="Top Labels (Before)")
                + "\n"
                + self._format_histogram(
                    after_counts, title="Top Labels (Projected After)"
                )
            )
        return (
            self._format_summary(summary)
            + "\n"
            + "Focus labels (after apply):\n"
            + f"  {old}: {int(after_counts.get(old, 0))}\n"
            + f"  {new}: {int(after_counts.get(new, 0))}\n\n"
            + self._format_histogram(after_counts, title="Top Labels (After Apply)")
        )

    def start_relabel(
        self, *, dry_run: bool, prompt_apply_after_preview: bool = False
    ) -> Optional[str]:
        """Run preview or apply asynchronously via BackgroundTaskManager."""
        validated = self._validate_inputs()
        if validated is None:
            return None
        root, old, new = validated
        include_json = self.include_json_check.isChecked()
        include_store = self.include_store_check.isChecked()
        backup = self.backup_check.isChecked()

        title = (
            f"Preview Relabel ({old} -> {new})"
            if dry_run
            else f"Batch Relabel ({old} -> {new})"
        )
        self._set_running_state(True)
        self.status_label.setText(f"Running {title}...")

        def _worker(
            cancel_event, report_progress
        ) -> tuple[BatchRelabelResult, dict[str, int], dict[str, int]]:
            report_progress(10, "Counting existing labels...")
            before_counts = collect_label_counts(
                root=root,
                include_json_files=include_json,
                include_annotation_stores=include_store,
            )
            summary = run_batch_relabel(
                root=root,
                old_label=old,
                new_label=new,
                include_json_files=include_json,
                include_annotation_stores=include_store,
                dry_run=dry_run,
                backup=backup,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )
            if dry_run:
                after_counts = dict(before_counts)
                moved = int(after_counts.get(old, 0))
                after_counts[new] = int(after_counts.get(new, 0)) + moved
                after_counts[old] = 0
            elif cancel_event.is_set():
                after_counts = dict(before_counts)
            else:
                after_counts = collect_label_counts(
                    root=root,
                    include_json_files=include_json,
                    include_annotation_stores=include_store,
                )
            return summary, before_counts, after_counts

        def _on_result(
            payload: tuple[BatchRelabelResult, dict[str, int], dict[str, int]],
        ) -> None:
            if self._closed:
                return
            summary, before_counts, after_counts = payload
            self._last_result = summary
            report = self._format_report_text(summary, before_counts, after_counts)
            try:
                self.results_box.setPlainText(report)
                self.status_label.setText(
                    f"{'Preview' if summary.dry_run else 'Completed'}: "
                    f"{summary.shapes_renamed} shape(s) matched/updated."
                )
            except RuntimeError:
                logger.debug("Ignored BatchRelabelDialog result after teardown.")
                return

            if prompt_apply_after_preview and dry_run:
                if summary.shapes_renamed <= 0:
                    QtWidgets.QMessageBox.information(
                        self, "No Changes", "No matching labels found."
                    )
                    return
                answer = QtWidgets.QMessageBox.question(
                    self,
                    "Confirm Batch Rename",
                    (
                        f"Rename {summary.shapes_renamed} shapes from "
                        f"'{summary.old_label}' to '{summary.new_label}'?"
                    ),
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No,
                )
                if answer == QtWidgets.QMessageBox.Yes:
                    QtCore.QTimer.singleShot(
                        0,
                        lambda: (
                            None
                            if self._closed
                            else self.start_relabel(
                                dry_run=False, prompt_apply_after_preview=False
                            )
                        ),
                    )
            elif not dry_run:
                QtWidgets.QMessageBox.information(
                    self,
                    "Batch Rename Complete",
                    f"Updated {summary.shapes_renamed} shapes.",
                )

        def _on_error(err: str) -> None:
            if self._closed:
                return
            try:
                self.status_label.setText(f"Batch rename failed: {err}")
                QtWidgets.QMessageBox.critical(self, "Batch Rename Failed", err)
            except RuntimeError:
                logger.debug("Ignored BatchRelabelDialog error after teardown.")

        def _on_finished(rec) -> None:
            rec_id = getattr(rec, "task_id", None)
            if (
                rec_id is not None
                and self._active_task_id is not None
                and rec_id != self._active_task_id
            ):
                return
            self._active_task_id = None
            if not self._closed:
                if getattr(rec, "status", None) == "cancelled":
                    try:
                        self.status_label.setText("Batch rename cancelled.")
                    except RuntimeError:
                        logger.debug(
                            "Ignored BatchRelabelDialog cancel status after teardown."
                        )
                self._set_running_state(False)

        if self._owns_manager and self._manager_shutdown:
            self._task_manager = BackgroundTaskManager(self)
            self._manager_shutdown = False

        self._active_task_id = self._task_manager.submit(
            title,
            _worker,
            category="storage",
            output_path=root if not dry_run else None,
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._active_task_id

    def _on_preview(self) -> None:
        self.start_relabel(dry_run=True, prompt_apply_after_preview=False)

    def _on_apply(self) -> None:
        self.start_relabel(dry_run=True, prompt_apply_after_preview=True)

    def showEvent(self, event: QtCore.QEvent) -> None:
        self._closed = False
        if self._owns_manager and self._manager_shutdown:
            self._task_manager = BackgroundTaskManager(self)
            self._manager_shutdown = False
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
