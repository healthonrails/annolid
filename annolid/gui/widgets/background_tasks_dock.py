"""Dockable Background Tasks panel backed by BackgroundTaskManager."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager, BackgroundTaskRecord
from annolid.utils.logger import logger

__all__ = [
    "BackgroundTasksDock",
    "BackgroundTasksWidget",
]


class BackgroundTasksWidget(QtWidgets.QWidget):
    """Live table of active and completed background jobs with cooperative cancellation."""

    def __init__(
        self,
        manager: BackgroundTaskManager,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._row_by_task_id: dict[str, int] = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        controls = QtWidgets.QHBoxLayout()
        self.summary_label = QtWidgets.QLabel("No active background tasks.", self)
        controls.addWidget(self.summary_label, 1)

        self.cancel_all_btn = QtWidgets.QPushButton("Cancel All", self)
        self.cancel_all_btn.clicked.connect(self._on_cancel_all)
        controls.addWidget(self.cancel_all_btn)

        self.clear_btn = QtWidgets.QPushButton("Clear Finished", self)
        self.clear_btn.clicked.connect(self._on_clear_finished)
        controls.addWidget(self.clear_btn)
        layout.addLayout(controls)

        self.table = QtWidgets.QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(
            ["Task", "Category", "Status", "Progress", "Details", "Action"]
        )
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)

        self._manager.task_added.connect(self._on_task_changed)
        self._manager.task_updated.connect(self._on_task_changed)
        self._manager.task_finished.connect(self._on_task_changed)
        self._manager.tasks_cleared.connect(self.rebuild_table)

        self.rebuild_table()

    def _on_cancel_all(self) -> None:
        self._manager.cancel_all()

    def _on_clear_finished(self) -> None:
        self._manager.clear_finished()

    @QtCore.Slot(object)
    def _on_task_changed(self, record: BackgroundTaskRecord) -> None:
        try:
            self._upsert_row(record)
            self._refresh_summary()
        except RuntimeError:
            logger.debug(
                "Ignored BackgroundTasksWidget update after teardown.",
                exc_info=True,
            )

    @QtCore.Slot()
    def rebuild_table(self) -> None:
        try:
            self.table.setRowCount(0)
            self._row_by_task_id.clear()
            for record in self._manager.records():
                self._upsert_row(record)
            self._refresh_summary()
        except RuntimeError:
            logger.debug(
                "Ignored BackgroundTasksWidget rebuild after teardown.",
                exc_info=True,
            )

    def _open_output_path(self, raw_path: str) -> bool:
        """Open a completed task's output folder in the system file manager."""
        target = Path(str(raw_path or "")).expanduser()
        if not target.exists():
            return False
        folder = target if target.is_dir() else target.parent
        return bool(
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(folder.resolve()))
            )
        )

    def _on_row_action_clicked(self, task_id: str) -> None:
        record = self._manager.get(task_id)
        if record is None:
            return
        if not record.is_terminal and record.cancellable:
            self._manager.cancel(task_id)
        elif record.status == "completed" and record.output_path:
            self._open_output_path(record.output_path)

    def _upsert_row(self, record: BackgroundTaskRecord) -> None:
        row = self._row_by_task_id.get(record.task_id)
        if row is None:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self._row_by_task_id[record.task_id] = row

        self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(record.title))
        self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(record.category))
        self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(record.status.upper()))
        self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{record.progress}%"))

        detail = record.message
        if record.is_terminal:
            detail = f"{detail} ({record.elapsed_seconds:.1f}s)"
        self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(detail))

        action_btn = self.table.cellWidget(row, 5)
        if not isinstance(action_btn, QtWidgets.QPushButton):
            action_btn = QtWidgets.QPushButton("Cancel", self.table)
            tid = record.task_id
            action_btn.clicked.connect(
                lambda _checked=False, t=tid: self._on_row_action_clicked(t)
            )
            self.table.setCellWidget(row, 5, action_btn)
        can_cancel = (not record.is_terminal) and record.cancellable
        can_open = bool(
            record.status == "completed"
            and record.output_path
            and Path(record.output_path).expanduser().exists()
        )
        if can_cancel:
            action_btn.setEnabled(True)
            action_btn.setText("Cancel")
        elif can_open:
            action_btn.setEnabled(True)
            action_btn.setText("Open Folder")
        else:
            action_btn.setEnabled(False)
            action_btn.setText("Done")

    def _refresh_summary(self) -> None:
        records = self._manager.records()
        active = sum(1 for r in records if not r.is_terminal)
        if active > 0:
            self.summary_label.setText(
                f"{active} active task(s), {len(records)} total."
            )
        elif records:
            self.summary_label.setText(f"All tasks finished ({len(records)} recorded).")
        else:
            self.summary_label.setText("No active background tasks.")
        self.cancel_all_btn.setEnabled(active > 0)
        self.clear_btn.setEnabled(any(r.is_terminal for r in records))


class BackgroundTasksDock(QtWidgets.QDockWidget):
    """Dock widget exposing BackgroundTasksWidget inside AnnolidWindow."""

    def __init__(
        self,
        manager: BackgroundTaskManager,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__("Background Tasks", parent)
        self.setObjectName("BackgroundTasksDock")
        self.setAllowedAreas(
            QtCore.Qt.BottomDockWidgetArea
            | QtCore.Qt.RightDockWidgetArea
            | QtCore.Qt.LeftDockWidgetArea
        )
        self.widget_panel = BackgroundTasksWidget(manager, parent=self)
        self.setWidget(self.widget_panel)
