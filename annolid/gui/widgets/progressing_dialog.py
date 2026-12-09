from __future__ import annotations

import logging
import threading

from qtpy import QtCore as qtc
from qtpy import QtWidgets as qtw

from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)

logger = logging.getLogger(__name__)


class Runner(qtc.QObject):
    running = qtc.Signal(int, str)
    error = qtc.Signal(str)
    finished = qtc.Signal()

    def __init__(self, long_job_gen):
        self.long_job_gen = long_job_gen
        self._cancel_event = threading.Event()
        super(Runner, self).__init__()

    def cancel(self) -> None:
        self._cancel_event.set()

    @qtc.Slot(str)
    def run(self, _trigger: str = "") -> None:
        try:
            for lj, content in self.long_job_gen:
                if self._cancel_event.is_set():
                    break
                self.running.emit(int(lj), str(content))
        except Exception as exc:
            logger.exception("ProgressingWindow background job failed")
            self.error.emit(str(exc) or exc.__class__.__name__)
        finally:
            self.finished.emit()


class ProgressingWindow(qtw.QDialog):
    running_submitted = qtc.Signal(str)

    def __init__(self, long_job_gen):
        super(ProgressingWindow, self).__init__()
        qbtn = qtw.QDialogButtonBox.Ok | qtw.QDialogButtonBox.Cancel
        self.buttonbox = qtw.QDialogButtonBox(qbtn)
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)

        self.long_job_gen = long_job_gen
        self.setWindowTitle("Background Running Jobs")
        layout = qtw.QFormLayout()

        self.run_btn = qtw.QPushButton("Clear Contents", clicked=self.clear_running)
        self.progress_bar = qtw.QProgressBar(self)

        self.results = qtw.QTableWidget(0, 2)
        self.results.setHorizontalHeaderLabels(["percentage", "content"])
        self.results.horizontalHeader().setSectionResizeMode(qtw.QHeaderView.Stretch)
        self.results.setSizePolicy(qtw.QSizePolicy.Expanding, qtw.QSizePolicy.Expanding)

        layout.addRow(qtw.QLabel("Job running status"))
        layout.addRow(self.progress_bar)
        layout.addRow("Clear button", self.run_btn)
        layout.addRow(self.results)
        layout.addRow(self.buttonbox)
        self.setLayout(layout)

        self.runner: Runner | None = Runner(self.long_job_gen)
        self.runner_thread: qtc.QThread | None = configure_worker_thread_stack(
            qtc.QThread()
        )
        self.runner.running.connect(self.add_job_to_table, qtc.Qt.QueuedConnection)
        self.runner.running.connect(self.progress_bar.setValue, qtc.Qt.QueuedConnection)
        self.runner.error.connect(self._on_runner_error, qtc.Qt.QueuedConnection)
        self.runner.finished.connect(self.runner_thread.quit, qtc.Qt.DirectConnection)
        self.running_submitted.connect(self.runner.run, qtc.Qt.QueuedConnection)

        self.runner.moveToThread(self.runner_thread)
        anchor_thread(
            self.runner_thread,
            self.runner,
            on_finished=lambda t=self.runner_thread: self._clear_runner_refs(t),
        )
        self.runner_thread.start(priority=qtc.QThread.IdlePriority)
        self.running_submitted.emit("started")

        self.show()

    def _clear_runner_refs(self, target_thread: qtc.QThread) -> None:
        if self.runner_thread is target_thread:
            self.runner_thread = None
            self.runner = None

    def stop_runner(self, wait_ms: int = 1000) -> None:
        runner = self.runner
        thread = self.runner_thread
        self.runner = None
        self.runner_thread = None
        if runner is not None:
            runner.cancel()
        retire_thread(
            thread,
            runner,
            wait_ms=wait_ms,
            delete_later=True,
            error_context="Failed stopping ProgressingWindow runner thread",
        )

    def done(self, result: int) -> None:
        self.stop_runner()
        super().done(result)

    def closeEvent(self, event) -> None:
        self.stop_runner()
        super().closeEvent(event)

    def clear_running(self):
        try:
            while self.results.rowCount() > 0:
                self.results.removeRow(0)
        except RuntimeError:
            return

    @qtc.Slot(str)
    def _on_runner_error(self, message: str) -> None:
        try:
            row = self.results.rowCount()
            self.results.insertRow(row)
            self.results.setItem(row, 0, qtw.QTableWidgetItem("Error"))
            self.results.setItem(row, 1, qtw.QTableWidgetItem(str(message)))
        except RuntimeError:
            logger.debug(
                "Ignored ProgressingWindow error update after dialog teardown: %s",
                message,
            )

    @qtc.Slot(int, str)
    def add_job_to_table(self, percent, content):
        try:
            row = self.results.rowCount()
            self.results.insertRow(row)
            self.results.setItem(row, 0, qtw.QTableWidgetItem(f"{str(percent)}%"))
            self.results.setItem(row, 1, qtw.QTableWidgetItem(str(content)))
            if self.results.rowCount() >= 100:
                self.clear_running()
        except RuntimeError:
            logger.debug("Ignored ProgressingWindow row update after dialog teardown.")
