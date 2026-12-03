from __future__ import annotations

import subprocess
import sys
from typing import Optional

import psutil
from qtpy import QtCore, QtGui
from qtpy.QtWidgets import QApplication, QDialog, QLabel, QPushButton, QVBoxLayout

from annolid.gui.qt_threads import (
    GuiThreadBridge,
    attach_worker_to_thread,
    retire_thread,
)
from annolid.utils.devices import get_device
from annolid.version import get_version


def get_annolid_version():
    return get_version()


def get_conda_version():
    # Retrieve Conda version using subprocess
    try:
        result = subprocess.check_output(
            ["conda", "--version"], universal_newlines=True, timeout=5
        )
        return result.strip()
    except Exception:
        return "N/A"


def get_conda_env():
    # Retrieve Conda environment name using subprocess
    try:
        result = subprocess.check_output(
            ["conda", "info", "--envs"], universal_newlines=True, timeout=5
        )
        env_lines = result.strip().split("\n")
        current_env_line = [line for line in env_lines if "*" in line][0]
        parts = current_env_line.split()
        if not parts:
            return "N/A"
        if parts[0] != "*":
            return parts[0]
        return parts[1] if len(parts) > 1 else "N/A"
    except Exception:
        return "N/A"


class _CondaInfoWorker(QtCore.QObject):
    """Query Conda version and active environment off the GUI thread."""

    resultReady = QtCore.Signal(str, str)
    finished = QtCore.Signal()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            conda_version = str(get_conda_version())
        except Exception:
            conda_version = "N/A"
        try:
            conda_env = str(get_conda_env())
        except Exception:
            conda_env = "N/A"
        self.resultReady.emit(conda_version, conda_env)
        self.finished.emit()


class SystemInfoDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("System Information")
        self.setMinimumWidth(400)
        self.setMinimumHeight(300)
        self._conda_thread: Optional[QtCore.QThread] = None
        self._conda_worker: Optional[_CondaInfoWorker] = None
        self._conda_bridge: Optional[GuiThreadBridge] = None
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)
        self.init_ui()

    def init_ui(self):
        # Application-specific information
        self.annolid_version_label = QLabel(f"AnnoLid Version: {get_annolid_version()}")
        self.device_label = QLabel(f"Device: {get_device()}")
        try:
            import torch  # type: ignore

            pytorch_version = torch.__version__
        except ImportError:
            pytorch_version = "not installed"
        self.pytorch_version_label = QLabel(f"PyTorch Version: {pytorch_version}")

        # Python, Conda, and environment information
        self.python_version_label = QLabel(f"Python Version: {sys.version.split()[0]}")
        self.conda_version_label = QLabel("Conda Version: Checking...")
        self.conda_env_label = QLabel("Conda Environment: Checking...")

        # System information
        self.os_label = QLabel()
        self.cpu_label = QLabel()
        self.memory_label = QLabel()
        self.disk_label = QLabel()

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_info)

        self.layout.addWidget(self.annolid_version_label)
        self.layout.addWidget(self.device_label)
        self.layout.addWidget(self.pytorch_version_label)
        self.layout.addWidget(self.python_version_label)
        self.layout.addWidget(self.conda_version_label)
        self.layout.addWidget(self.conda_env_label)
        self.layout.addWidget(QLabel("Operating System:"))
        self.layout.addWidget(self.os_label)
        self.layout.addWidget(QLabel("CPU:"))
        self.layout.addWidget(self.cpu_label)
        self.layout.addWidget(QLabel("Memory:"))
        self.layout.addWidget(self.memory_label)
        self.layout.addWidget(QLabel("Disk Space:"))
        self.layout.addWidget(self.disk_label)
        self.layout.addWidget(self.refresh_button)

        self.refresh_info()
        self._start_conda_info_probe()

    def _start_conda_info_probe(self) -> None:
        self._retire_conda_probe(wait_ms=0)
        worker = _CondaInfoWorker()
        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=lambda w=worker: self._clear_conda_probe_refs(w),
        )
        bridge.connect(worker.resultReady, self._on_conda_info_ready, arity=2)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        self._conda_worker = worker
        self._conda_thread = thread
        self._conda_bridge = bridge
        thread.start()

    def _on_conda_info_ready(self, conda_version: str, conda_env: str) -> None:
        self.conda_version_label.setText(f"Conda Version: {conda_version}")
        self.conda_env_label.setText(f"Conda Environment: {conda_env}")

    def _clear_conda_probe_refs(self, worker: _CondaInfoWorker) -> None:
        if self._conda_worker is worker:
            self._conda_worker = None
            self._conda_thread = None
            self._conda_bridge = None

    def _retire_conda_probe(self, *, wait_ms: int = 0) -> None:
        thread = self._conda_thread
        worker = self._conda_worker
        bridge = self._conda_bridge
        self._conda_thread = None
        self._conda_worker = None
        self._conda_bridge = None
        retire_thread(thread, worker, bridge=bridge, wait_ms=wait_ms)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._retire_conda_probe(wait_ms=0)
        super().closeEvent(event)

    def refresh_info(self):
        self.os_label.setText(sys.platform)
        self.cpu_label.setText(f"{psutil.cpu_count()} cores")
        self.memory_label.setText(f"{psutil.virtual_memory().total / (1024**3):.2f} GB")
        partitions = psutil.disk_partitions()
        disk_info = ""
        for partition in partitions:
            try:
                usage = psutil.disk_usage(partition.mountpoint)
                disk_info += (
                    f"{partition.device} - Total: {usage.total / (1024**3):.2f} GB"
                )
                disk_info += f"Used: {usage.used / (1024**3):.2f} GB\n"
            except Exception as e:
                print(f"Error retrieving disk usage for {partition.mountpoint}: {e}")
        self.disk_label.setText(disk_info)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    dialog = SystemInfoDialog()
    dialog.exec_()
