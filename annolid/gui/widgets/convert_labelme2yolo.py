from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui
from qtpy.QtCore import Qt, QThread, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.gui.theme import semantic_color

logger = logging.getLogger(__name__)


def _resolve_path_safe(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    try:
        return path.resolve()
    except OSError:
        return path


class YOLOConverterWorker(QThread):
    progress = Signal(int)
    message = Signal(str)
    error = Signal(str)
    conversion_done = Signal(bool, str)

    def __init__(
        self,
        json_dir,
        val_size,
        test_size,
        pose_schema_path=None,
        include_visibility=False,
        *,
        output_dir=None,
        recursive: bool = True,
    ):
        super().__init__()
        self.json_dir = str(json_dir)
        self.val_size = float(val_size)
        self.test_size = float(test_size)
        self.pose_schema_path = pose_schema_path
        self.include_visibility = bool(include_visibility)
        self.output_dir = str(output_dir).strip() if output_dir else None
        self.recursive = bool(recursive)
        self.had_error: bool = False

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            self.progress.emit(10)
            self.message.emit("Starting conversion...")
            from annolid.annotation.labelme2yolo import Labelme2YOLO

            converter = Labelme2YOLO(
                self.json_dir,
                pose_schema_path=self.pose_schema_path,
                include_visibility=self.include_visibility,
                recursive=self.recursive,
                output_dir=self.output_dir,
            )
            converter.convert(val_size=self.val_size, test_size=self.test_size)
            if self.isInterruptionRequested():
                return
            self.progress.emit(100)
            self.message.emit("Conversion successful!")
            self.conversion_done.emit(True, "YOLO dataset created successfully.")
        except Exception as e:
            self.had_error = True
            if self.isInterruptionRequested():
                return
            msg = str(e)
            self.error.emit(msg)
            self.conversion_done.emit(False, msg)


class YOLOConverterWidget(QDialog):
    def __init__(self, parent=None):
        super(YOLOConverterWidget, self).__init__(parent)
        self.worker: Optional[YOLOConverterWorker] = None
        self._message_tone: str = "muted"

        # Layout
        self.setWindowTitle("LabelMe to YOLO Converter")
        self.layout = QVBoxLayout()

        # Widgets for folder selection
        self.json_dir_label = QLabel("Select JSON Directory:")
        self.json_dir_input = QLineEdit()
        self.json_dir_input.setPlaceholderText(
            "Folder containing LabelMe *.json or *_annotations.ndjson"
        )
        self.browse_button = QPushButton("Browse")
        self.browse_button.clicked.connect(self.select_json_directory)

        self.layout.addWidget(self.json_dir_label)
        self.layout.addWidget(self.json_dir_input)
        self.layout.addWidget(self.browse_button)

        self.recursive_checkbox = QCheckBox("Search subdirectories recursively")
        self.recursive_checkbox.setChecked(True)
        self.layout.addWidget(self.recursive_checkbox)

        # Optional output directory
        self.output_dir_label = QLabel("Output Directory (optional):")
        self.output_dir_input = QLineEdit()
        self.output_dir_input.setPlaceholderText(
            "Optional (defaults to <json_dir>/YOLO_dataset)"
        )
        self.output_dir_browse = QPushButton("Browse Output")
        self.output_dir_browse.clicked.connect(self.select_output_directory)
        self.layout.addWidget(self.output_dir_label)
        self.layout.addWidget(self.output_dir_input)
        self.layout.addWidget(self.output_dir_browse)

        # Optional pose schema selector (for flip_idx + keypoint order)
        self.pose_schema_label = QLabel("Pose schema (optional):")
        self.pose_schema_input = QLineEdit()
        self.pose_schema_input.setPlaceholderText("pose_schema.json (or .yaml)")
        self.pose_schema_browse = QPushButton("Browse")
        self.pose_schema_browse.clicked.connect(self.select_pose_schema_file)
        self.layout.addWidget(self.pose_schema_label)
        self.layout.addWidget(self.pose_schema_input)
        self.layout.addWidget(self.pose_schema_browse)

        self.include_visibility_checkbox = QCheckBox(
            "Include keypoint visibility (kpt_shape: Kx3)"
        )
        self.include_visibility_checkbox.setChecked(True)
        self.layout.addWidget(self.include_visibility_checkbox)

        # Validation and test size inputs
        self.val_size_label = QLabel("Validation Size (0.0 to <1.0):")
        self.val_size_input = QLineEdit("0.1")  # Default value is 10%
        self.test_size_label = QLabel("Test Size (0.0 to <1.0):")
        self.test_size_input = QLineEdit("0.1")  # Default value is 10%

        self.layout.addWidget(self.val_size_label)
        self.layout.addWidget(self.val_size_input)
        self.layout.addWidget(self.test_size_label)
        self.layout.addWidget(self.test_size_input)

        # Convert button
        self.convert_button = QPushButton("Convert to YOLO Format")
        self.convert_button.clicked.connect(self.run_conversion)
        self.layout.addWidget(self.convert_button)

        # Progress bar and message label
        self.progress_bar = QProgressBar()
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.progress_bar)

        self.message_label = QLabel("")
        self.message_label.setWordWrap(True)
        self._apply_message_tone("muted")
        self.layout.addWidget(self.message_label)

        self.setLayout(self.layout)

    def _apply_message_tone(self, tone: str) -> None:
        self._message_tone = tone
        self.message_label.setStyleSheet(f"color: {semantic_color(tone, widget=self)};")

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.StyleChange):
            self._apply_message_tone(self._message_tone)

    def select_json_directory(self):
        """Open a file dialog to select the directory containing JSON files."""
        start = self.json_dir_input.text().strip() or os.path.expanduser("~")
        json_dir = QFileDialog.getExistingDirectory(
            self, "Select JSON Directory", start
        )
        if json_dir:
            self.json_dir_input.setText(json_dir)
            if not self.pose_schema_input.text().strip():
                found = find_pose_schema_in_dir(json_dir)
                if found is not None:
                    self.pose_schema_input.setText(str(found))

    def select_output_directory(self):
        """Open a file dialog to choose an optional YOLO output directory."""
        start = (
            self.output_dir_input.text().strip()
            or self.json_dir_input.text().strip()
            or os.path.expanduser("~")
        )
        out_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", start
        )
        if out_dir:
            self.output_dir_input.setText(out_dir)

    def select_pose_schema_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select pose schema file",
            self.pose_schema_input.text().strip()
            or self.json_dir_input.text().strip()
            or os.path.expanduser("~"),
            "Pose schema (*.json *.yaml *.yml);;All files (*)",
        )
        if path:
            self.pose_schema_input.setText(path)

    def _retire_worker(self, wait_ms: int = 500) -> None:
        worker = self.worker
        self.worker = None
        if worker is None:
            return
        for sig, slot in (
            (worker.conversion_done, self._on_conversion_done),
            (worker.progress, self.progress_bar.setValue),
            (worker.message, self.message_label.setText),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "YOLO converter worker signal already disconnected",
                    exc_info=True,
                )
        worker.requestInterruption()
        retire_thread(worker, wait_ms=wait_ms)

    def run_conversion(self):
        """Validate inputs and run the LabelMe to YOLO conversion in a worker thread."""
        json_dir = self.json_dir_input.text().strip()
        output_dir = self.output_dir_input.text().strip() or None
        val_size_raw = self.val_size_input.text().strip()
        test_size_raw = self.test_size_input.text().strip()
        pose_schema_path = self.pose_schema_input.text().strip() or None
        include_visibility = bool(self.include_visibility_checkbox.isChecked())
        recursive = bool(self.recursive_checkbox.isChecked())

        if not json_dir or not os.path.isdir(os.path.expanduser(json_dir)):
            QMessageBox.warning(self, "Error", "Please select a valid JSON directory.")
            return

        src_resolved = _resolve_path_safe(json_dir)
        if output_dir is not None:
            out_resolved = _resolve_path_safe(output_dir)
            if out_resolved == src_resolved or out_resolved in src_resolved.parents:
                QMessageBox.warning(
                    self,
                    "Error",
                    "Output directory cannot be the same as or a parent of the JSON directory.",
                )
                return

        try:
            val_size = float(val_size_raw)
            test_size = float(test_size_raw)
            if (
                not (0.0 <= val_size < 1.0)
                or not (0.0 <= test_size < 1.0)
                or (val_size + test_size) >= 1.0
            ):
                raise ValueError(
                    "Validation and test sizes must each be in [0.0, 1.0) and sum to less than 1.0."
                )
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Error",
                str(exc)
                if "sum to less than 1.0" in str(exc)
                else "Please enter valid numbers in [0.0, 1.0) with val_size + test_size < 1.0.",
            )
            return

        if pose_schema_path and not os.path.isfile(
            os.path.expanduser(pose_schema_path)
        ):
            QMessageBox.warning(self, "Error", "Pose schema file does not exist.")
            return

        self.convert_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self._apply_message_tone("muted")
        self.message_label.setText("Starting conversion...")

        self._retire_worker(wait_ms=200)
        worker = configure_worker_thread_stack(
            YOLOConverterWorker(
                str(src_resolved),
                val_size,
                test_size,
                pose_schema_path=(
                    str(_resolve_path_safe(pose_schema_path))
                    if pose_schema_path
                    else None
                ),
                include_visibility=include_visibility,
                output_dir=str(_resolve_path_safe(output_dir)) if output_dir else None,
                recursive=recursive,
            )
        )
        anchor_thread(worker)
        worker.conversion_done.connect(
            self._on_conversion_done, QtCore.Qt.QueuedConnection
        )
        worker.progress.connect(self.progress_bar.setValue, QtCore.Qt.QueuedConnection)
        worker.message.connect(self.message_label.setText, QtCore.Qt.QueuedConnection)
        self.worker = worker
        worker.start()

    def _on_conversion_done(self, success: bool, message: str) -> None:
        self.worker = None
        if success:
            self.on_conversion_finished()
        else:
            self.on_conversion_error(message)

    def on_conversion_finished(self):
        self.convert_button.setEnabled(True)
        self._apply_message_tone("success")
        self.message_label.setText("YOLO dataset created successfully.")
        QMessageBox.information(self, "Success", "YOLO dataset created successfully.")
        self.close()

    def on_conversion_error(self, error_message):
        self.convert_button.setEnabled(True)
        self.progress_bar.setValue(0)
        self._apply_message_tone("error")
        self.message_label.setText(f"Error: {error_message}")
        QMessageBox.critical(self, "Error", f"An error occurred: {error_message}")

    def reject(self) -> None:
        self._retire_worker(wait_ms=500)
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._retire_worker(wait_ms=500)
        super().closeEvent(event)
