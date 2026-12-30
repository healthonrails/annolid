"""Inference Wizard - Streamlined inference/tracking workflow.

A QWizard-based interface that guides users through model selection,
video/segment configuration, and inference execution with progress
monitoring.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, ClassVar, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from annolid.gui.widgets.yolo_training_ui_shared import (
    infer_yolo_task,
    parse_yolo_weight_spec,
    populate_yolo_device_combo,
    task_key_to_label,
    yolo_registry_weight_configs,
)
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger
from annolid.yolo import discover_yolo_checkpoints


class SelectModelPage(QtWidgets.QWizardPage):
    """Page 1: Select the trained model for inference."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Select Model")
        self.setSubTitle(
            "Choose the trained model to use for inference. "
            "You can use YOLO, DINO KPSEG, or Detectron2 models."
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Model type selection
        type_group = QtWidgets.QGroupBox("Model Type")
        type_layout = QtWidgets.QVBoxLayout(type_group)

        self.type_group = QtWidgets.QButtonGroup(self)

        types = [
            ("yolo", "🚀 YOLO", "Ultralytics YOLO models (.pt files)"),
            ("dino_kpseg", "🦕 DINO KPSEG", "DINO keypoint/segmentation checkpoints"),
            ("detectron2", "🎭 Detectron2", "Detectron2 models (.pth files)"),
            ("predictions", "📊 Predictions CSV", "Apply existing prediction results"),
        ]

        for i, (type_id, label, description) in enumerate(types):
            row = QtWidgets.QHBoxLayout()
            radio = QtWidgets.QRadioButton(label)
            radio.setObjectName(type_id)
            self.type_group.addButton(radio, i)
            row.addWidget(radio)
            desc_label = QtWidgets.QLabel(description)
            desc_label.setStyleSheet("color: gray;")
            row.addWidget(desc_label)
            row.addStretch()
            type_layout.addLayout(row)

        # Select YOLO by default
        self.type_group.button(0).setChecked(True)
        self.type_group.buttonClicked.connect(self._on_type_changed)

        layout.addWidget(type_group)

        # Model file selection
        file_group = QtWidgets.QGroupBox("Model File")
        file_layout = QtWidgets.QVBoxLayout(file_group)

        # Quick-pick YOLO trained runs & built-in presets
        self.yolo_quick_row = QtWidgets.QWidget()
        quick_layout = QtWidgets.QHBoxLayout(self.yolo_quick_row)
        quick_layout.setContentsMargins(0, 0, 0, 0)
        quick_layout.addWidget(QtWidgets.QLabel("Quick pick:"))
        self.yolo_quick_combo = QtWidgets.QComboBox()
        self._populate_yolo_quick_combo()
        self.yolo_quick_combo.currentIndexChanged.connect(self._on_yolo_quick_selected)
        quick_layout.addWidget(self.yolo_quick_combo, 1)
        file_layout.addWidget(self.yolo_quick_row)

        model_layout = QtWidgets.QHBoxLayout()
        self.model_edit = QtWidgets.QLineEdit()
        self.model_edit.setPlaceholderText(
            "Select trained model file or YOLO weight (e.g. best.pt, yolo11n-seg.pt)"
        )
        self.model_edit.textChanged.connect(self._validate_model)
        model_layout.addWidget(self.model_edit, 1)

        self.browse_btn = QtWidgets.QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._browse_model)
        model_layout.addWidget(self.browse_btn)
        file_layout.addLayout(model_layout)

        # Model info
        self.model_info = QtWidgets.QLabel("")
        self.model_info.setStyleSheet("color: gray;")
        file_layout.addWidget(self.model_info)

        layout.addWidget(file_group)

        # Config file (for Detectron2)
        self.config_group = QtWidgets.QGroupBox("Configuration File (Optional)")
        config_layout = QtWidgets.QHBoxLayout(self.config_group)
        self.config_edit = QtWidgets.QLineEdit()
        self.config_edit.setPlaceholderText("Select config.yaml (for Detectron2)")
        config_layout.addWidget(self.config_edit, 1)
        config_browse = QtWidgets.QPushButton("Browse…")
        config_browse.clicked.connect(self._browse_config)
        config_layout.addWidget(config_browse)
        self.config_group.setVisible(False)
        layout.addWidget(self.config_group)

        # Recent models
        recent_group = QtWidgets.QGroupBox("Recent Models")
        recent_layout = QtWidgets.QVBoxLayout(recent_group)
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setMaximumHeight(100)
        self.recent_list.itemClicked.connect(self._select_recent)
        recent_layout.addWidget(self.recent_list)
        layout.addWidget(recent_group)

        layout.addStretch()

        self.registerField("modelPath*", self.model_edit)

    def _populate_yolo_quick_combo(self) -> None:
        self.yolo_quick_combo.blockSignals(True)
        try:
            self.yolo_quick_combo.clear()
            self.yolo_quick_combo.addItem("— Select trained run or preset —", "")
            seen: set[str] = set()
            try:
                for ckpt in discover_yolo_checkpoints(limit=8):
                    p = str(ckpt.path)
                    if p in seen:
                        continue
                    seen.add(p)
                    self.yolo_quick_combo.addItem(f"Trained: {ckpt.display_name}", p)
            except Exception as exc:
                logger.debug("Failed discovering trained YOLO checkpoints: %s", exc)
            try:
                from annolid.services.model_zoo import discover_installed_zoo_weights

                for st in discover_installed_zoo_weights(backend="yolo"):
                    if st.primary_weight_path is None:
                        continue
                    p = str(st.primary_weight_path)
                    if p in seen:
                        continue
                    seen.add(p)
                    self.yolo_quick_combo.addItem(f"Model Zoo: {st.entry.name}", p)
            except Exception as exc:
                logger.debug(
                    "Failed discovering installed YOLO Model Zoo weights: %s", exc
                )
            if seen:
                self.yolo_quick_combo.insertSeparator(self.yolo_quick_combo.count())
            for cfg in yolo_registry_weight_configs(include_yoloe=True):
                wf = str(cfg.weight_file).strip()
                if not wf or wf.lower() in seen:
                    continue
                seen.add(wf.lower())
                self.yolo_quick_combo.addItem(f"Preset: {cfg.display_name} ({wf})", wf)
        finally:
            self.yolo_quick_combo.blockSignals(False)

    def _on_yolo_quick_selected(self) -> None:
        val = str(self.yolo_quick_combo.currentData() or "").strip()
        if val:
            self.model_edit.setText(val)

    def _on_type_changed(self, button: QtWidgets.QAbstractButton) -> None:
        model_type = button.objectName()
        self.config_group.setVisible(model_type == "detectron2")
        self.yolo_quick_row.setVisible(model_type == "yolo")
        self._validate_model()
        self.completeChanged.emit()

    def _browse_model(self) -> None:
        model_type = self.get_model_type()

        if model_type == "yolo":
            filter_str = "YOLO Models (*.pt *.onnx *.engine *.mlpackage);;All Files (*)"
        elif model_type == "dino_kpseg":
            filter_str = "Checkpoints (*.pt *.pth *.ckpt);;All Files (*)"
        elif model_type == "detectron2":
            filter_str = "Detectron2 Models (*.pth);;All Files (*)"
        else:
            filter_str = "CSV Files (*.csv);;All Files (*)"

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Model", "", filter_str
        )
        if path:
            self.model_edit.setText(path)

    def _browse_config(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Config", "", "Config Files (*.yaml *.yml);;All Files (*)"
        )
        if path:
            self.config_edit.setText(path)

    def _is_valid_yolo_preset_name(self, value: str) -> bool:
        if self.get_model_type() != "yolo":
            return False
        text = str(value or "").strip()
        if not text or "/" in text or "\\" in text:
            return False
        if parse_yolo_weight_spec(text) is not None:
            return True
        low = text.lower()
        return low.startswith("yolo") and low.endswith(".pt")

    def _is_supported_model_path(self, candidate: Path) -> bool:
        if candidate.is_file():
            return True
        if self.get_model_type() == "yolo" and candidate.is_dir():
            from annolid.yolo import is_exported_yolo_model

            return is_exported_yolo_model(candidate)
        return False

    def _validate_model(self) -> None:
        path = self.model_edit.text().strip()
        if not path:
            self.model_info.setText("")
            return

        candidate = Path(path).expanduser()
        if candidate.exists():
            if not self._is_supported_model_path(candidate):
                msg = (
                    "❌ Selected folder is not an exported YOLO model"
                    if self.get_model_type() == "yolo"
                    else "❌ Expected a model file, not a folder"
                )
                self.model_info.setText(msg)
                self.model_info.setStyleSheet("color: red;")
            else:
                if candidate.is_dir():
                    total_bytes = sum(
                        f.stat().st_size for f in candidate.rglob("*") if f.is_file()
                    )
                    size = total_bytes / (1024 * 1024)
                else:
                    size = candidate.stat().st_size / (1024 * 1024)
                extra = ""
                if self.get_model_type() == "yolo":
                    task = infer_yolo_task(str(candidate))
                    if task:
                        extra = f" • {task_key_to_label(task) or task}"
                self.model_info.setText(f"✓ Model found ({size:.1f} MB{extra})")
                self.model_info.setStyleSheet("color: green;")
        elif self._is_valid_yolo_preset_name(path):
            task = infer_yolo_task(path)
            task_hint = f" ({task_key_to_label(task) or task})" if task else ""
            self.model_info.setText(
                f"✓ Ultralytics pretrained weight{task_hint} (will auto-download if not cached)"
            )
            self.model_info.setStyleSheet("color: green;")
        else:
            self.model_info.setText("❌ File not found")
            self.model_info.setStyleSheet("color: red;")

        self.completeChanged.emit()

    def _select_recent(self, item: QtWidgets.QListWidgetItem) -> None:
        path = item.data(Qt.UserRole) or item.text()
        self.model_edit.setText(str(path))

    def isComplete(self) -> bool:
        path = self.model_edit.text().strip()
        if not path:
            return False
        candidate = Path(path).expanduser()
        return self._is_supported_model_path(
            candidate
        ) or self._is_valid_yolo_preset_name(path)

    def get_model_type(self) -> str:
        checked = self.type_group.checkedButton()
        return checked.objectName() if checked else "yolo"

    def get_model_path(self) -> str:
        return self.model_edit.text().strip()

    def get_config_path(self) -> Optional[str]:
        path = self.config_edit.text().strip()
        return path if path else None

    def set_recent_models(self, models: List[str]) -> None:
        self.recent_list.clear()
        seen: set[str] = set()
        for m in models:
            raw = str(m or "").strip()
            if not raw or raw in seen:
                continue
            p = Path(raw).expanduser()
            if not p.exists():
                continue
            seen.add(raw)
            parent_hint = (
                p.parent.parent.name if p.parent.name == "weights" else p.parent.name
            )
            label = f"{parent_hint}/{p.name}" if parent_hint else p.name
            item = QtWidgets.QListWidgetItem(label)
            item.setData(Qt.UserRole, str(p))
            item.setToolTip(str(p))
            self.recent_list.addItem(item)
            if self.recent_list.count() >= 8:
                break


class SelectVideosPage(QtWidgets.QWizardPage):
    """Page 2: Select videos to process."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Select Videos")
        self.setSubTitle(
            "Choose the videos to run inference on. You can select multiple "
            "videos or an entire folder."
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Input mode selection
        mode_layout = QtWidgets.QHBoxLayout()
        self.mode_group = QtWidgets.QButtonGroup(self)

        self.single_video_radio = QtWidgets.QRadioButton("Single Video")
        self.single_video_radio.setChecked(True)
        self.mode_group.addButton(self.single_video_radio, 0)
        mode_layout.addWidget(self.single_video_radio)

        self.multi_video_radio = QtWidgets.QRadioButton("Multiple Videos")
        self.mode_group.addButton(self.multi_video_radio, 1)
        mode_layout.addWidget(self.multi_video_radio)

        self.folder_radio = QtWidgets.QRadioButton("Folder of Videos")
        self.mode_group.addButton(self.folder_radio, 2)
        mode_layout.addWidget(self.folder_radio)

        mode_layout.addStretch()
        self.mode_group.buttonClicked.connect(self._on_mode_changed)
        layout.addLayout(mode_layout)

        # Stack for different input modes
        self.input_stack = QtWidgets.QStackedWidget()

        # Single video input
        single_widget = QtWidgets.QWidget()
        single_layout = QtWidgets.QVBoxLayout(single_widget)
        single_layout.setContentsMargins(0, 0, 0, 0)

        single_file_layout = QtWidgets.QHBoxLayout()
        self.single_video_edit = QtWidgets.QLineEdit()
        self.single_video_edit.setPlaceholderText("Select video file")
        self.single_video_edit.textChanged.connect(self.completeChanged)
        single_file_layout.addWidget(self.single_video_edit, 1)
        browse_single = QtWidgets.QPushButton("Browse…")
        browse_single.clicked.connect(self._browse_single_video)
        single_file_layout.addWidget(browse_single)
        single_layout.addLayout(single_file_layout)

        self.input_stack.addWidget(single_widget)

        # Multiple videos input
        multi_widget = QtWidgets.QWidget()
        multi_layout = QtWidgets.QVBoxLayout(multi_widget)
        multi_layout.setContentsMargins(0, 0, 0, 0)

        self.video_list = QtWidgets.QListWidget()
        self.video_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        multi_layout.addWidget(self.video_list, 1)

        multi_btn_layout = QtWidgets.QHBoxLayout()
        add_btn = QtWidgets.QPushButton("Add Videos…")
        add_btn.clicked.connect(self._add_videos)
        remove_btn = QtWidgets.QPushButton("Remove Selected")
        remove_btn.clicked.connect(self._remove_videos)
        multi_btn_layout.addWidget(add_btn)
        multi_btn_layout.addWidget(remove_btn)
        multi_btn_layout.addStretch()
        multi_layout.addLayout(multi_btn_layout)

        self.input_stack.addWidget(multi_widget)

        # Folder input
        folder_widget = QtWidgets.QWidget()
        folder_layout = QtWidgets.QVBoxLayout(folder_widget)
        folder_layout.setContentsMargins(0, 0, 0, 0)

        folder_file_layout = QtWidgets.QHBoxLayout()
        self.folder_edit = QtWidgets.QLineEdit()
        self.folder_edit.setPlaceholderText("Select folder containing videos")
        self.folder_edit.textChanged.connect(self._on_folder_changed)
        folder_file_layout.addWidget(self.folder_edit, 1)
        browse_folder = QtWidgets.QPushButton("Browse…")
        browse_folder.clicked.connect(self._browse_folder)
        folder_file_layout.addWidget(browse_folder)
        folder_layout.addLayout(folder_file_layout)

        self.folder_info = QtWidgets.QLabel("")
        self.folder_info.setStyleSheet("color: gray;")
        folder_layout.addWidget(self.folder_info)

        self.input_stack.addWidget(folder_widget)

        layout.addWidget(self.input_stack)

        # Segment options
        segment_group = QtWidgets.QGroupBox("Segment Options")
        segment_layout = QtWidgets.QVBoxLayout(segment_group)

        self.full_video_check = QtWidgets.QCheckBox("Process full video(s)")
        self.full_video_check.setChecked(True)
        self.full_video_check.stateChanged.connect(self._toggle_segment_options)
        segment_layout.addWidget(self.full_video_check)

        self.segment_container = QtWidgets.QWidget()
        seg_layout = QtWidgets.QFormLayout(self.segment_container)
        seg_layout.setContentsMargins(20, 0, 0, 0)

        self.start_frame_spin = QtWidgets.QSpinBox()
        self.start_frame_spin.setRange(0, 999999)
        self.start_frame_spin.setValue(0)
        self.start_frame_spin.valueChanged.connect(self.completeChanged)
        seg_layout.addRow("Start frame:", self.start_frame_spin)

        self.end_frame_spin = QtWidgets.QSpinBox()
        self.end_frame_spin.setRange(-1, 999999)
        self.end_frame_spin.setValue(-1)
        self.end_frame_spin.setSpecialValueText("End of video")
        self.end_frame_spin.valueChanged.connect(self.completeChanged)
        seg_layout.addRow("End frame:", self.end_frame_spin)

        self.segment_container.setVisible(False)
        segment_layout.addWidget(self.segment_container)

        layout.addWidget(segment_group)

        layout.addStretch()

    def _on_mode_changed(self, button: QtWidgets.QAbstractButton) -> None:
        idx = self.mode_group.id(button)
        self.input_stack.setCurrentIndex(idx)
        self.completeChanged.emit()

    def _toggle_segment_options(self, _state: int = 0) -> None:
        self.segment_container.setVisible(not self.full_video_check.isChecked())
        self.completeChanged.emit()

    def _browse_single_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if path:
            self.single_video_edit.setText(path)

    def _add_videos(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Videos",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        for f in files:
            existing = [
                self.video_list.item(i).text() for i in range(self.video_list.count())
            ]
            if f not in existing:
                self.video_list.addItem(f)
        self.completeChanged.emit()

    def _remove_videos(self) -> None:
        for item in self.video_list.selectedItems():
            self.video_list.takeItem(self.video_list.row(item))
        self.completeChanged.emit()

    def _browse_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Video Folder")
        if folder:
            self.folder_edit.setText(folder)

    def _on_folder_changed(self) -> None:
        path = self.folder_edit.text().strip()
        if path and Path(path).is_dir():
            extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
            count = sum(
                1 for f in Path(path).iterdir() if f.suffix.lower() in extensions
            )
            self.folder_info.setText(f"Found {count} video files")
        else:
            self.folder_info.setText("")
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        if not self.full_video_check.isChecked():
            start = self.start_frame_spin.value()
            end = self.end_frame_spin.value()
            if end >= 0 and end < start:
                return False
        mode = self.mode_group.checkedId()
        if mode == 0:  # Single
            path = self.single_video_edit.text().strip()
            return bool(path and Path(path).is_file())
        elif mode == 1:  # Multiple
            return self.video_list.count() > 0
        else:  # Folder
            return len(self.get_videos()) > 0

    def get_videos(self) -> List[str]:
        mode = self.mode_group.checkedId()
        if mode == 0:  # Single
            path = self.single_video_edit.text().strip()
            return [path] if path else []
        elif mode == 1:  # Multiple
            return [
                self.video_list.item(i).text() for i in range(self.video_list.count())
            ]
        else:  # Folder
            path = self.folder_edit.text().strip()
            if not path or not Path(path).is_dir():
                return []
            extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
            return [
                str(f) for f in Path(path).iterdir() if f.suffix.lower() in extensions
            ]

    def is_full_video(self) -> bool:
        return self.full_video_check.isChecked()

    def get_segment(self) -> Optional[tuple]:
        if self.full_video_check.isChecked():
            return None
        return (self.start_frame_spin.value(), self.end_frame_spin.value())

    def set_single_video(self, path: str) -> None:
        self.single_video_radio.setChecked(True)
        self.input_stack.setCurrentIndex(0)
        self.single_video_edit.setText(path)


class ConfigureInferencePage(QtWidgets.QWizardPage):
    """Page 3: Configure inference parameters."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Configure Inference")
        self.setSubTitle(
            "Set the inference parameters for running the model on your videos."
        )
        self.setCommitPage(True)

        self._settings = QtCore.QSettings("Annolid", "Annolid")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Detection settings
        detect_group = QtWidgets.QGroupBox("Detection Settings")
        detect_layout = QtWidgets.QFormLayout(detect_group)

        self.score_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.score_threshold_spin.setRange(0.01, 1.0)
        self.score_threshold_spin.setSingleStep(0.05)
        self.score_threshold_spin.setValue(0.25)
        detect_layout.addRow("Confidence threshold:", self.score_threshold_spin)

        self.top_k_spin = QtWidgets.QSpinBox()
        self.top_k_spin.setRange(1, 1000)
        self.top_k_spin.setValue(100)
        detect_layout.addRow("Max detections per frame:", self.top_k_spin)

        layout.addWidget(detect_group)

        # YOLO runtime & performance settings
        yolo_group = QtWidgets.QGroupBox("YOLO Runtime Settings")
        yolo_layout = QtWidgets.QFormLayout(yolo_group)
        self.yolo_group = yolo_group

        self.iou_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.iou_threshold_spin.setRange(0.05, 1.0)
        self.iou_threshold_spin.setSingleStep(0.05)
        self.iou_threshold_spin.setValue(0.70)
        yolo_layout.addRow("NMS IoU threshold:", self.iou_threshold_spin)

        self.imgsz_spin = QtWidgets.QSpinBox()
        self.imgsz_spin.setRange(0, 2048)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(640)
        self.imgsz_spin.setSpecialValueText("Model default")
        yolo_layout.addRow("Image size:", self.imgsz_spin)

        self.device_combo = QtWidgets.QComboBox()
        populate_yolo_device_combo(self.device_combo)
        yolo_layout.addRow("Device:", self.device_combo)

        self.batch_size_spin = QtWidgets.QSpinBox()
        self.batch_size_spin.setRange(1, 64)
        self.batch_size_spin.setValue(1)
        self.batch_size_spin.setToolTip(
            "Batch frames for faster GPU inference when object tracking is disabled."
        )
        yolo_layout.addRow("Frame batch size:", self.batch_size_spin)

        self.skip_existing_check = QtWidgets.QCheckBox(
            "Skip frames with existing annotations (resume)"
        )
        self.skip_existing_check.setChecked(True)
        yolo_layout.addRow("", self.skip_existing_check)

        layout.addWidget(yolo_group)

        # Tracking settings
        track_group = QtWidgets.QGroupBox("Tracking Settings")
        track_layout = QtWidgets.QFormLayout(track_group)

        self.enable_tracking_check = QtWidgets.QCheckBox("Enable object tracking")
        self.enable_tracking_check.setChecked(True)
        self.enable_tracking_check.toggled.connect(self._sync_tracking_batch_state)
        track_layout.addRow("", self.enable_tracking_check)

        self.tracker_combo = QtWidgets.QComboBox()
        self.tracker_combo.addItems(
            [
                "ByteTrack",
                "BoT-SORT",
                "CUTIE (Segmentation)",
            ]
        )
        track_layout.addRow("Tracker:", self.tracker_combo)
        self._sync_tracking_batch_state(True)

        layout.addWidget(track_group)

        # Output settings
        output_group = QtWidgets.QGroupBox("Output Settings")
        output_layout = QtWidgets.QFormLayout(output_group)

        dir_layout = QtWidgets.QHBoxLayout()
        self.output_dir_edit = QtWidgets.QLineEdit()
        self.output_dir_edit.setPlaceholderText("Output directory (optional)")
        dir_layout.addWidget(self.output_dir_edit, 1)
        browse_btn = QtWidgets.QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output)
        dir_layout.addWidget(browse_btn)
        output_layout.addRow("Output folder:", dir_layout)

        self.save_video_check = QtWidgets.QCheckBox("Save annotated video")
        self.save_video_check.setChecked(False)
        output_layout.addRow("", self.save_video_check)

        self.save_csv_check = QtWidgets.QCheckBox("Save tracking results as CSV")
        self.save_csv_check.setChecked(True)
        output_layout.addRow("", self.save_csv_check)

        self.save_labelme_check = QtWidgets.QCheckBox("Save as LabelMe annotations")
        self.save_labelme_check.setChecked(True)
        output_layout.addRow("", self.save_labelme_check)

        layout.addWidget(output_group)

        pose_group = QtWidgets.QGroupBox("Pose Settings")
        pose_layout = QtWidgets.QFormLayout(pose_group)

        self.save_pose_bbox_check = QtWidgets.QCheckBox(
            "Save pose bounding boxes (YOLO pose)"
        )
        self.save_pose_bbox_check.setChecked(
            self._settings.value("pose/save_bbox", True, type=bool)
        )
        self.save_pose_bbox_check.toggled.connect(self._persist_pose_bbox_setting)
        pose_layout.addRow("", self.save_pose_bbox_check)

        self.show_pose_edges_check = QtWidgets.QCheckBox("Show pose skeleton (edges)")
        self.show_pose_edges_check.setChecked(
            self._settings.value("pose/show_edges", True, type=bool)
        )
        self.show_pose_edges_check.toggled.connect(self._toggle_pose_edges_setting)
        pose_layout.addRow("", self.show_pose_edges_check)

        layout.addWidget(pose_group)

        dino_group = QtWidgets.QGroupBox("DINO KPSEG Settings")
        dino_layout = QtWidgets.QFormLayout(dino_group)
        self.dino_group = dino_group

        self.dino_tta_hflip_check = QtWidgets.QCheckBox("Enable horizontal flip TTA")
        self.dino_tta_hflip_check.setChecked(
            self._settings.value("dino_kpseg/tta_hflip", False, type=bool)
        )
        self.dino_tta_hflip_check.toggled.connect(self._persist_dino_settings)
        dino_layout.addRow("", self.dino_tta_hflip_check)

        self.dino_tta_merge_combo = QtWidgets.QComboBox()
        self.dino_tta_merge_combo.addItems(["mean", "max"])
        dino_merge = (
            str(
                self._settings.value("dino_kpseg/tta_merge", "mean", type=str) or "mean"
            )
            .strip()
            .lower()
        )
        merge_idx = self.dino_tta_merge_combo.findText(
            dino_merge if dino_merge in {"mean", "max"} else "mean"
        )
        self.dino_tta_merge_combo.setCurrentIndex(max(0, merge_idx))
        self.dino_tta_merge_combo.currentIndexChanged.connect(
            self._persist_dino_settings
        )
        dino_layout.addRow("TTA merge:", self.dino_tta_merge_combo)

        self.dino_min_score_spin = QtWidgets.QDoubleSpinBox()
        self.dino_min_score_spin.setRange(0.0, 1.0)
        self.dino_min_score_spin.setSingleStep(0.05)
        self.dino_min_score_spin.setDecimals(3)
        self.dino_min_score_spin.setValue(
            float(
                self._settings.value("dino_kpseg/min_keypoint_score", 0.0, type=float)
            )
        )
        self.dino_min_score_spin.valueChanged.connect(self._persist_dino_settings)
        dino_layout.addRow("Min keypoint score:", self.dino_min_score_spin)

        layout.addWidget(dino_group)

        colab_row = QtWidgets.QHBoxLayout()
        self.colab_btn = QtWidgets.QPushButton("Run on Google Colab…")
        self.colab_btn.setToolTip(
            "Open Google Colab Studio prefilled with this model, video, and inference settings"
        )
        self.colab_btn.clicked.connect(self._open_in_colab)
        colab_row.addWidget(self.colab_btn)
        colab_row.addStretch()
        layout.addLayout(colab_row)

        layout.addStretch()

    def _open_in_colab(self) -> None:
        wizard = self.wizard()
        if isinstance(wizard, InferenceWizard):
            wizard.request_colab_launch()

    def _browse_output(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if folder:
            self.output_dir_edit.setText(folder)

    def _persist_pose_bbox_setting(self, checked: bool) -> None:
        try:
            self._settings.setValue("pose/save_bbox", bool(checked))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed saving pose/save_bbox setting: %s", exc)

        wizard = self.wizard()
        parent = wizard.parent() if wizard is not None else None
        try:
            menu_controller = getattr(parent, "menu_controller", None)
            actions = getattr(menu_controller, "_actions", None)
            if isinstance(actions, dict):
                action = actions.get("toggle_pose_bbox_save")
                if isinstance(action, QtWidgets.QAction):
                    if action.isChecked() != bool(checked):
                        action.blockSignals(True)
                        action.setChecked(bool(checked))
                        action.blockSignals(False)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed syncing toggle_pose_bbox_save menu action: %s", exc)

    def _toggle_pose_edges_setting(self, checked: bool) -> None:
        try:
            self._settings.setValue("pose/show_edges", bool(checked))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed saving pose/show_edges setting: %s", exc)

        wizard = self.wizard()
        parent = wizard.parent() if wizard is not None else None
        if parent is not None and hasattr(parent, "toggle_pose_edges_display"):
            try:
                parent.toggle_pose_edges_display(bool(checked))
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed toggling parent pose edges display: %s", exc)

        try:
            menu_controller = getattr(parent, "menu_controller", None)
            actions = getattr(menu_controller, "_actions", None)
            if isinstance(actions, dict):
                action = actions.get("toggle_pose_edges")
                if isinstance(action, QtWidgets.QAction):
                    if action.isChecked() != bool(checked):
                        action.blockSignals(True)
                        action.setChecked(bool(checked))
                        action.blockSignals(False)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed syncing toggle_pose_edges menu action: %s", exc)

    def _sync_tracking_batch_state(self, tracking_enabled: bool) -> None:
        self.tracker_combo.setEnabled(bool(tracking_enabled))
        self.batch_size_spin.setEnabled(not bool(tracking_enabled))
        if tracking_enabled:
            self.batch_size_spin.setValue(1)

    def initializePage(self) -> None:
        super().initializePage()
        wizard = self.wizard()
        model_type = ""
        if wizard is not None and hasattr(wizard, "select_model_page"):
            try:
                model_type = str(wizard.select_model_page.get_model_type() or "")
            except Exception:
                model_type = ""
        self.yolo_group.setVisible(model_type == "yolo")
        self.dino_group.setVisible(model_type == "dino_kpseg")
        allowed_trackers = (
            ["ByteTrack", "BoT-SORT"]
            if model_type == "yolo"
            else ["ByteTrack", "BoT-SORT", "CUTIE (Segmentation)"]
        )
        current_trackers = [
            self.tracker_combo.itemText(i) for i in range(self.tracker_combo.count())
        ]
        if current_trackers != allowed_trackers:
            prev_tracker = self.tracker_combo.currentText()
            self.tracker_combo.blockSignals(True)
            self.tracker_combo.clear()
            self.tracker_combo.addItems(allowed_trackers)
            restore_idx = self.tracker_combo.findText(prev_tracker)
            self.tracker_combo.setCurrentIndex(restore_idx if restore_idx >= 0 else 0)
            self.tracker_combo.blockSignals(False)

    def _persist_dino_settings(self, *_args: Any) -> None:
        try:
            self._settings.setValue(
                "dino_kpseg/tta_hflip", bool(self.dino_tta_hflip_check.isChecked())
            )
            self._settings.setValue(
                "dino_kpseg/tta_merge", str(self.dino_tta_merge_combo.currentText())
            )
            self._settings.setValue(
                "dino_kpseg/min_keypoint_score",
                float(self.dino_min_score_spin.value()),
            )
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed persisting DINO kpseg inference settings: %s", exc)

    def get_config(self) -> Dict[str, Any]:
        return {
            "score_threshold": self.score_threshold_spin.value(),
            "iou_threshold": self.iou_threshold_spin.value(),
            "imgsz": self.imgsz_spin.value() or None,
            "device": str(self.device_combo.currentData() or "").strip() or None,
            "batch_size": self.batch_size_spin.value(),
            "skip_existing": self.skip_existing_check.isChecked(),
            "top_k": self.top_k_spin.value(),
            "enable_tracking": self.enable_tracking_check.isChecked(),
            "tracker": self.tracker_combo.currentText(),
            "output_dir": self.output_dir_edit.text().strip() or None,
            "save_video": self.save_video_check.isChecked(),
            "save_csv": self.save_csv_check.isChecked(),
            "save_labelme": self.save_labelme_check.isChecked(),
            "save_pose_bbox": self.save_pose_bbox_check.isChecked(),
            "dino_kpseg_tta_hflip": self.dino_tta_hflip_check.isChecked(),
            "dino_kpseg_tta_merge": str(self.dino_tta_merge_combo.currentText()),
            "dino_kpseg_min_keypoint_score": float(self.dino_min_score_spin.value()),
        }


class InferenceWorker(QtCore.QObject):
    """Run inference jobs in a background thread."""

    progress = Signal(int)
    frame_progress = Signal(int, int)
    log = Signal(str)
    error = Signal(str)
    video_started = Signal(str, int, int)
    video_finished = Signal(str, bool)
    finished = Signal(dict)

    _TRACKER_MAP: ClassVar[dict[str, Any]] = {
        "ByteTrack": "bytetrack.yaml",
        "BoT-SORT": "botsort.yaml",
    }

    def __init__(
        self, config: Dict[str, Any], parent: Optional[QtCore.QObject] = None
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._stop_event = threading.Event()
        self._processed_videos = 0
        self._processed_frames = 0
        self._total_detections = 0
        self._errors: List[str] = []
        self._output_dirs: List[Path] = []
        self._processor = None
        self._processor_key: Optional[tuple] = None
        self._segmentor = None

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        self._stop_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        videos = [v for v in self._config.get("videos", []) if v]
        total_videos = len(videos)
        if total_videos == 0:
            self.error.emit("No videos selected for inference.")
            self.finished.emit(self._build_summary(total_videos))
            return

        model_type = str(self._config.get("model_type") or "").lower()
        if self._config.get("save_video") and model_type != "yolo":
            self.log.emit(
                "Annotated video export is currently supported for YOLO models only."
            )

        for idx, video in enumerate(videos, start=1):
            if self._stop_event.is_set():
                break
            video_path = Path(video)
            if not video_path.exists():
                msg = f"Missing video: {video_path}"
                self.error.emit(msg)
                self._errors.append(msg)
                continue

            self.video_started.emit(str(video_path), idx, total_videos)
            success = False
            try:
                success = self._process_video(
                    video_path=video_path,
                    video_index=idx,
                    total_videos=total_videos,
                )
            except Exception as exc:
                msg = f"{video_path.name}: {exc}"
                logger.error(msg, exc_info=True)
                self.error.emit(msg)
                self._errors.append(msg)

            self.video_finished.emit(str(video_path), success)
            self.progress.emit(int((idx / max(total_videos, 1)) * 100))
            if success:
                self._processed_videos += 1

        self.finished.emit(self._build_summary(total_videos))

    def _build_summary(self, total_videos: int) -> Dict[str, Any]:
        return {
            "total_videos": total_videos,
            "processed_videos": self._processed_videos,
            "processed_frames": self._processed_frames,
            "total_detections": self._total_detections,
            "errors": list(self._errors),
            "output_dirs": [str(p) for p in self._output_dirs],
            "stopped": self._stop_event.is_set(),
        }

    def _process_video(
        self,
        *,
        video_path: Path,
        video_index: int,
        total_videos: int,
    ) -> bool:
        model_type = (self._config.get("model_type") or "").lower()
        if model_type in ("yolo", "dino_kpseg"):
            return self._run_yolo_inference(
                video_path, video_index, total_videos, model_type
            )
        if model_type == "detectron2":
            return self._run_detectron2(video_path)
        if model_type == "predictions":
            return self._run_predictions(video_path, video_index, total_videos)
        raise ValueError(f"Unsupported model type: {model_type}")

    def _resolve_output_dir(
        self, video_path: Path, *, suffix: Optional[str] = None
    ) -> Path:
        output_root = self._config.get("output_dir")
        if output_root:
            output_root = Path(output_root)
            output_root.mkdir(parents=True, exist_ok=True)
            output_dir = output_root / video_path.stem
        else:
            output_dir = video_path.with_suffix("")
        if suffix:
            output_dir = Path(f"{output_dir}{suffix}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _resolve_segment(self, total_frames: int) -> tuple[int, Optional[int]]:
        del total_frames
        segment = self._config.get("segment")
        if not segment:
            return 0, None
        start_frame, end_frame = segment
        try:
            start_frame = max(0, int(start_frame))
        except (TypeError, ValueError):
            start_frame = 0
        try:
            end_frame = int(end_frame)
        except (TypeError, ValueError):
            end_frame = None
        if end_frame is not None and end_frame < 0:
            end_frame = None
        if end_frame is not None and end_frame < start_frame:
            end_frame = start_frame
        return start_frame, end_frame

    def _resolve_tracker(self) -> Optional[str]:
        tracker_name = self._config.get("tracker")
        return self._TRACKER_MAP.get(tracker_name, None)

    def _make_progress_callback(self, video_index: int, total_videos: int):
        last_emit = {"time": 0.0}

        def _callback(processed: int, total: int) -> None:
            if total <= 0:
                return
            if self._stop_event.is_set():
                return
            now = time.monotonic()
            if processed < total and now - last_emit["time"] < 0.2:
                return
            last_emit["time"] = now
            overall = ((video_index - 1) + (processed / total)) / max(total_videos, 1)
            self.progress.emit(int(overall * 100))
            self.frame_progress.emit(int(processed), int(total))

        return _callback

    def _get_total_frames(self, video_path: Path) -> int:
        try:
            import cv2
        except Exception:
            return 0
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return 0
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        finally:
            cap.release()

    def _run_yolo_inference(
        self,
        video_path: Path,
        video_index: int,
        total_videos: int,
        model_type: str,
    ) -> bool:
        from annolid.segmentation.yolos import InferenceProcessor
        from annolid.annotation import labelme2csv

        model_path = self._config.get("model_path")
        if not model_path:
            raise ValueError("Missing model path.")
        dino_cfg = None
        if model_type == "dino_kpseg":
            dino_cfg = {
                "tta_hflip": bool(self._config.get("dino_kpseg_tta_hflip", False)),
                "tta_merge": str(self._config.get("dino_kpseg_tta_merge", "mean")),
                "min_keypoint_score": float(
                    self._config.get("dino_kpseg_min_keypoint_score", 0.0)
                ),
                "stabilize_lr": True,
            }

        resolved_type = "dinokpseg" if model_type == "dino_kpseg" else "yolo"
        persist_json = bool(self._config.get("save_labelme", True))
        device_val = str(self._config.get("device") or "").strip() or None
        conf_val = self._config.get("score_threshold")
        iou_val = self._config.get("iou_threshold")
        imgsz_raw = self._config.get("imgsz")
        imgsz_val = int(imgsz_raw) if imgsz_raw else None
        max_det_raw = self._config.get("top_k")
        max_det_val = int(max_det_raw) if max_det_raw else None
        batch_size_val = max(1, int(self._config.get("batch_size") or 1))
        skip_existing_val = bool(self._config.get("skip_existing", True))

        proc_key = (resolved_type, str(model_path), persist_json, device_val)
        if self._processor is None or self._processor_key != proc_key:
            self._processor = InferenceProcessor(
                model_name=model_path,
                model_type=resolved_type,
                persist_json=persist_json,
                dino_kpseg_inference_config=dino_cfg,
                device=device_val,
                conf=conf_val,
                iou=iou_val,
                imgsz=imgsz_val,
                max_det=max_det_val,
            )
            self._processor_key = proc_key
        elif model_type == "dino_kpseg":
            try:
                self._processor.set_dino_kpseg_inference_config(dino_cfg)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Failed applying DINO kpseg inference config to processor: %s", exc
                )

        total_frames = self._get_total_frames(video_path)
        start_frame, end_frame = self._resolve_segment(total_frames)
        output_dir = self._resolve_output_dir(video_path)
        progress_callback = self._make_progress_callback(video_index, total_videos)

        save_video_path: Optional[Path] = None
        if model_type == "yolo" and bool(self._config.get("save_video", False)):
            save_video_path = output_dir.parent / f"{output_dir.name}_annotated.mp4"

        self._output_dirs.append(output_dir)
        tracker_name = self._config.get("tracker")
        tracker = self._resolve_tracker()
        if tracker is None and tracker_name and tracker_name not in self._TRACKER_MAP:
            self.log.emit(f"Tracker '{tracker_name}' is not supported; using default.")

        self._processor.detection_count = 0
        message = self._processor.run_inference(
            source=str(video_path),
            start_frame=start_frame,
            end_frame=end_frame,
            step=1,
            skip_existing=skip_existing_val,
            pred_worker=self,
            stop_event=self._stop_event,
            output_directory=output_dir,
            progress_callback=progress_callback,
            enable_tracking=bool(self._config.get("enable_tracking", True)),
            tracker=tracker,
            save_pose_bbox=self._config.get("save_pose_bbox"),
            conf=conf_val,
            iou=iou_val,
            imgsz=imgsz_val,
            max_det=max_det_val,
            device=device_val,
            batch_size=batch_size_val,
            save_video_path=save_video_path,
        )

        self._total_detections += int(getattr(self._processor, "detection_count", 0))
        frame_count = self._parse_frame_count(message)
        if frame_count is not None:
            self._processed_frames += frame_count
        if save_video_path is not None and save_video_path.exists():
            self.log.emit(f"Saved annotated video: {save_video_path.name}")

        if isinstance(message, str) and message.startswith("Error:"):
            raise RuntimeError(message)
        if isinstance(message, str) and message.startswith("Stopped"):
            self._stop_event.set()
            return False

        if self._config.get("save_csv"):
            csv_path = output_dir.parent / f"{output_dir.name}_tracking.csv"
            tracked_csv = output_dir.parent / f"{output_dir.name}_tracked.csv"
            self.log.emit(f"Generating CSV: {csv_path.name}")
            labelme2csv.convert_json_to_csv(
                json_folder=str(output_dir),
                csv_file=str(csv_path),
                tracked_csv_file=str(tracked_csv),
                stop_event=self._stop_event,
            )

        return True

    def _run_detectron2(self, video_path: Path) -> bool:
        from annolid.inference.predict import Segmentor

        model_path = self._config.get("model_path")
        if not model_path:
            raise ValueError("Missing Detectron2 model path.")
        config_path = self._config.get("config_path")
        dataset_dir = (
            Path(config_path).parent if config_path else Path(model_path).parent
        )
        output_dir = self._resolve_output_dir(video_path)
        self._output_dirs.append(output_dir)

        if self._segmentor is None:
            self._segmentor = Segmentor(
                dataset_dir=str(dataset_dir),
                model_pth_path=model_path,
                score_threshold=self._config.get("score_threshold", 0.25),
                model_config=config_path,
            )
        self._segmentor.on_video(
            str(video_path),
            skip_frames=1,
            tracking=bool(self._config.get("enable_tracking", True)),
            output_dir=str(output_dir),
        )
        return True

    def _run_predictions(
        self,
        video_path: Path,
        video_index: int,
        total_videos: int,
    ) -> bool:
        from annolid.postprocessing.quality_control import TracksResults

        csv_path = self._config.get("model_path")
        if not csv_path:
            raise ValueError("Missing predictions CSV.")
        if not Path(csv_path).exists():
            raise ValueError(f"Predictions CSV not found: {csv_path}")
        if total_videos > 1 and video_index == 1:
            self.log.emit("Using the same predictions CSV for multiple videos.")

        output_dir = self._resolve_output_dir(
            video_path, suffix="_tracking_results_labelme"
        )
        self._output_dirs.append(output_dir)
        trs = TracksResults(str(video_path), str(csv_path))
        generator = trs.to_labelme_json(str(output_dir))

        for progress, message in generator:
            if self._stop_event.is_set():
                break
            overall = ((video_index - 1) + (progress / 100.0)) / max(total_videos, 1)
            self.progress.emit(int(overall * 100))
            self.frame_progress.emit(int(progress), 100)
            if message:
                self.log.emit(str(message))

        try:
            trs.clean_up()
        except Exception as exc:
            logger.debug(
                "Failed cleaning up TrackResults after prediction run: %s", exc
            )
        return not self._stop_event.is_set()

    @staticmethod
    def _parse_frame_count(message: Optional[str]) -> Optional[int]:
        if not message or "#" not in str(message):
            return None
        try:
            _label, count = str(message).split("#", 1)
            return int(count)
        except (ValueError, TypeError):
            return None


class InferenceProgressPage(QtWidgets.QWizardPage):
    """Page 4: Inference progress and results."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Running Inference")
        self.setSubTitle("Processing videos with the selected model...")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Current video
        self.current_video_label = QtWidgets.QLabel("Preparing...")
        self.current_video_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.current_video_label)

        # Progress bar
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)

        # Frame progress
        self.frame_label = QtWidgets.QLabel("")
        layout.addWidget(self.frame_label)

        # Log
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        layout.addWidget(self.log_text)

        # Results summary
        self.results_group = QtWidgets.QGroupBox("Results")
        self.results_group.setVisible(False)
        results_layout = QtWidgets.QFormLayout(self.results_group)

        self.result_videos = QtWidgets.QLabel("")
        results_layout.addRow("Videos processed:", self.result_videos)
        self.result_detections = QtWidgets.QLabel("")
        results_layout.addRow("Total detections:", self.result_detections)
        self.result_output = QtWidgets.QLabel("")
        self.result_output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        results_layout.addRow("Output:", self.result_output)

        layout.addWidget(self.results_group)

        # Open folder button
        self.open_folder_btn = QtWidgets.QPushButton("📂 Open Output Folder")
        self.open_folder_btn.setVisible(False)
        self.open_folder_btn.clicked.connect(self._open_output_folder)
        layout.addWidget(self.open_folder_btn)

        layout.addStretch()

        self._complete = False
        self._output_path: Optional[Path] = None
        self._worker: Optional[InferenceWorker] = None
        self._worker_thread: Optional[QtCore.QThread] = None
        self._running = False
        self._cancelled_before_start = False

    def initializePage(self) -> None:
        self._complete = False
        self._cancelled_before_start = False
        self.log_text.clear()
        self._log("Initializing inference...")
        self.progress_bar.setValue(0)
        self.results_group.setVisible(False)
        self.open_folder_btn.setVisible(False)
        self.current_video_label.setText("Preparing...")
        self.current_video_label.setStyleSheet("font-weight: bold;")
        self.frame_label.setText("")

        # Start inference after a short delay
        safe_single_shot(self, 200, self._start_inference)

    def cleanupPage(self) -> None:
        self._cancelled_before_start = True
        self.request_stop()
        self._cleanup_worker()
        self._running = False
        self._complete = False
        super().cleanupPage()

    def _start_inference(self) -> None:
        if self._cancelled_before_start:
            return
        wizard = self.wizard()
        if not isinstance(wizard, InferenceWizard):
            return

        config = wizard.get_inference_config()
        model_path = config.get("model_path")
        videos = config.get("videos", [])

        self._output_path = (
            Path(config["output_dir"]) if config.get("output_dir") else None
        )

        if model_path:
            self._log(f"Model: {Path(model_path).name}")
        self._log(f"Videos: {len(videos)}")
        if config.get("score_threshold") is not None:
            self._log(f"Threshold: {config['score_threshold']}")
        if str(config.get("model_type", "")).lower() == "dino_kpseg":
            self._log(
                "DINO KPSEG: "
                f"tta_hflip={bool(config.get('dino_kpseg_tta_hflip', False))}, "
                f"tta_merge={str(config.get('dino_kpseg_tta_merge', 'mean'))}, "
                f"min_score={float(config.get('dino_kpseg_min_keypoint_score', 0.0)):.3f}"
            )
        self._log("")

        self._cleanup_worker()
        self._cancelled_before_start = False
        self._running = True

        from annolid.gui.qt_threads import attach_worker_to_thread

        self._worker = InferenceWorker(config)
        self._worker_thread, self._worker_bridge = attach_worker_to_thread(
            self._worker, owner=self
        )

        self._worker_thread.started.connect(self._worker.run)
        self._worker_bridge.connect(
            self._worker.progress, self.progress_bar.setValue, arity=1
        )
        self._worker_bridge.connect(
            self._worker.frame_progress, self._on_frame_progress, arity=2
        )
        self._worker_bridge.connect(self._worker.log, self._log, arity=1)
        self._worker_bridge.connect(self._worker.error, self._on_error, arity=1)
        self._worker_bridge.connect(
            self._worker.video_started, self._on_video_started, arity=3
        )
        self._worker_bridge.connect(
            self._worker.video_finished, self._on_video_finished, arity=2
        )
        self._worker_bridge.connect(
            self._worker.finished, self._on_worker_finished, arity=1
        )
        self._worker.finished.connect(
            self._worker_thread.quit, QtCore.Qt.DirectConnection
        )

        self._worker_thread.start()

    def _on_complete(self, video_count: int) -> None:
        self._complete = True
        self.current_video_label.setText("✓ Inference complete!")
        self.current_video_label.setStyleSheet("color: green; font-weight: bold;")
        self.progress_bar.setValue(100)
        self.frame_label.setText("")

        self.result_videos.setText(str(video_count))
        self.result_detections.setText("—")  # Would be actual count
        if self._output_path:
            self.result_output.setText(str(self._output_path))

        self.results_group.setVisible(True)
        self.open_folder_btn.setVisible(bool(self._output_path))

        self.completeChanged.emit()

    def _on_worker_finished(self, summary: Dict[str, Any]) -> None:
        self._running = False
        self._complete = True
        processed = summary.get("processed_videos", 0)
        total = summary.get("total_videos", 0)
        stopped = summary.get("stopped", False)
        errors = summary.get("errors") or []

        if stopped:
            self.current_video_label.setText("Stopped")
            self.current_video_label.setStyleSheet("color: #b36b00; font-weight: bold;")
        elif errors and processed == 0:
            self.current_video_label.setText("❌ Inference failed")
            self.current_video_label.setStyleSheet("color: #c62828; font-weight: bold;")
        elif errors:
            self.current_video_label.setText("⚠ Inference completed with errors")
            self.current_video_label.setStyleSheet("color: #b36b00; font-weight: bold;")
        else:
            self.current_video_label.setText("✓ Inference complete!")
            self.current_video_label.setStyleSheet("color: green; font-weight: bold;")

        self.progress_bar.setValue(100)
        self.frame_label.setText("")
        frames = summary.get("processed_frames", 0)
        self.result_videos.setText(
            f"{processed}/{total}" + (f" ({frames} frames)" if frames else "")
        )
        detections = summary.get("total_detections")
        self.result_detections.setText(
            str(detections) if detections is not None else "—"
        )

        output_dirs = summary.get("output_dirs") or []
        if self._output_path:
            self.result_output.setText(str(self._output_path))
            self._output_path = Path(self._output_path)
        elif len(output_dirs) == 1:
            self._output_path = Path(output_dirs[0])
            self.result_output.setText(output_dirs[0])
        elif output_dirs:
            self.result_output.setText("Multiple folders")

        self.results_group.setVisible(True)
        self.open_folder_btn.setVisible(bool(self._output_path))
        self.completeChanged.emit()

    def _log(self, message: str) -> None:
        self.log_text.append(message)

    def _on_error(self, message: str) -> None:
        self._log(f"❌ {message}")

    def _on_video_started(self, video_path: str, idx: int, total: int) -> None:
        self.current_video_label.setText(
            f"Processing: {Path(video_path).name} ({idx}/{total})"
        )
        self.frame_label.setText("")
        self._log(f"Processing {Path(video_path).name}...")

    def _on_video_finished(self, video_path: str, success: bool) -> None:
        status = "✓ Completed" if success else "⚠ Incomplete"
        self._log(f"{status} {Path(video_path).name}")

    def _on_frame_progress(self, current: int, total: int) -> None:
        if total <= 0:
            self.frame_label.setText("")
            return
        self.frame_label.setText(f"Frame {current}/{total}")

    def _cleanup_worker(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        thread = self._worker_thread
        worker = self._worker
        bridge = getattr(self, "_worker_bridge", None)
        self._running = False
        self._worker = None
        self._worker_thread = None
        self._worker_bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)

    def request_stop(self) -> None:
        self._cancelled_before_start = True
        if self._worker:
            self._log("Stop requested. Finishing current task...")
            self._worker.request_stop()

    def is_running(self) -> bool:
        return self._running

    def _open_output_folder(self) -> None:
        if self._output_path and self._output_path.exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._output_path))
            )

    def isComplete(self) -> bool:
        return self._complete


class InferenceWizard(QtWidgets.QWizard):
    """Main inference wizard combining all pages."""

    # Signal emitted when inference is requested
    inference_requested = Signal(dict)  # config dict
    colab_requested = Signal(dict)  # config dict for Google Colab Studio

    def __init__(
        self,
        model_path: Optional[str] = None,
        video_path: Optional[str] = None,
        recent_models: Optional[List[str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Run Inference")
        self.setWizardStyle(QtWidgets.QWizard.ModernStyle)
        self.setMinimumSize(720, 600)
        self._close_confirmed = False
        # Avoid macOS Qt6 ModernStyle QWizard null-pixmap SIGABRT when painting header/background.
        transparent_bg = QtGui.QPixmap(1, 1)
        transparent_bg.fill(Qt.transparent)
        self.setPixmap(QtWidgets.QWizard.BackgroundPixmap, transparent_bg)

        # Set up pages
        self.select_model_page = SelectModelPage()
        self.select_videos_page = SelectVideosPage()
        self.configure_page = ConfigureInferencePage()
        self.progress_page = InferenceProgressPage()

        self.addPage(self.select_model_page)
        self.addPage(self.select_videos_page)
        self.addPage(self.configure_page)
        self.addPage(self.progress_page)

        # Populate recent trained models
        if recent_models is None:
            try:
                recent_models = [
                    str(ckpt.path) for ckpt in discover_yolo_checkpoints(limit=8)
                ]
            except Exception:
                recent_models = []
        if recent_models:
            self.select_model_page.set_recent_models(recent_models)

        # Pre-fill if provided
        if model_path:
            lowered_model = str(model_path).strip().lower()
            target_type: Optional[str] = None
            if (
                "dino_kpseg" in lowered_model or "kpseg" in lowered_model
            ) and lowered_model.endswith((".pt", ".pth", ".ckpt")):
                target_type = "dino_kpseg"
            elif lowered_model.endswith(".csv"):
                target_type = "predictions"
            elif lowered_model.endswith(".pth"):
                target_type = "detectron2"
            if target_type is not None:
                for btn in self.select_model_page.type_group.buttons():
                    if btn.objectName() == target_type:
                        btn.setChecked(True)
                        self.select_model_page._on_type_changed(btn)
                        break
            self.select_model_page.model_edit.setText(model_path)
        if video_path:
            self.select_videos_page.set_single_video(video_path)

        # Customize buttons
        self.setButtonText(QtWidgets.QWizard.FinishButton, "Done")
        self.setButtonText(QtWidgets.QWizard.NextButton, "Next →")
        self.setButtonText(QtWidgets.QWizard.BackButton, "← Back")
        self.setButtonText(QtWidgets.QWizard.CommitButton, "▶ Run")

    def get_inference_config(self) -> Dict[str, Any]:
        """Get the complete inference configuration."""
        config = self.configure_page.get_config()
        config["model_type"] = self.select_model_page.get_model_type()
        config["model_path"] = self.select_model_page.get_model_path()
        config["config_path"] = self.select_model_page.get_config_path()
        config["videos"] = self.select_videos_page.get_videos()
        config["full_video"] = self.select_videos_page.is_full_video()
        config["segment"] = self.select_videos_page.get_segment()
        return config

    def request_colab_launch(self) -> None:
        config = self.get_inference_config()
        self.colab_requested.emit(config)
        self.reject()

    def reject(self) -> None:
        if self.progress_page.is_running() and not self._close_confirmed:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Stop Inference",
                "Inference is still running. Stop after the current task?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return
            self.progress_page.request_stop()
            return
        self.progress_page.request_stop()
        self.progress_page._cleanup_worker()
        super().reject()

    def done(self, result: int) -> None:
        self.progress_page.request_stop()
        self.progress_page._cleanup_worker()
        super().done(result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.progress_page.is_running() and not self._close_confirmed:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Stop Inference",
                "Inference is still running. Stop and close the wizard?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self._close_confirmed = True
        self.progress_page.request_stop()
        self.progress_page._cleanup_worker()
        super().closeEvent(event)
