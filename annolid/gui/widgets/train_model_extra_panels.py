"""Backend UI panels for Annolid FastPose, Behavior Classifier, TCN Behavior, and Polygon Classifier.

Kept separate from ``train_model_dialog.py`` so each backend panel stays modular
and ``annolid[gui]`` remains free of eager ML imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from qtpy import QtCore, QtWidgets

from annolid.gui.training_launch import (
    BEHAVIOR_BACKBONE_CHOICES,
    FASTPOSE_BACKBONE_CHOICES,
    FASTPOSE_INPUT_SIZE_CHOICES,
    FASTPOSE_MODE_CHOICES,
    FASTPOSE_PRESET_SPECS,
    FASTPOSE_VARIANT_CHOICES,
    POLYGON_MODEL_TYPE_CHOICES,
    normalize_cli_device,
)


class TrainModelExtraPanelsMixin:
    """Mixin adding FastPose, Behavior Classifier, TCN Behavior, and Polygon Classifier panels."""

    def _init_extra_backend_defaults(self) -> None:
        # Annolid FastPose defaults
        self.fastpose_preset = "multi_peak_accuracy"
        self.fastpose_backbone = "resnet18"
        self.fastpose_variant = "small"
        self.fastpose_mode = "auto"
        self.fastpose_input_size = "256"
        self.fastpose_epochs = 35
        self.fastpose_batch_size = 16
        self.fastpose_lr = 2.0e-3
        self.fastpose_pretrained = True
        self.fastpose_export_onnx = True
        self.fastpose_seed = 42
        self.fastpose_pose_schema = ""
        self._applying_fastpose_preset = False

        # Behavior Classifier (Video-folder) defaults
        self.behavior_backbone = "dinov3"
        self.behavior_epochs = 10
        self.behavior_batch_size = 1
        self.behavior_lr = 1e-3
        self.behavior_val_split = 0.2
        self.behavior_dinov3_model = "facebook/dinov3-vits16-pretrain-lvd1689m"
        self.behavior_unfreeze_dinov3 = False
        self.behavior_transformer_dim = 768
        self.behavior_feature_dim = 0

        # TCN Behavior (Pose/Feature CSV YAML) defaults
        self.tcn_epochs = 0  # 0 = use config YAML value
        self.tcn_checkpoint_name = "best_model.pt"

        # Polygon Classifier defaults
        self.polygon_model_type = "tcn"
        self.polygon_test_csv = ""
        self.polygon_run_name = "exp"
        self.polygon_epochs = 0  # 0 = model-type default
        self.polygon_batch_size = 0  # 0 = model-type default
        self.polygon_lr = 0.0  # 0 = model-type default
        self.polygon_window_size = 0
        self.polygon_hidden_dim = 0
        self.polygon_num_residual_blocks = 0
        self.polygon_kernel_size = 0
        self.polygon_dropout = 0.1

    # -------------------- Basic-tab model selector groupboxes
    def _build_fastpose_model_selector(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Annolid FastPose Configuration", self)
        grid = QtWidgets.QGridLayout(box)

        self.fastpose_preset_combo = QtWidgets.QComboBox(box)
        for key, spec in FASTPOSE_PRESET_SPECS.items():
            self.fastpose_preset_combo.addItem(str(spec["label"]), userData=key)
        self.fastpose_preset_combo.addItem("Custom", userData="custom")
        p_idx = self.fastpose_preset_combo.findData(self.fastpose_preset)
        if p_idx >= 0:
            self.fastpose_preset_combo.setCurrentIndex(p_idx)
        self.fastpose_preset_combo.currentIndexChanged.connect(
            self._on_fastpose_preset_changed
        )

        self.fastpose_studio_btn = QtWidgets.QPushButton("FastPose Studio…", box)
        self.fastpose_studio_btn.setToolTip(
            "Open full FastPose Studio for INT8 quantization, video inference, SLEAP benchmarks, and reports"
        )
        self.fastpose_studio_btn.clicked.connect(self._on_open_fastpose_studio_clicked)

        preset_row = QtWidgets.QWidget(box)
        preset_layout = QtWidgets.QHBoxLayout(preset_row)
        preset_layout.setContentsMargins(0, 0, 0, 0)
        preset_layout.addWidget(self.fastpose_preset_combo, 1)
        preset_layout.addWidget(self.fastpose_studio_btn, 0)

        self.fastpose_backbone_combo = QtWidgets.QComboBox(box)
        for label, value in FASTPOSE_BACKBONE_CHOICES:
            self.fastpose_backbone_combo.addItem(label, userData=value)
        bb_idx = self.fastpose_backbone_combo.findData(self.fastpose_backbone)
        if bb_idx >= 0:
            self.fastpose_backbone_combo.setCurrentIndex(bb_idx)
        self.fastpose_backbone_combo.currentIndexChanged.connect(
            self._on_fastpose_backbone_changed
        )

        self.fastpose_variant_combo = QtWidgets.QComboBox(box)
        for label, value in FASTPOSE_VARIANT_CHOICES:
            self.fastpose_variant_combo.addItem(label, userData=value)
        v_idx = self.fastpose_variant_combo.findData(self.fastpose_variant)
        if v_idx >= 0:
            self.fastpose_variant_combo.setCurrentIndex(v_idx)
        self.fastpose_variant_combo.currentIndexChanged.connect(
            self._on_fastpose_variant_changed
        )

        self.fastpose_mode_combo = QtWidgets.QComboBox(box)
        for label, value in FASTPOSE_MODE_CHOICES:
            self.fastpose_mode_combo.addItem(label, userData=value)
        m_idx = self.fastpose_mode_combo.findData(self.fastpose_mode)
        if m_idx >= 0:
            self.fastpose_mode_combo.setCurrentIndex(m_idx)
        self.fastpose_mode_combo.currentIndexChanged.connect(
            self._on_fastpose_mode_changed
        )

        self.fastpose_input_size_combo = QtWidgets.QComboBox(box)
        self.fastpose_input_size_combo.setEditable(True)
        for sz in FASTPOSE_INPUT_SIZE_CHOICES:
            self.fastpose_input_size_combo.addItem(sz)
        self.fastpose_input_size_combo.setCurrentText(self.fastpose_input_size)
        self.fastpose_input_size_combo.currentTextChanged.connect(
            self._on_fastpose_input_size_changed
        )

        self.fastpose_pretrained_cb = QtWidgets.QCheckBox(
            "ImageNet pretrained backbone", box
        )
        self.fastpose_pretrained_cb.setChecked(bool(self.fastpose_pretrained))
        self.fastpose_pretrained_cb.stateChanged.connect(
            self._on_fastpose_pretrained_changed
        )

        self.fastpose_export_onnx_cb = QtWidgets.QCheckBox(
            "Export fused ONNX after training", box
        )
        self.fastpose_export_onnx_cb.setChecked(bool(self.fastpose_export_onnx))
        self.fastpose_export_onnx_cb.stateChanged.connect(
            self._on_fastpose_export_onnx_changed
        )

        flags_row = QtWidgets.QWidget(box)
        flags_layout = QtWidgets.QHBoxLayout(flags_row)
        flags_layout.setContentsMargins(0, 0, 0, 0)
        flags_layout.setSpacing(14)
        flags_layout.addWidget(self.fastpose_pretrained_cb)
        flags_layout.addWidget(self.fastpose_export_onnx_cb)
        flags_layout.addStretch(1)

        grid.addWidget(QtWidgets.QLabel("Preset", box), 0, 0)
        grid.addWidget(preset_row, 0, 1, 1, 5)
        grid.addWidget(QtWidgets.QLabel("Backbone", box), 1, 0)
        grid.addWidget(self.fastpose_backbone_combo, 1, 1, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Variant", box), 1, 3)
        grid.addWidget(self.fastpose_variant_combo, 1, 4, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Mode", box), 2, 0)
        grid.addWidget(self.fastpose_mode_combo, 2, 1, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Input size", box), 2, 3)
        grid.addWidget(self.fastpose_input_size_combo, 2, 4, 1, 2)
        grid.addWidget(flags_row, 3, 0, 1, 6)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(4, 1)

        self.fastpose_model_groupbox = box
        return box

    def _build_behavior_model_selector(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Video Behavior Classifier Configuration", self)
        grid = QtWidgets.QGridLayout(box)

        self.behavior_backbone_combo = QtWidgets.QComboBox(box)
        for label, value in BEHAVIOR_BACKBONE_CHOICES:
            self.behavior_backbone_combo.addItem(label, userData=value)
        idx = self.behavior_backbone_combo.findData(self.behavior_backbone)
        if idx >= 0:
            self.behavior_backbone_combo.setCurrentIndex(idx)

        def _on_bb_changed(_=None) -> None:
            self.behavior_backbone = str(
                self.behavior_backbone_combo.currentData() or "dinov3"
            )
            self._update_summary_strip()

        self.behavior_backbone_combo.currentIndexChanged.connect(_on_bb_changed)

        self.behavior_lr_spin = QtWidgets.QDoubleSpinBox(box)
        self.behavior_lr_spin.setDecimals(6)
        self.behavior_lr_spin.setRange(1e-6, 1.0)
        self.behavior_lr_spin.setSingleStep(1e-4)
        self.behavior_lr_spin.setValue(float(self.behavior_lr))
        self._bind_spin_float(self.behavior_lr_spin, "behavior_lr")

        self.behavior_val_split_spin = QtWidgets.QDoubleSpinBox(box)
        self.behavior_val_split_spin.setDecimals(2)
        self.behavior_val_split_spin.setRange(0.05, 0.50)
        self.behavior_val_split_spin.setSingleStep(0.05)
        self.behavior_val_split_spin.setValue(float(self.behavior_val_split))
        self._bind_spin_float(self.behavior_val_split_spin, "behavior_val_split")

        grid.addWidget(QtWidgets.QLabel("Feature backbone", box), 0, 0)
        grid.addWidget(self.behavior_backbone_combo, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Learning rate", box), 0, 2)
        grid.addWidget(self.behavior_lr_spin, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Val split", box), 0, 4)
        grid.addWidget(self.behavior_val_split_spin, 0, 5)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(5, 1)

        self.behavior_model_groupbox = box
        return box

    def _build_polygon_model_selector(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Polygon Behavior Classifier Configuration", self)
        grid = QtWidgets.QGridLayout(box)

        self.polygon_model_type_combo = QtWidgets.QComboBox(box)
        for label, value in POLYGON_MODEL_TYPE_CHOICES:
            self.polygon_model_type_combo.addItem(label, userData=value)
        idx = self.polygon_model_type_combo.findData(self.polygon_model_type)
        if idx >= 0:
            self.polygon_model_type_combo.setCurrentIndex(idx)

        def _on_type_changed(_=None) -> None:
            self.polygon_model_type = str(
                self.polygon_model_type_combo.currentData() or "tcn"
            )
            self._update_summary_strip()

        self.polygon_model_type_combo.currentIndexChanged.connect(_on_type_changed)

        self.polygon_workbench_btn = QtWidgets.QPushButton("Polygon Workbench…", box)
        self.polygon_workbench_btn.setToolTip(
            "Open Polygon Classifier Workbench to extract polygon feature CSVs from labeled videos and run inference"
        )
        self.polygon_workbench_btn.clicked.connect(
            self._on_open_polygon_workbench_clicked
        )

        self.polygon_test_csv_edit = QtWidgets.QLineEdit(box)
        self.polygon_test_csv_edit.setClearButtonEnabled(True)
        self.polygon_test_csv_edit.setPlaceholderText(
            "Optional: test_polygon_points.csv (only when training from a CSV instead of run_config.yaml)"
        )
        self.polygon_test_csv_edit.textChanged.connect(
            self._on_polygon_test_csv_changed
        )
        self.polygon_test_csv_btn = QtWidgets.QPushButton("CSV…", box)
        self.polygon_test_csv_btn.clicked.connect(self._browse_polygon_test_csv)

        test_row = QtWidgets.QWidget(box)
        test_layout = QtWidgets.QHBoxLayout(test_row)
        test_layout.setContentsMargins(0, 0, 0, 0)
        test_layout.addWidget(self.polygon_test_csv_edit, 1)
        test_layout.addWidget(self.polygon_test_csv_btn, 0)

        grid.addWidget(QtWidgets.QLabel("Architecture", box), 0, 0)
        grid.addWidget(self.polygon_model_type_combo, 0, 1)
        grid.addWidget(self.polygon_workbench_btn, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Test CSV (optional)", box), 1, 0)
        grid.addWidget(test_row, 1, 1, 1, 2)
        grid.setColumnStretch(1, 1)

        self.polygon_model_groupbox = box
        return box

    # -------------------- Advanced-tab hyperparameter groupboxes
    def _build_fastpose_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Annolid FastPose Advanced Settings", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        lr_spin = QtWidgets.QDoubleSpinBox(box)
        lr_spin.setDecimals(6)
        lr_spin.setRange(1e-6, 1.0)
        lr_spin.setSingleStep(0.0005)
        lr_spin.setValue(float(self.fastpose_lr))

        def _on_lr(val: float) -> None:
            self.fastpose_lr = float(val)
            self._mark_fastpose_preset_custom()
            self._update_summary_strip()

        lr_spin.valueChanged.connect(_on_lr)
        self._fastpose_lr_spin = lr_spin

        seed_spin = QtWidgets.QSpinBox(box)
        seed_spin.setRange(0, 999999)
        seed_spin.setValue(int(self.fastpose_seed))
        self._bind_spin_int(seed_spin, "fastpose_seed")
        self._fastpose_seed_spin = seed_spin

        schema_edit = QtWidgets.QLineEdit(box)
        schema_edit.setClearButtonEnabled(True)
        schema_edit.setPlaceholderText(
            "Optional: pose_schema.json / .yaml (auto-discovered from dataset)"
        )
        self._bind_lineedit_str(schema_edit, "fastpose_pose_schema")
        schema_btn = QtWidgets.QPushButton("Browse…", box)

        def _browse_schema() -> None:
            selected, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Select Pose Schema",
                str(Path()),
                "Pose Schema (*.json *.yaml *.yml);;All Files (*)",
            )
            if selected:
                schema_edit.setText(selected)

        schema_btn.clicked.connect(_browse_schema)
        schema_row = self._make_row(schema_edit, schema_btn)
        self._fastpose_schema_edit = schema_edit

        form.addRow("Peak learning rate", lr_spin)
        form.addRow("Random seed", seed_spin)
        form.addRow("Pose schema", schema_row)
        return box

    def _build_behavior_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Behavior Classifier Advanced Settings", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        dinov3_edit = QtWidgets.QLineEdit(box)
        dinov3_edit.setText(self.behavior_dinov3_model)
        self._bind_lineedit_str(dinov3_edit, "behavior_dinov3_model")
        self._behavior_dinov3_edit = dinov3_edit

        tf_dim_spin = QtWidgets.QSpinBox(box)
        tf_dim_spin.setRange(64, 4096)
        tf_dim_spin.setSingleStep(64)
        tf_dim_spin.setValue(int(self.behavior_transformer_dim))
        self._bind_spin_int(tf_dim_spin, "behavior_transformer_dim")
        self._behavior_tf_dim_spin = tf_dim_spin

        feat_dim_spin = QtWidgets.QSpinBox(box)
        feat_dim_spin.setRange(0, 4096)
        feat_dim_spin.setSingleStep(64)
        feat_dim_spin.setSpecialValueText("Auto")
        feat_dim_spin.setValue(int(self.behavior_feature_dim))
        self._bind_spin_int(feat_dim_spin, "behavior_feature_dim")
        self._behavior_feat_dim_spin = feat_dim_spin

        unfreeze_cb = QtWidgets.QCheckBox("Unfreeze DINOv3 backbone weights", box)
        unfreeze_cb.setChecked(bool(self.behavior_unfreeze_dinov3))
        self._bind_checkbox(unfreeze_cb, "behavior_unfreeze_dinov3")
        self._behavior_unfreeze_cb = unfreeze_cb

        form.addRow("DINOv3 model name", dinov3_edit)
        form.addRow("Transformer dim", tf_dim_spin)
        form.addRow("Feature dim", feat_dim_spin)
        form.addRow("", unfreeze_cb)
        return box

    def _build_tcn_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("TCN Behavior Settings", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        ckpt_edit = QtWidgets.QLineEdit(box)
        ckpt_edit.setText(self.tcn_checkpoint_name)
        self._bind_lineedit_str(ckpt_edit, "tcn_checkpoint_name")
        self._tcn_ckpt_name_edit = ckpt_edit

        note = QtWidgets.QLabel(
            "Sessions, feature extraction, sequence length, and TCN architecture layers "
            "are loaded from the selected TCN YAML config. Use Epochs = 0 to keep the YAML value.",
            box,
        )
        note.setWordWrap(True)
        note.setProperty("muted", True)

        form.addRow("Checkpoint filename", ckpt_edit)
        form.addRow("", note)
        return box

    def _build_polygon_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Polygon Classifier Hyperparameters", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        run_name_edit = QtWidgets.QLineEdit(box)
        run_name_edit.setText(self.polygon_run_name)
        self._bind_lineedit_str(run_name_edit, "polygon_run_name")
        self._polygon_run_name_edit = run_name_edit

        lr_spin = QtWidgets.QDoubleSpinBox(box)
        lr_spin.setDecimals(6)
        lr_spin.setRange(0.0, 1.0)
        lr_spin.setSingleStep(1e-4)
        lr_spin.setSpecialValueText("Model default")
        lr_spin.setValue(float(self.polygon_lr))
        self._bind_spin_float(lr_spin, "polygon_lr")
        self._polygon_lr_spin = lr_spin

        win_spin = QtWidgets.QSpinBox(box)
        win_spin.setRange(0, 10000)
        win_spin.setSpecialValueText("Model default")
        win_spin.setValue(int(self.polygon_window_size))
        self._bind_spin_int(win_spin, "polygon_window_size")
        self._polygon_window_spin = win_spin

        hid_spin = QtWidgets.QSpinBox(box)
        hid_spin.setRange(0, 1024)
        hid_spin.setSingleStep(16)
        hid_spin.setSpecialValueText("Model default")
        hid_spin.setValue(int(self.polygon_hidden_dim))
        self._bind_spin_int(hid_spin, "polygon_hidden_dim")
        self._polygon_hidden_spin = hid_spin

        blocks_spin = QtWidgets.QSpinBox(box)
        blocks_spin.setRange(0, 16)
        blocks_spin.setSpecialValueText("Model default")
        blocks_spin.setValue(int(self.polygon_num_residual_blocks))
        self._bind_spin_int(blocks_spin, "polygon_num_residual_blocks")
        self._polygon_blocks_spin = blocks_spin

        kernel_spin = QtWidgets.QSpinBox(box)
        kernel_spin.setRange(0, 31)
        kernel_spin.setSpecialValueText("Model default")
        kernel_spin.setValue(int(self.polygon_kernel_size))
        self._bind_spin_int(kernel_spin, "polygon_kernel_size")
        self._polygon_kernel_spin = kernel_spin

        drop_spin = QtWidgets.QDoubleSpinBox(box)
        drop_spin.setDecimals(2)
        drop_spin.setRange(0.0, 0.9)
        drop_spin.setSingleStep(0.05)
        drop_spin.setValue(float(self.polygon_dropout))
        self._bind_spin_float(drop_spin, "polygon_dropout")
        self._polygon_dropout_spin = drop_spin

        form.addRow("Run prefix", run_name_edit)
        form.addRow("Learning rate", lr_spin)
        form.addRow("Window size", win_spin)
        form.addRow("Hidden dim", hid_spin)
        form.addRow("Residual blocks", blocks_spin)
        form.addRow("Kernel size", kernel_spin)
        form.addRow("Dropout", drop_spin)
        return box

    # -------------------- FastPose preset & field callbacks
    def _mark_fastpose_preset_custom(self) -> None:
        if self._applying_fastpose_preset or self.algo != "Annolid FastPose":
            return
        if self.fastpose_preset == "custom":
            return
        self.fastpose_preset = "custom"
        idx = self.fastpose_preset_combo.findData("custom")
        if idx >= 0 and self.fastpose_preset_combo.currentIndex() != idx:
            self.fastpose_preset_combo.blockSignals(True)
            self.fastpose_preset_combo.setCurrentIndex(idx)
            self.fastpose_preset_combo.blockSignals(False)

    def _on_fastpose_preset_changed(self) -> None:
        key = str(self.fastpose_preset_combo.currentData() or "").strip()
        if not key or key == "custom":
            self.fastpose_preset = "custom"
            return
        self.apply_fastpose_preset(key)

    def apply_fastpose_preset(self, preset_key: str) -> None:
        """Apply a curated Annolid FastPose preset across Basic and Advanced controls."""
        spec = FASTPOSE_PRESET_SPECS.get(str(preset_key or "").strip())
        if spec is None:
            return
        self._applying_fastpose_preset = True
        try:
            self.fastpose_preset = str(preset_key)
            p_idx = self.fastpose_preset_combo.findData(self.fastpose_preset)
            if p_idx >= 0:
                self.fastpose_preset_combo.blockSignals(True)
                self.fastpose_preset_combo.setCurrentIndex(p_idx)
                self.fastpose_preset_combo.blockSignals(False)

            self.fastpose_backbone = str(spec["backbone"])
            bb_idx = self.fastpose_backbone_combo.findData(self.fastpose_backbone)
            if bb_idx >= 0:
                self.fastpose_backbone_combo.setCurrentIndex(bb_idx)

            self.fastpose_variant = str(spec["variant"])
            v_idx = self.fastpose_variant_combo.findData(self.fastpose_variant)
            if v_idx >= 0:
                self.fastpose_variant_combo.setCurrentIndex(v_idx)

            self.fastpose_mode = str(spec["mode"])
            m_idx = self.fastpose_mode_combo.findData(self.fastpose_mode)
            if m_idx >= 0:
                self.fastpose_mode_combo.setCurrentIndex(m_idx)

            self.fastpose_input_size = str(spec["input_size"])
            self.fastpose_input_size_combo.setCurrentText(self.fastpose_input_size)

            self.fastpose_pretrained = bool(spec["pretrained"])
            self.fastpose_pretrained_cb.setChecked(self.fastpose_pretrained)

            self.fastpose_export_onnx = bool(spec["export_onnx"])
            self.fastpose_export_onnx_cb.setChecked(self.fastpose_export_onnx)

            self.fastpose_epochs = int(spec["epochs"])
            self.fastpose_batch_size = int(spec["batch_size"])
            self.fastpose_lr = float(spec["lr"])

            if self.algo == "Annolid FastPose":
                self.epochs_spin.setValue(self.fastpose_epochs)
                self.batch_spin.setValue(self.fastpose_batch_size)
            if hasattr(self, "_fastpose_lr_spin"):
                self._fastpose_lr_spin.setValue(self.fastpose_lr)
        finally:
            self._applying_fastpose_preset = False
        self._update_summary_strip()

    def _on_fastpose_backbone_changed(self) -> None:
        self.fastpose_backbone = str(
            self.fastpose_backbone_combo.currentData() or "resnet18"
        )
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_fastpose_variant_changed(self) -> None:
        self.fastpose_variant = str(
            self.fastpose_variant_combo.currentData() or "small"
        )
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_fastpose_mode_changed(self) -> None:
        self.fastpose_mode = str(self.fastpose_mode_combo.currentData() or "auto")
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_fastpose_input_size_changed(self, text: str) -> None:
        self.fastpose_input_size = str(text or "256").strip() or "256"
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_fastpose_pretrained_changed(self) -> None:
        self.fastpose_pretrained = bool(self.fastpose_pretrained_cb.isChecked())
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_fastpose_export_onnx_changed(self) -> None:
        self.fastpose_export_onnx = bool(self.fastpose_export_onnx_cb.isChecked())
        self._mark_fastpose_preset_custom()
        self._update_summary_strip()

    def _on_polygon_test_csv_changed(self, text: str) -> None:
        self.polygon_test_csv = str(text or "").strip()
        if self.algo == "Polygon Classifier" and self.config_file:
            self._inspect_current_dataset(self.config_file)
        self._update_summary_strip()

    def _browse_polygon_test_csv(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Polygon Test Feature CSV",
            str(Path()),
            "CSV Files (*.csv);;All Files (*)",
        )
        if selected:
            self.polygon_test_csv_edit.setText(selected)

    def _on_open_fastpose_studio_clicked(self) -> None:
        self.open_fastpose_studio_requested.emit(str(self.config_file or ""))
        self.reject()

    def _on_open_polygon_workbench_clicked(self) -> None:
        self.open_polygon_workbench_requested.emit()
        self.reject()

    # -------------------- Config getters
    def get_fastpose_train_options(self) -> Dict[str, Any]:
        """Return Annolid FastPose training options."""
        preset_key = str(getattr(self, "fastpose_preset", "") or "").strip()
        return {
            "preset": preset_key if preset_key and preset_key != "custom" else None,
            "backbone": str(self.fastpose_backbone or "resnet18"),
            "variant": str(self.fastpose_variant or "small"),
            "mode": str(self.fastpose_mode or "auto"),
            "input_size": str(self.fastpose_input_size or "256"),
            "epochs": int(self.fastpose_epochs),
            "batch_size": int(self.fastpose_batch_size),
            "lr": float(self.fastpose_lr),
            "device": normalize_cli_device(getattr(self, "yolo_device", "auto")),
            "pretrained": bool(self.fastpose_pretrained),
            "export_onnx": bool(self.fastpose_export_onnx),
            "seed": int(self.fastpose_seed),
            "pose_schema": str(self.fastpose_pose_schema or "").strip() or None,
        }

    def get_behavior_train_options(self) -> Dict[str, Any]:
        """Return Video Behavior Classifier training options."""
        return {
            "feature_backbone": str(self.behavior_backbone or "dinov3"),
            "epochs": int(self.behavior_epochs),
            "batch_size": int(self.behavior_batch_size),
            "learning_rate": float(self.behavior_lr),
            "validation_split": float(self.behavior_val_split),
            "dinov3_model_name": str(self.behavior_dinov3_model or "").strip() or None,
            "unfreeze_dinov3": bool(self.behavior_unfreeze_dinov3),
            "transformer_dim": int(self.behavior_transformer_dim),
            "feature_dim": (
                int(self.behavior_feature_dim)
                if int(self.behavior_feature_dim) > 0
                else None
            ),
            "device": normalize_cli_device(getattr(self, "yolo_device", "auto")),
        }

    def get_tcn_train_options(self) -> Dict[str, Any]:
        """Return TCN Behavior training options."""
        return {
            "checkpoint_name": str(self.tcn_checkpoint_name or "best_model.pt").strip()
            or "best_model.pt",
            "epochs": int(self.tcn_epochs) if int(self.tcn_epochs) > 0 else None,
            "device": normalize_cli_device(getattr(self, "yolo_device", "auto")),
        }

    def get_polygon_train_options(self) -> Dict[str, Any]:
        """Return Polygon Behavior Classifier training options."""
        return {
            "model_type": str(self.polygon_model_type or "tcn"),
            "test_csv": str(self.polygon_test_csv or "").strip() or None,
            "run_name": str(self.polygon_run_name or "exp").strip() or "exp",
            "num_epochs": (
                int(self.polygon_epochs) if int(self.polygon_epochs) > 0 else None
            ),
            "batch_size": (
                int(self.polygon_batch_size)
                if int(self.polygon_batch_size) > 0
                else None
            ),
            "learning_rate": (
                float(self.polygon_lr) if float(self.polygon_lr) > 0 else None
            ),
            "window_size": (
                int(self.polygon_window_size)
                if int(self.polygon_window_size) > 0
                else None
            ),
            "hidden_dim": (
                int(self.polygon_hidden_dim)
                if int(self.polygon_hidden_dim) > 0
                else None
            ),
            "num_residual_blocks": (
                int(self.polygon_num_residual_blocks)
                if int(self.polygon_num_residual_blocks) > 0
                else None
            ),
            "kernel_size": (
                int(self.polygon_kernel_size)
                if int(self.polygon_kernel_size) > 0
                else None
            ),
            "dropout": float(self.polygon_dropout),
            "device": normalize_cli_device(getattr(self, "yolo_device", "auto")),
        }


__all__ = ["TrainModelExtraPanelsMixin"]
