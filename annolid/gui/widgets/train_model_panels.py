"""Core UI layout, algorithm selector, and YOLO/R-CNN panel builder mixin for ``TrainModelDialog``."""

from __future__ import annotations


from qtpy import QtCore, QtWidgets

from annolid.gui.theme import semantic_color
from annolid.gui.training_launch import (
    BACKEND_DESCRIPTIONS,
    MASKRCNN_ARCH_CHOICES,
)
from annolid.gui.widgets.yolo_training_ui_shared import (
    parse_yolo_weight_spec,
    populate_yolo_device_combo,
    populate_yolo_family_combo,
    populate_yolo_preset_combo,
    populate_yolo_size_combo,
    populate_yolo_task_combo,
    populate_yolo_weight_combo,
    select_or_insert_yolo_weight,
)
from annolid.utils.runs import shared_runs_root

__all__ = ["TrainModelCorePanelsMixin"]


class TrainModelCorePanelsMixin:
    """Construct the main tabs, algorithm selector, shared inputs, and YOLO/R-CNN hyperparameter panels."""

    def _build_ui(self) -> None:
        self._build_algo_selector()
        self._build_shared_inputs()
        self._build_yolo_model_selector()
        self._build_device_selector()
        self._build_basic_tab()
        self._build_advanced_tab()
        self._build_footer()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(self.groupBoxAlgo)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.summary_strip_label)
        layout.addLayout(self.footer_row)

    def _build_algo_selector(self) -> None:
        self.groupBoxAlgo = QtWidgets.QGroupBox("Training Backend", self)
        outer = QtWidgets.QVBoxLayout(self.groupBoxAlgo)
        outer.setSpacing(6)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)

        vision_lbl = QtWidgets.QLabel("Vision & Pose:", self.groupBoxAlgo)
        vision_lbl.setProperty("muted", True)
        grid.addWidget(vision_lbl, 0, 0)

        self.radio_btn_yolo = QtWidgets.QRadioButton("YOLO", self.groupBoxAlgo)
        self.radio_btn_yolo.setToolTip(BACKEND_DESCRIPTIONS["yolo"])
        self.radio_btn_yolo.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_yolo, 0, 1)

        self.radio_btn_fast_pose = QtWidgets.QRadioButton(
            "Annolid FastPose", self.groupBoxAlgo
        )
        self.radio_btn_fast_pose.setToolTip(BACKEND_DESCRIPTIONS["fast_pose"])
        self.radio_btn_fast_pose.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_fast_pose, 0, 2)

        self.radio_btn_dino_kpseg = QtWidgets.QRadioButton(
            "DINO KPSEG", self.groupBoxAlgo
        )
        self.radio_btn_dino_kpseg.setToolTip(BACKEND_DESCRIPTIONS["dino_kpseg"])
        self.radio_btn_dino_kpseg.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_dino_kpseg, 0, 3)

        self.radio_btn_maskrcnn = QtWidgets.QRadioButton("MaskRCNN", self.groupBoxAlgo)
        self.radio_btn_maskrcnn.setToolTip(BACKEND_DESCRIPTIONS["maskrcnn"])
        self.radio_btn_maskrcnn.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_maskrcnn, 0, 4)

        self.radio_btn_keypoint_rcnn = QtWidgets.QRadioButton(
            "Keypoint RCNN", self.groupBoxAlgo
        )
        self.radio_btn_keypoint_rcnn.setToolTip(BACKEND_DESCRIPTIONS["keypoint_rcnn"])
        self.radio_btn_keypoint_rcnn.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_keypoint_rcnn, 0, 5)

        beh_lbl = QtWidgets.QLabel("Behavior:", self.groupBoxAlgo)
        beh_lbl.setProperty("muted", True)
        grid.addWidget(beh_lbl, 1, 0)

        self.radio_btn_behavior_classifier = QtWidgets.QRadioButton(
            "Behavior Classifier", self.groupBoxAlgo
        )
        self.radio_btn_behavior_classifier.setToolTip(
            BACKEND_DESCRIPTIONS["behavior_classifier"]
        )
        self.radio_btn_behavior_classifier.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_behavior_classifier, 1, 1)

        self.radio_btn_tcn_behavior = QtWidgets.QRadioButton(
            "TCN Behavior", self.groupBoxAlgo
        )
        self.radio_btn_tcn_behavior.setToolTip(BACKEND_DESCRIPTIONS["tcn_behavior"])
        self.radio_btn_tcn_behavior.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_tcn_behavior, 1, 2)

        self.radio_btn_polygon_classifier = QtWidgets.QRadioButton(
            "Polygon Classifier", self.groupBoxAlgo
        )
        self.radio_btn_polygon_classifier.setToolTip(
            BACKEND_DESCRIPTIONS["polygon_classifier"]
        )
        self.radio_btn_polygon_classifier.toggled.connect(self.on_radio_button_checked)
        grid.addWidget(self.radio_btn_polygon_classifier, 1, 3)

        grid.setColumnStretch(6, 1)
        outer.addLayout(grid)

        self.backend_description_label = QtWidgets.QLabel(self.groupBoxAlgo)
        self.backend_description_label.setWordWrap(True)
        self.backend_description_label.setStyleSheet(
            f"color: {semantic_color('muted', widget=self)}; font-size: 11px;"
        )
        outer.addWidget(self.backend_description_label)

    def _build_shared_inputs(self) -> None:
        # Training inputs
        self.batch_spin = QtWidgets.QSpinBox(self)
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(int(self.batch_size))
        self.batch_spin.valueChanged.connect(self._on_batch_changed)

        self.imgsz_spin = QtWidgets.QSpinBox(self)
        self.imgsz_spin.setRange(320, 1280)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(int(self.image_size))
        self.imgsz_spin.valueChanged.connect(self._on_imgsz_changed)

        self.epochs_spin = QtWidgets.QSpinBox(self)
        self.epochs_spin.setRange(1, 1000)
        self.epochs_spin.setValue(int(self.epochs))
        self.epochs_spin.valueChanged.connect(self._on_epochs_changed)

        self.max_iter_spin = QtWidgets.QSpinBox(self)
        self.max_iter_spin.setRange(100, 50000)
        self.max_iter_spin.setSingleStep(100)
        self.max_iter_spin.setValue(int(self.max_iterations))
        self._bind_spin_int(self.max_iter_spin, "max_iterations")
        self.max_iter_spin.valueChanged.connect(
            lambda _=None: self._update_summary_strip()
        )

        self.yolo_preset_combo = QtWidgets.QComboBox(self)
        populate_yolo_preset_combo(
            self.yolo_preset_combo, default_key=self.yolo_preset, include_custom=True
        )
        self.yolo_preset_combo.currentIndexChanged.connect(self._on_yolo_preset_changed)

        self.yolo_plots_checkbox = QtWidgets.QCheckBox(
            "Save training plots (curves PNG, confusion matrix, etc.)", self
        )
        self.yolo_plots_checkbox.setChecked(bool(self.yolo_plots))
        self._bind_checkbox(self.yolo_plots_checkbox, "yolo_plots")

        self.yolo_resume_checkbox = QtWidgets.QCheckBox(
            "Resume interrupted run (exact epoch && optimizer state)", self
        )
        self.yolo_resume_checkbox.setChecked(bool(self.yolo_resume))
        self.yolo_resume_checkbox.setEnabled(False)
        self.yolo_resume_checkbox.setToolTip(
            "When checked, passes resume=True to Ultralytics (use with last.pt). "
            "Leave unchecked to fine-tune from a checkpoint on a new dataset or schedule."
        )
        self._bind_checkbox(self.yolo_resume_checkbox, "yolo_resume")

        # File inputs (shared)
        self._dataset_inspect_timer = QtCore.QTimer(self)
        self._dataset_inspect_timer.setSingleShot(True)
        self._dataset_inspect_timer.setInterval(250)
        self._dataset_inspect_timer.timeout.connect(
            self._run_debounced_dataset_inspection
        )

        self.configFileLineEdit = QtWidgets.QLineEdit(self)
        self.configFileLineEdit.setClearButtonEnabled(True)
        self.configFileLineEdit.setAcceptDrops(True)
        self.configFileLineEdit.installEventFilter(self)
        self.configFileLineEdit.textChanged.connect(self._on_config_text_changed)
        self.configFileLineEdit.editingFinished.connect(self._on_config_line_edited)

        self.configFileButton = QtWidgets.QPushButton("Browse…", self)
        self.configFileButton.clicked.connect(self.on_config_file_button_clicked)
        self.configFolderButton = QtWidgets.QPushButton("Folder…", self)
        self.configFolderButton.setToolTip(
            "Select a dataset directory directly (YOLO, COCO, or DINO pose folder)."
        )
        self.configFolderButton.clicked.connect(self.on_config_folder_button_clicked)

        self.yolo_dataset_summary_label = QtWidgets.QLabel("", self)
        self.yolo_dataset_summary_label.setWordWrap(True)
        self.yolo_dataset_summary_label.setStyleSheet(
            f"color: {semantic_color('muted', widget=self)}; font-size: 11px;"
        )
        self.yolo_dataset_summary_label.setVisible(False)

        self.trainedModelLineEdit = QtWidgets.QLineEdit(self)
        self.trainedModelLineEdit.setClearButtonEnabled(True)
        self.trainedModelLineEdit.setPlaceholderText(
            "Optional: local best.pt / last.pt for fine-tuning or resuming"
        )
        self.trainedModelLineEdit.textChanged.connect(
            self._on_trained_model_text_changed
        )
        self.trainedModelButton = QtWidgets.QPushButton("Browse…", self)
        self.trainedModelButton.clicked.connect(self.on_trained_model_button_clicked)

        self.outDirLineEdit = QtWidgets.QLineEdit(self)
        self.outDirLineEdit.setClearButtonEnabled(True)
        self.outDirLineEdit.setPlaceholderText(
            f"Default: {shared_runs_root()} (auto-allocated per run)"
        )
        self.outDirLineEdit.textChanged.connect(self._on_out_dir_text_changed)
        self.outDirButton = QtWidgets.QPushButton("Select…", self)
        self.outDirButton.clicked.connect(self.on_out_dir_button_clicked)

    def _build_yolo_model_selector(self) -> None:
        self.yolo_model_groupbox = QtWidgets.QGroupBox("YOLO Base Weights", self)
        grid = QtWidgets.QGridLayout(self.yolo_model_groupbox)

        self.yolo_weights_combo = QtWidgets.QComboBox(self.yolo_model_groupbox)
        populate_yolo_weight_combo(
            self.yolo_weights_combo,
            default_weight=self.yolo_model_file,
            include_recent_runs=True,
        )

        self.yolo_weights_browse_btn = QtWidgets.QPushButton(
            "Browse…", self.yolo_model_groupbox
        )
        self.yolo_weights_browse_btn.clicked.connect(
            self.on_yolo_weights_browse_clicked
        )

        preset_row = QtWidgets.QWidget(self.yolo_model_groupbox)
        preset_row_layout = QtWidgets.QHBoxLayout(preset_row)
        preset_row_layout.setContentsMargins(0, 0, 0, 0)
        preset_row_layout.addWidget(self.yolo_weights_combo, 1)
        preset_row_layout.addWidget(self.yolo_weights_browse_btn, 0)

        self.yolo_family_combo = QtWidgets.QComboBox(self.yolo_model_groupbox)
        populate_yolo_family_combo(self.yolo_family_combo, default="yolo11")
        self.yolo_family_combo.currentIndexChanged.connect(
            self.update_yolo_model_filename
        )

        self.yolo_task_combo = QtWidgets.QComboBox(self.yolo_model_groupbox)
        populate_yolo_task_combo(self.yolo_task_combo, default_task="seg")
        self.yolo_task_combo.currentTextChanged.connect(self.update_yolo_model_filename)

        self.yolo_size_combo = QtWidgets.QComboBox(self.yolo_model_groupbox)
        populate_yolo_size_combo(self.yolo_size_combo, default="n")
        self.yolo_size_combo.currentTextChanged.connect(self.update_yolo_model_filename)

        self.yolo_model_label = QtWidgets.QLabel(self.yolo_model_groupbox)
        self.yolo_model_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        def _on_preset_changed(_=None) -> None:
            wf = str(self.yolo_weights_combo.currentData() or "").strip()
            if wf:
                self.yolo_model_file = wf
                parsed = parse_yolo_weight_spec(wf)
                if parsed is not None:
                    family, task_label, size = parsed
                    self.yolo_family_combo.blockSignals(True)
                    fam_idx = self.yolo_family_combo.findData(family)
                    if fam_idx >= 0:
                        self.yolo_family_combo.setCurrentIndex(fam_idx)
                    self.yolo_family_combo.blockSignals(False)

                    self.yolo_task_combo.blockSignals(True)
                    self.yolo_task_combo.setCurrentText(task_label)
                    self.yolo_task_combo.blockSignals(False)

                    self.yolo_size_combo.blockSignals(True)
                    self.yolo_size_combo.setCurrentText(size)
                    self.yolo_size_combo.blockSignals(False)
            self._update_yolo_resume_enabled()
            self._update_yolo_model_label()

        self.yolo_weights_combo.currentIndexChanged.connect(_on_preset_changed)

        grid.addWidget(QtWidgets.QLabel("Weights / Recent"), 0, 0)
        grid.addWidget(preset_row, 0, 1, 1, 5)
        grid.addWidget(QtWidgets.QLabel("Family"), 1, 0)
        grid.addWidget(self.yolo_family_combo, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Task"), 1, 2)
        grid.addWidget(self.yolo_task_combo, 1, 3)
        grid.addWidget(QtWidgets.QLabel("Size"), 1, 4)
        grid.addWidget(self.yolo_size_combo, 1, 5)
        grid.addWidget(self.yolo_model_label, 2, 0, 1, 6)

        if self.yolo_model_file:
            select_or_insert_yolo_weight(self.yolo_weights_combo, self.yolo_model_file)
            _on_preset_changed()
        else:
            self.update_yolo_model_filename()

        self._update_yolo_model_label()

    def _build_device_selector(self) -> None:
        self.yolo_device_combo = QtWidgets.QComboBox(self)
        populate_yolo_device_combo(
            self.yolo_device_combo, default_device=self.yolo_device
        )
        self.yolo_device_combo.currentIndexChanged.connect(self._on_device_changed)

    def _build_basic_tab(self) -> None:
        self.tabs = QtWidgets.QTabWidget(self)
        self.basic_tab = QtWidgets.QWidget(self.tabs)
        self.tabs.addTab(self.basic_tab, "Basic")

        grid = QtWidgets.QGridLayout(self.basic_tab)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        self.training_groupbox = QtWidgets.QGroupBox("Training", self.basic_tab)
        self._training_form = QtWidgets.QFormLayout(self.training_groupbox)
        self._training_form.setLabelAlignment(QtCore.Qt.AlignRight)
        self._training_form.setFormAlignment(QtCore.Qt.AlignTop)

        self._training_form.addRow("Preset", self.yolo_preset_combo)
        self._training_form.addRow("Device", self.yolo_device_combo)
        self._training_form.addRow("Batch size", self.batch_spin)
        self._training_form.addRow("Image size", self.imgsz_spin)
        self._training_form.addRow("Epochs", self.epochs_spin)
        self._training_form.addRow("Max iterations", self.max_iter_spin)
        self._training_form.addRow("", self.yolo_plots_checkbox)

        self.io_groupbox = QtWidgets.QGroupBox("Data && Output", self.basic_tab)
        self._io_form = QtWidgets.QFormLayout(self.io_groupbox)
        self._io_form.setLabelAlignment(QtCore.Qt.AlignRight)
        self._io_form.setFormAlignment(QtCore.Qt.AlignTop)

        self._io_config_row = QtWidgets.QWidget(self)
        io_cfg_layout = QtWidgets.QHBoxLayout(self._io_config_row)
        io_cfg_layout.setContentsMargins(0, 0, 0, 0)
        io_cfg_layout.addWidget(self.configFileLineEdit, 1)
        io_cfg_layout.addWidget(self.configFileButton, 0)
        io_cfg_layout.addWidget(self.configFolderButton, 0)

        self._io_model_row = self._make_row(
            self.trainedModelLineEdit, self.trainedModelButton
        )
        self._io_out_row = self._make_row(self.outDirLineEdit, self.outDirButton)

        self._io_config_label = QtWidgets.QLabel("Dataset YAML", self.io_groupbox)
        self._io_model_label = QtWidgets.QLabel("Checkpoint (.pt)", self.io_groupbox)
        self._io_out_label = QtWidgets.QLabel("Output directory", self.io_groupbox)

        self._io_form.addRow(self._io_config_label, self._io_config_row)
        self._io_form.addRow("", self.yolo_dataset_summary_label)
        self._io_form.addRow(self._io_model_label, self._io_model_row)
        self._io_form.addRow("", self.yolo_resume_checkbox)
        self._io_form.addRow(self._io_out_label, self._io_out_row)

        self.dino_data_format_combo = QtWidgets.QComboBox(self.io_groupbox)
        dino_formats = [
            ("Auto-detect (recommended)", "auto"),
            ("YOLO pose dataset", "yolo"),
            ("LabelMe JSON + spec", "labelme"),
            ("COCO keypoints spec", "coco"),
        ]
        dino_format_default = 0
        for idx, (label, value) in enumerate(dino_formats):
            self.dino_data_format_combo.addItem(label, userData=value)
            if str(value) == str(self.dino_data_format):
                dino_format_default = idx
        self.dino_data_format_combo.setCurrentIndex(dino_format_default)

        def _on_dino_format_changed(_=None) -> None:
            self.dino_data_format = str(
                self.dino_data_format_combo.currentData() or "auto"
            )
            if self.algo == "DINO KPSEG" and self.config_file:
                self._inspect_current_dataset(self.config_file)

        self.dino_data_format_combo.currentIndexChanged.connect(_on_dino_format_changed)
        self._io_form.addRow("Dataset format", self.dino_data_format_combo)

        grid.addWidget(self.yolo_model_groupbox, 0, 0, 1, 2)
        self._build_dino_model_selector()
        grid.addWidget(self.dino_model_groupbox, 0, 0, 1, 2)
        self._build_fastpose_model_selector()
        grid.addWidget(self.fastpose_model_groupbox, 0, 0, 1, 2)
        self._build_behavior_model_selector()
        grid.addWidget(self.behavior_model_groupbox, 0, 0, 1, 2)
        self._build_polygon_model_selector()
        grid.addWidget(self.polygon_model_groupbox, 0, 0, 1, 2)

        grid.addWidget(self.training_groupbox, 1, 0, 1, 1)
        grid.addWidget(self.io_groupbox, 1, 1, 1, 1)

        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 7)

    def _build_advanced_tab(self) -> None:
        self.advanced_tab = QtWidgets.QWidget(self.tabs)
        self.tabs.addTab(self.advanced_tab, "Advanced")

        layout = QtWidgets.QVBoxLayout(self.advanced_tab)
        layout.setContentsMargins(10, 10, 10, 10)

        self.yolo_hyperparams_groupbox = self._build_yolo_hyperparams_groupbox()
        self.dino_hyperparams_groupbox = self._build_dino_hyperparams_groupbox()
        self.rcnn_hyperparams_groupbox = self._build_rcnn_hyperparams_groupbox()
        self.fastpose_hyperparams_groupbox = self._build_fastpose_hyperparams_groupbox()
        self.behavior_hyperparams_groupbox = self._build_behavior_hyperparams_groupbox()
        self.tcn_hyperparams_groupbox = self._build_tcn_hyperparams_groupbox()
        self.polygon_hyperparams_groupbox = self._build_polygon_hyperparams_groupbox()

        self._adv_non_dino_scroll = QtWidgets.QScrollArea(self.advanced_tab)
        self._adv_non_dino_scroll.setWidgetResizable(True)
        self._adv_non_dino_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        container = QtWidgets.QWidget(self._adv_non_dino_scroll)
        stack = QtWidgets.QVBoxLayout(container)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(self.yolo_hyperparams_groupbox)
        stack.addWidget(self.rcnn_hyperparams_groupbox)
        stack.addWidget(self.fastpose_hyperparams_groupbox)
        stack.addWidget(self.behavior_hyperparams_groupbox)
        stack.addWidget(self.tcn_hyperparams_groupbox)
        stack.addWidget(self.polygon_hyperparams_groupbox)
        stack.addStretch(1)

        self._adv_non_dino_scroll.setWidget(container)
        layout.addWidget(self._adv_non_dino_scroll, 1)
        layout.addWidget(self.dino_hyperparams_groupbox, 1)

    def _build_footer(self) -> None:
        self.summary_strip_label = QtWidgets.QLabel("", self)
        self.summary_strip_label.setWordWrap(True)
        self.summary_strip_label.setStyleSheet(
            f"color: {semantic_color('muted', widget=self)}; font-size: 11px;"
        )

        self.footer_row = QtWidgets.QHBoxLayout()
        self.footer_row.setSpacing(8)

        self.wizard_btn = QtWidgets.QPushButton("Guided Wizard…", self)
        self.wizard_btn.setToolTip(
            "Switch to the step-by-step Training Wizard with current settings"
        )
        self.wizard_btn.clicked.connect(self._on_open_wizard_clicked)
        self.footer_row.addWidget(self.wizard_btn)

        self.colab_btn = QtWidgets.QPushButton("Run on Google Colab…", self)
        self.colab_btn.setToolTip(
            "Open Google Colab Studio prefilled with this training configuration"
        )
        self.colab_btn.clicked.connect(self._on_open_colab_clicked)
        self.footer_row.addWidget(self.colab_btn)

        self.monitor_btn = QtWidgets.QPushButton("Training Monitor…", self)
        self.monitor_btn.setToolTip(
            "Open the unified Training Monitor & Visualization Dashboard"
        )
        self.monitor_btn.clicked.connect(self.open_monitor_requested.emit)
        self.footer_row.addWidget(self.monitor_btn)

        self.footer_row.addStretch(1)

        qbtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonbox = QtWidgets.QDialogButtonBox(qbtn, parent=self)
        ok_btn = self.buttonbox.button(QtWidgets.QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText("Start Training")
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)
        self.footer_row.addWidget(self.buttonbox)

    def _bind_spin_int(self, spin: QtWidgets.QSpinBox, attr: str) -> None:
        spin.valueChanged.connect(lambda v: setattr(self, attr, int(v)))

    def _bind_spin_float(self, spin: QtWidgets.QDoubleSpinBox, attr: str) -> None:
        spin.valueChanged.connect(lambda v: setattr(self, attr, float(v)))

    def _bind_checkbox(self, cb: QtWidgets.QCheckBox, attr: str) -> None:
        cb.stateChanged.connect(
            lambda _=None: setattr(self, attr, bool(cb.isChecked()))
        )

    def _bind_lineedit_str(self, le: QtWidgets.QLineEdit, attr: str) -> None:
        le.textChanged.connect(lambda text: setattr(self, attr, str(text).strip()))

    def _make_row(
        self, line_edit: QtWidgets.QLineEdit, button: QtWidgets.QPushButton
    ) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget(self)
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(line_edit, 1)
        layout.addWidget(button, 0)
        return row

    def _set_form_row_visible(
        self, form: QtWidgets.QFormLayout, field: QtWidgets.QWidget, visible: bool
    ) -> None:
        label = form.labelForField(field)
        if label is not None:
            label.setVisible(visible)
        field.setVisible(visible)

    def _build_yolo_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("YOLO Hyperparameters", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        def _bind_yolo_float(spin: QtWidgets.QDoubleSpinBox, attr: str) -> None:
            def _on_change(v: float) -> None:
                setattr(self, attr, float(v))
                self._mark_yolo_preset_custom()

            spin.valueChanged.connect(_on_change)

        def _bind_yolo_int(spin: QtWidgets.QSpinBox, attr: str) -> None:
            def _on_change(v: int) -> None:
                setattr(self, attr, int(v))
                self._mark_yolo_preset_custom()

            spin.valueChanged.connect(_on_change)

        lr0 = QtWidgets.QDoubleSpinBox(box)
        lr0.setDecimals(6)
        lr0.setRange(0.000001, 1.0)
        lr0.setSingleStep(0.001)
        lr0.setValue(float(self.yolo_lr0))
        _bind_yolo_float(lr0, "yolo_lr0")
        self._yolo_lr0_spin = lr0

        lrf = QtWidgets.QDoubleSpinBox(box)
        lrf.setDecimals(6)
        lrf.setRange(0.000001, 1.0)
        lrf.setSingleStep(0.001)
        lrf.setValue(float(self.yolo_lrf))
        _bind_yolo_float(lrf, "yolo_lrf")
        self._yolo_lrf_spin = lrf

        wd = QtWidgets.QDoubleSpinBox(box)
        wd.setDecimals(6)
        wd.setRange(0.0, 0.1)
        wd.setSingleStep(0.0001)
        wd.setValue(float(self.yolo_weight_decay))
        _bind_yolo_float(wd, "yolo_weight_decay")
        self._yolo_wd_spin = wd

        patience = QtWidgets.QSpinBox(box)
        patience.setRange(0, 1000)
        patience.setValue(int(self.yolo_patience))
        _bind_yolo_int(patience, "yolo_patience")
        self._yolo_patience_spin = patience

        close_mosaic = QtWidgets.QSpinBox(box)
        close_mosaic.setRange(0, 100)
        close_mosaic.setValue(int(self.yolo_close_mosaic))
        _bind_yolo_int(close_mosaic, "yolo_close_mosaic")
        self._yolo_close_mosaic_spin = close_mosaic

        freeze = QtWidgets.QSpinBox(box)
        freeze.setRange(0, 24)
        freeze.setValue(int(self.yolo_freeze))
        freeze.setToolTip(
            "Freeze leading backbone layers (e.g. 10) for small-dataset fine-tuning. 0 trains all layers."
        )
        _bind_yolo_int(freeze, "yolo_freeze")
        self._yolo_freeze_spin = freeze

        optimizer = QtWidgets.QComboBox(box)
        optimizer_options = [
            ("Auto", "auto"),
            ("SGD", "SGD"),
            ("Adam", "Adam"),
            ("AdamW", "AdamW"),
        ]
        default_idx = 0
        for idx, (label, value) in enumerate(optimizer_options):
            optimizer.addItem(label, userData=value)
            if str(value).lower() == str(self.yolo_optimizer).lower():
                default_idx = idx
        optimizer.setCurrentIndex(default_idx)

        def _on_opt_changed(_=None) -> None:
            self.yolo_optimizer = str(optimizer.currentData())
            self._mark_yolo_preset_custom()

        optimizer.currentIndexChanged.connect(_on_opt_changed)
        self._yolo_optimizer_combo = optimizer

        cos_lr = QtWidgets.QCheckBox("Cosine LR schedule", box)
        cos_lr.setChecked(bool(self.yolo_cos_lr))

        def _on_cos_lr_changed(_=None) -> None:
            self.yolo_cos_lr = bool(cos_lr.isChecked())
            self._mark_yolo_preset_custom()

        cos_lr.stateChanged.connect(_on_cos_lr_changed)
        self._yolo_cos_lr_cb = cos_lr

        cache = QtWidgets.QComboBox(box)
        cache_options = [
            ("Off", False),
            ("RAM", True),
            ("Disk", "disk"),
        ]
        cache_default_idx = 0
        for idx, (label, value) in enumerate(cache_options):
            cache.addItem(label, userData=value)
            if value == self.yolo_cache:
                cache_default_idx = idx
        cache.setCurrentIndex(cache_default_idx)

        def _on_cache_changed(_=None) -> None:
            self.yolo_cache = cache.currentData()
            self._mark_yolo_preset_custom()

        cache.currentIndexChanged.connect(_on_cache_changed)
        self._yolo_cache_combo = cache

        form.addRow("Learning rate (lr0)", lr0)
        form.addRow("Final LR fraction (lrf)", lrf)
        form.addRow("Weight decay", wd)
        form.addRow("Early stop patience", patience)
        form.addRow("Close mosaic (epoch)", close_mosaic)
        form.addRow("Freeze backbone layers", freeze)
        form.addRow("Optimizer", optimizer)
        form.addRow("Dataset cache", cache)
        form.addRow("", cos_lr)
        return box

    def _build_rcnn_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Torchvision R-CNN Hyperparameters", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)
        self._rcnn_form = form

        arch_combo = QtWidgets.QComboBox(box)
        for label, value in MASKRCNN_ARCH_CHOICES:
            arch_combo.addItem(label, userData=value)
        arch_idx = arch_combo.findData(self.maskrcnn_arch)
        if arch_idx >= 0:
            arch_combo.setCurrentIndex(arch_idx)

        def _on_arch_changed(_=None) -> None:
            self.maskrcnn_arch = str(arch_combo.currentData() or "resnet50_fpn_v2")
            self._update_summary_strip()

        arch_combo.currentIndexChanged.connect(_on_arch_changed)
        self._maskrcnn_arch_combo = arch_combo

        base_lr = QtWidgets.QDoubleSpinBox(box)
        base_lr.setDecimals(6)
        base_lr.setRange(1e-6, 1.0)
        base_lr.setSingleStep(0.0005)
        base_lr.setValue(float(self.rcnn_base_lr))
        self._bind_spin_float(base_lr, "rcnn_base_lr")
        base_lr.valueChanged.connect(lambda _=None: self._update_summary_strip())
        self._rcnn_base_lr_spin = base_lr

        score_thr = QtWidgets.QDoubleSpinBox(box)
        score_thr.setDecimals(2)
        score_thr.setRange(0.01, 0.99)
        score_thr.setSingleStep(0.05)
        score_thr.setValue(float(self.rcnn_score_threshold))
        self._bind_spin_float(score_thr, "rcnn_score_threshold")
        self._rcnn_score_threshold_spin = score_thr

        ckpt_period = QtWidgets.QSpinBox(box)
        ckpt_period.setRange(50, 50000)
        ckpt_period.setSingleStep(100)
        ckpt_period.setValue(int(self.rcnn_checkpoint_period))
        self._bind_spin_int(ckpt_period, "rcnn_checkpoint_period")
        self._rcnn_checkpoint_period_spin = ckpt_period

        form.addRow("Backbone architecture", arch_combo)
        form.addRow("Base learning rate", base_lr)
        form.addRow("Score threshold", score_thr)
        form.addRow("Checkpoint period (iters)", ckpt_period)
        return box
