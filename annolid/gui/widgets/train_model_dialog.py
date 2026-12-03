from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qtpy import QtCore, QtWidgets

from annolid.utils.devices import get_device
from annolid.gui.models_registry import PATCH_SIMILARITY_DEFAULT_MODEL
from annolid.gui.widgets.dino_training_ui_shared import (
    apply_dino_bce_control_state,
    apply_dino_head_control_state,
    configure_dino_model_combo,
    create_dino_head_loss_controls,
)
from annolid.gui.widgets.yolo_training_ui_shared import (
    compute_weight_for_selectors,
    default_yolo_plots_enabled,
    format_yolo_dataset_summary,
    format_yolo_weight_display,
    get_yolo_train_preset,
    parse_yolo_weight_spec,
    populate_yolo_device_combo,
    populate_yolo_family_combo,
    populate_yolo_preset_combo,
    populate_yolo_size_combo,
    populate_yolo_task_combo,
    populate_yolo_weight_combo,
    select_or_insert_yolo_weight,
    task_key_to_label,
    yolo_registry_weight_configs,
)
from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.yolo import (
    YOLO_MODEL_SIZES as YOLO11_MODEL_SIZES,  # noqa: F401
    YOLO_TASK_SUFFIXES as YOLO11_TASK_SUFFIXES,  # noqa: F401
)

logger = logging.getLogger(__name__)


class TrainModelDialog(QtWidgets.QDialog):
    """
    Training dialog supporting:
      - Classic trainer (MaskRCNN-style)
      - YOLO training (Ultralytics)
      - DINO KPSEG training

    Refactor highlights:
      - No hardcoded 'yolo11n-seg.pt'
      - YOLO weights chosen from MODEL_REGISTRY (preset dropdown) + optional browse
      - Small binding helpers to reduce repetitive lambdas
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle("Train Models")

        # -------------------- Defaults (consumed by annolid/gui/app.py)
        self.batch_size = 8
        self.algo = "MaskRCNN"
        self.config_file: Optional[str] = None
        self.out_dir: Optional[str] = None
        self.max_iterations = 2000
        self.trained_model: Optional[str] = None

        # YOLO defaults
        self.image_size = 640
        self.epochs = 100
        self.yolo_epochs = 100
        self.dino_epochs = 210
        self.yolo_device = self._default_yolo_device()
        self.yolo_plots = default_yolo_plots_enabled()
        self.yolo_preset = "balanced"
        self.yolo_resume = False

        # IMPORTANT: choose YOLO weights from registry (no hardcode)
        self.yolo_model_file = self._default_yolo_weight_from_registry()

        # DinoKPSEG defaults
        self.dino_model_name = PATCH_SIMILARITY_DEFAULT_MODEL
        self.dino_data_format = "auto"
        self.dino_short_side = int(dino_defaults.SHORT_SIDE)
        self.dino_layers = str(dino_defaults.LAYERS)
        self.dino_radius_px = float(dino_defaults.RADIUS_PX)
        self.dino_hidden_dim = int(dino_defaults.HIDDEN_DIM)
        self.dino_head_type = "conv"
        self.dino_attn_heads = int(dino_defaults.ATTN_HEADS)
        self.dino_attn_layers = int(dino_defaults.ATTN_LAYERS)
        self.dino_lr_pair_loss_weight = float(dino_defaults.LR_PAIR_LOSS_WEIGHT)
        self.dino_lr_pair_margin_px = float(dino_defaults.LR_PAIR_MARGIN_PX)
        self.dino_lr_side_loss_weight = float(dino_defaults.LR_SIDE_LOSS_WEIGHT)
        self.dino_lr_side_loss_margin = float(dino_defaults.LR_SIDE_LOSS_MARGIN)
        self.dino_obj_loss_weight = float(dino_defaults.OBJ_LOSS_WEIGHT)
        self.dino_box_loss_weight = float(dino_defaults.BOX_LOSS_WEIGHT)
        self.dino_inst_loss_weight = float(dino_defaults.INST_LOSS_WEIGHT)
        self.dino_multitask_aux_warmup_epochs = int(
            dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS
        )
        self.dino_lr = 5e-4
        self.dino_freeze_bn: Optional[bool] = None
        self.dino_threshold = float(dino_defaults.THRESHOLD)
        self.dino_bce_type = str(dino_defaults.BCE_TYPE)
        self.dino_focal_alpha = float(dino_defaults.FOCAL_ALPHA)
        self.dino_focal_gamma = float(dino_defaults.FOCAL_GAMMA)
        self.dino_coord_warmup_epochs = int(dino_defaults.COORD_WARMUP_EPOCHS)
        self.dino_radius_schedule = str(dino_defaults.RADIUS_SCHEDULE)
        self.dino_radius_start_px = float(dino_defaults.RADIUS_START_PX)
        self.dino_radius_end_px = float(dino_defaults.RADIUS_END_PX)
        self.dino_overfit_n = 0
        self.dino_cache_features = True
        self.dino_patience = int(dino_defaults.EARLY_STOP_PATIENCE)
        self.dino_min_delta = float(dino_defaults.EARLY_STOP_MIN_DELTA)
        self.dino_min_epochs = int(dino_defaults.EARLY_STOP_MIN_EPOCHS)
        self.dino_best_metric = str(dino_defaults.BEST_METRIC)
        self.dino_early_stop_metric = str(dino_defaults.EARLY_STOP_METRIC)
        self.dino_pck_weighted_weights = str(dino_defaults.PCK_WEIGHTED_WEIGHTS)
        self.dino_augment_enabled = bool(dino_defaults.AUGMENT_ENABLED)
        self.dino_hflip_prob = float(dino_defaults.HFLIP)
        self.dino_degrees = float(dino_defaults.DEGREES)
        self.dino_translate = float(dino_defaults.TRANSLATE)
        self.dino_scale = float(dino_defaults.SCALE)
        self.dino_brightness = float(dino_defaults.BRIGHTNESS)
        self.dino_contrast = float(dino_defaults.CONTRAST)
        self.dino_saturation = float(dino_defaults.SATURATION)
        self.dino_seed = -1
        self.dino_tb_add_graph = False
        self.dino_tb_projector = bool(dino_defaults.TB_PROJECTOR)
        self.dino_tb_projector_split = str(dino_defaults.TB_PROJECTOR_SPLIT)
        self.dino_tb_projector_max_images = int(dino_defaults.TB_PROJECTOR_MAX_IMAGES)
        self.dino_tb_projector_max_patches = int(dino_defaults.TB_PROJECTOR_MAX_PATCHES)
        self.dino_tb_projector_per_image_per_keypoint = int(
            dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT
        )
        self.dino_tb_projector_pos_threshold = float(
            dino_defaults.TB_PROJECTOR_POS_THRESHOLD
        )
        self.dino_tb_projector_crop_px = int(dino_defaults.TB_PROJECTOR_CROP_PX)
        self.dino_tb_projector_sprite_border_px = int(
            dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX
        )
        self.dino_tb_projector_add_negatives = bool(
            dino_defaults.TB_PROJECTOR_ADD_NEGATIVES
        )
        self.dino_tb_projector_neg_threshold = float(
            dino_defaults.TB_PROJECTOR_NEG_THRESHOLD
        )
        self.dino_tb_projector_negatives_per_image = int(
            dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE
        )
        self.dino_auto_safe_mode = True
        self.dino_workers = 0
        self.dino_max_cpu_threads = 8
        self.dino_max_interop_threads = 1
        self.dino_auto_report_enabled = True
        self.dino_auto_report_split = "test"
        self.dino_auto_report_fallback_to_val = True
        self.dino_auto_report_thresholds = "4,8,16"
        self.dino_auto_report_per_keypoint = False
        self.dino_auto_report_paper = True

        # YOLO hyperparams (Advanced tab)
        self.yolo_lr0 = 0.01
        self.yolo_lrf = 0.01
        self.yolo_weight_decay = 0.0005
        self.yolo_patience = 50
        self.yolo_close_mosaic = 10
        self.yolo_optimizer = "auto"
        self.yolo_cos_lr = True
        self.yolo_cache: Any = False  # False | True | "disk"
        self.yolo_freeze = 0
        self._applying_yolo_preset = False

        self._build_ui()
        self.update_ui_for_algorithm()

        self.resize(800, 580)
        self.setSizeGripEnabled(True)

    # -------------------- Public API used by app.py
    def get_yolo_train_overrides(self) -> Dict[str, Any]:
        overrides: Dict[str, Any] = {
            "lr0": float(self.yolo_lr0),
            "lrf": float(self.yolo_lrf),
            "weight_decay": float(self.yolo_weight_decay),
            "patience": int(self.yolo_patience),
            "close_mosaic": int(self.yolo_close_mosaic),
            "optimizer": str(self.yolo_optimizer),
            "cos_lr": bool(self.yolo_cos_lr),
            "cache": self.yolo_cache,
        }
        if int(self.yolo_freeze) > 0:
            overrides["freeze"] = int(self.yolo_freeze)
        return overrides

    # -------------------- UI construction
    def _build_ui(self) -> None:
        self._build_algo_selector()
        self._build_shared_inputs()
        self._build_yolo_model_selector()
        self._build_device_selector()
        self._build_basic_tab()
        self._build_advanced_tab()
        self._build_buttons()

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.groupBoxAlgo)
        layout.addWidget(self.tabs)
        layout.addWidget(self.buttonbox)

    def _build_algo_selector(self) -> None:
        self.groupBoxAlgo = QtWidgets.QGroupBox("Training Backend", self)
        row = QtWidgets.QHBoxLayout(self.groupBoxAlgo)

        self.radio_btn_maskrcnn = QtWidgets.QRadioButton("MaskRCNN", self.groupBoxAlgo)
        self.radio_btn_maskrcnn.setChecked(True)
        self.radio_btn_maskrcnn.toggled.connect(self.on_radio_button_checked)
        row.addWidget(self.radio_btn_maskrcnn)

        self.radio_btn_yolo = QtWidgets.QRadioButton("YOLO", self.groupBoxAlgo)
        self.radio_btn_yolo.toggled.connect(self.on_radio_button_checked)
        row.addWidget(self.radio_btn_yolo)

        self.radio_btn_dino_kpseg = QtWidgets.QRadioButton(
            "DINO KPSEG", self.groupBoxAlgo
        )
        self.radio_btn_dino_kpseg.toggled.connect(self.on_radio_button_checked)
        row.addWidget(self.radio_btn_dino_kpseg)

        self.radio_btn_keypoint_rcnn = QtWidgets.QRadioButton(
            "Keypoint RCNN", self.groupBoxAlgo
        )
        self.radio_btn_keypoint_rcnn.toggled.connect(self.on_radio_button_checked)
        row.addWidget(self.radio_btn_keypoint_rcnn)

        row.addStretch(1)

    def _build_shared_inputs(self) -> None:
        # Training inputs
        self.batch_spin = QtWidgets.QSpinBox(self)
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(int(self.batch_size))
        self._bind_spin_int(self.batch_spin, "batch_size")

        self.imgsz_spin = QtWidgets.QSpinBox(self)
        self.imgsz_spin.setRange(320, 1280)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(int(self.image_size))
        self._bind_spin_int(self.imgsz_spin, "image_size")

        self.epochs_spin = QtWidgets.QSpinBox(self)
        self.epochs_spin.setRange(1, 1000)
        self.epochs_spin.setValue(int(self.epochs))
        self.epochs_spin.valueChanged.connect(self._on_epochs_changed)

        self.max_iter_spin = QtWidgets.QSpinBox(self)
        self.max_iter_spin.setRange(100, 20000)
        self.max_iter_spin.setSingleStep(100)
        self.max_iter_spin.setValue(int(self.max_iterations))
        self._bind_spin_int(self.max_iter_spin, "max_iterations")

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
            "Resume interrupted run (exact epoch & optimizer state)", self
        )
        self.yolo_resume_checkbox.setChecked(bool(self.yolo_resume))
        self.yolo_resume_checkbox.setEnabled(False)
        self.yolo_resume_checkbox.setToolTip(
            "When checked, passes resume=True to Ultralytics (use with last.pt). "
            "Leave unchecked to fine-tune from a checkpoint on a new dataset or schedule."
        )
        self._bind_checkbox(self.yolo_resume_checkbox, "yolo_resume")

        # File inputs (shared)
        self.configFileLineEdit = QtWidgets.QLineEdit(self)
        self.configFileLineEdit.editingFinished.connect(self._on_config_line_edited)
        self.configFileButton = QtWidgets.QPushButton("Browse…", self)
        self.configFileButton.clicked.connect(self.on_config_file_button_clicked)
        self.configFolderButton = QtWidgets.QPushButton("Folder…", self)
        self.configFolderButton.setToolTip(
            "Select a YOLO dataset folder or COCO dataset folder directly."
        )
        self.configFolderButton.clicked.connect(self.on_config_folder_button_clicked)

        self.yolo_dataset_summary_label = QtWidgets.QLabel("", self)
        self.yolo_dataset_summary_label.setWordWrap(True)
        self.yolo_dataset_summary_label.setStyleSheet("color: #666; font-size: 11px;")
        self.yolo_dataset_summary_label.setVisible(False)

        self.trainedModelLineEdit = QtWidgets.QLineEdit(self)
        self.trainedModelLineEdit.setPlaceholderText(
            "Optional: local best.pt / last.pt for fine-tuning or resuming"
        )
        self.trainedModelLineEdit.textChanged.connect(
            self._on_trained_model_text_changed
        )
        self.trainedModelButton = QtWidgets.QPushButton("Browse…", self)
        self.trainedModelButton.clicked.connect(self.on_trained_model_button_clicked)

        self.outDirLineEdit = QtWidgets.QLineEdit(self)
        self.outDirButton = QtWidgets.QPushButton("Select…", self)
        self.outDirButton.clicked.connect(self.on_out_dir_button_clicked)

    # -------------------- YOLO weights selection (registry + convenience)
    def _yolo_weight_configs(self) -> List[Any]:
        """Return trainable YOLO configs from MODEL_REGISTRY."""
        return yolo_registry_weight_configs(include_yoloe=False)

    def _default_yolo_weight_from_registry(self) -> str:
        cfgs = self._yolo_weight_configs()
        return str(cfgs[0].weight_file) if cfgs else "yolo11n-seg.pt"

    def _compute_yolo_weight_name(
        self, task_text: str, size_text: str, *, family: Optional[str] = None
    ) -> str:
        fam = family
        if fam is None and hasattr(self, "yolo_family_combo"):
            fam = str(self.yolo_family_combo.currentData() or "yolo11")
        return compute_weight_for_selectors(
            family=str(fam or "yolo11"),
            task=task_text,
            size=size_text,
        )

    def _try_select_registry_weight(self, weight_file: str) -> bool:
        """Select preset combo item matching weight_file. Returns True if matched."""
        if not hasattr(self, "yolo_weights_combo"):
            return False
        target = str(weight_file or "").strip().lower()
        if not target:
            return False
        for i in range(self.yolo_weights_combo.count()):
            wf = str(self.yolo_weights_combo.itemData(i) or "").strip().lower()
            if wf == target:
                self.yolo_weights_combo.setCurrentIndex(i)
                return True
        return False

    def _parse_task_size_from_weight(
        self, weight_file: str
    ) -> Tuple[Optional[str], Optional[str]]:
        parsed = parse_yolo_weight_spec(weight_file)
        if parsed is None:
            return (None, None)
        _family, task_label, size = parsed
        return (task_label, size)

    def _update_yolo_model_label(self) -> None:
        wf = str(self.yolo_model_file or "").strip()
        if not wf:
            self.yolo_model_label.setText("Selected weights: (none)")
            return
        display = format_yolo_weight_display(wf)
        if display and display != wf:
            self.yolo_model_label.setText(f"Selected weights: {display}")
        else:
            self.yolo_model_label.setText(f"Selected weights: {wf}")

    def _build_yolo_model_selector(self) -> None:
        self.yolo_model_groupbox = QtWidgets.QGroupBox("YOLO Base Weights", self)
        grid = QtWidgets.QGridLayout(self.yolo_model_groupbox)

        # Preset dropdown from MODEL_REGISTRY + recent trained runs
        self.yolo_weights_combo = QtWidgets.QComboBox(self.yolo_model_groupbox)
        populate_yolo_weight_combo(
            self.yolo_weights_combo,
            default_weight=self.yolo_model_file,
            include_recent_runs=True,
        )

        # Optional browse button for custom weight path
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

        # Family + Task + Size selectors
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
            self._update_yolo_model_label()

        self.yolo_weights_combo.currentIndexChanged.connect(_on_preset_changed)

        # Layout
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

    def update_yolo_model_filename(self) -> None:
        task_text = self.yolo_task_combo.currentText()
        size_text = self.yolo_size_combo.currentText()
        computed = self._compute_yolo_weight_name(task_text, size_text)

        self.yolo_weights_combo.blockSignals(True)
        selected = select_or_insert_yolo_weight(self.yolo_weights_combo, computed)
        self.yolo_weights_combo.blockSignals(False)
        self.yolo_model_file = selected or computed
        self._update_yolo_model_label()

    def on_yolo_weights_browse_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Select YOLO Weights",
            directory=str(Path()),
            filter="Weights (*.pt *.pth);;All Files (*.*)",
        )
        if not path:
            return
        self.yolo_model_file = path
        self.yolo_weights_combo.blockSignals(True)
        select_or_insert_yolo_weight(self.yolo_weights_combo, path)
        self.yolo_weights_combo.blockSignals(False)
        self._update_yolo_model_label()

    # -------------------- DINO model selector
    def _build_dino_model_selector(self) -> None:
        self.dino_model_groupbox = QtWidgets.QGroupBox("DINO Backbone", self)
        form = QtWidgets.QFormLayout(self.dino_model_groupbox)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        self.dino_model_combo = QtWidgets.QComboBox(self.dino_model_groupbox)
        configure_dino_model_combo(
            self.dino_model_combo, default_identifier=str(self.dino_model_name)
        )

        self.dino_model_combo.currentIndexChanged.connect(
            lambda _=None: setattr(
                self,
                "dino_model_name",
                str(self.dino_model_combo.currentData() or "").strip(),
            )
        )

        short_side = QtWidgets.QSpinBox(self.dino_model_groupbox)
        short_side.setRange(224, 2048)
        short_side.setSingleStep(32)
        short_side.setValue(int(self.dino_short_side))
        self._bind_spin_int(short_side, "dino_short_side")

        layers = QtWidgets.QLineEdit(self.dino_model_groupbox)
        layers.setPlaceholderText("-1 or -2,-1")
        layers.setText(str(self.dino_layers))
        self._bind_lineedit_str(layers, "dino_layers")

        form.addRow("Model", self.dino_model_combo)
        form.addRow("Short side", short_side)
        form.addRow("Layers", layers)

    # -------------------- Device selector
    def _default_yolo_device(self) -> str:
        device = str(get_device() or "cpu").strip().lower()
        if device == "cuda":
            return "0"
        if device in {"cpu", "mps"}:
            return device
        return "cpu"

    def _build_device_selector(self) -> None:
        self.yolo_device_combo = QtWidgets.QComboBox(self)
        populate_yolo_device_combo(
            self.yolo_device_combo, default_device=self.yolo_device
        )
        self.yolo_device_combo.currentIndexChanged.connect(self._on_device_changed)

    # -------------------- Tabs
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

        self.io_groupbox = QtWidgets.QGroupBox("Data & Output", self.basic_tab)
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
        self.dino_data_format_combo.currentIndexChanged.connect(
            lambda _=None: setattr(
                self,
                "dino_data_format",
                str(self.dino_data_format_combo.currentData() or "auto"),
            )
        )
        self._io_form.addRow("Dataset format", self.dino_data_format_combo)

        # Both groupboxes are placed in the same grid cell; visibility toggled by algo.
        grid.addWidget(self.yolo_model_groupbox, 0, 0, 1, 2)
        self._build_dino_model_selector()
        grid.addWidget(self.dino_model_groupbox, 0, 0, 1, 2)

        grid.addWidget(self.training_groupbox, 1, 0, 1, 1)
        grid.addWidget(self.io_groupbox, 1, 1, 1, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def _build_advanced_tab(self) -> None:
        self.advanced_tab = QtWidgets.QWidget(self.tabs)
        self.tabs.addTab(self.advanced_tab, "Advanced")

        layout = QtWidgets.QVBoxLayout(self.advanced_tab)
        layout.setContentsMargins(10, 10, 10, 10)

        self.yolo_hyperparams_groupbox = self._build_yolo_hyperparams_groupbox()
        self.dino_hyperparams_groupbox = self._build_dino_hyperparams_groupbox()
        self.dino_augment_groupbox = self._build_dino_augment_groupbox()

        scroll = QtWidgets.QScrollArea(self.advanced_tab)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        container = QtWidgets.QWidget(self.advanced_tab)
        stack = QtWidgets.QVBoxLayout(container)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(self.yolo_hyperparams_groupbox)
        stack.addWidget(self.dino_hyperparams_groupbox)
        stack.addWidget(self.dino_augment_groupbox)
        stack.addStretch(1)

        scroll.setWidget(container)
        layout.addWidget(scroll)

    def _build_buttons(self) -> None:
        qbtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonbox = QtWidgets.QDialogButtonBox(qbtn, parent=self)
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)

    # -------------------- Binding helpers (small refactor)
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

    # -------------------- Helpers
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

    # -------------------- Callbacks
    def on_radio_button_checked(self) -> None:
        radio_btn = self.sender()
        if radio_btn and radio_btn.isChecked():
            self.algo = str(radio_btn.text())
            self.update_ui_for_algorithm()

    def update_ui_for_algorithm(self) -> None:
        yolo_selected = self.algo == "YOLO"
        dino_selected = self.algo == "DINO KPSEG"
        keypoint_selected = self.algo == "Keypoint RCNN"
        classic_selected = not (yolo_selected or dino_selected or keypoint_selected)

        if yolo_selected or dino_selected:
            target_epochs = int(self.yolo_epochs if yolo_selected else self.dino_epochs)
            if int(self.epochs_spin.value()) != int(target_epochs):
                self.epochs_spin.blockSignals(True)
                self.epochs_spin.setValue(int(target_epochs))
                self.epochs_spin.blockSignals(False)
            self.epochs = int(target_epochs)

        self.yolo_model_groupbox.setVisible(yolo_selected)
        self.dino_model_groupbox.setVisible(dino_selected)

        # Advanced tab enabled only for YOLO / DINO
        self.tabs.setTabEnabled(1, bool(yolo_selected or dino_selected))
        self.yolo_hyperparams_groupbox.setVisible(yolo_selected)
        self.dino_hyperparams_groupbox.setVisible(dino_selected)
        self.dino_augment_groupbox.setVisible(dino_selected)

        # Training form rows
        self._set_form_row_visible(
            self._training_form, self.yolo_preset_combo, yolo_selected
        )
        self._set_form_row_visible(
            self._training_form, self.yolo_device_combo, yolo_selected or dino_selected
        )
        self._set_form_row_visible(self._training_form, self.imgsz_spin, yolo_selected)
        self._set_form_row_visible(
            self._training_form, self.epochs_spin, yolo_selected or dino_selected
        )
        self._set_form_row_visible(
            self._training_form,
            self.max_iter_spin,
            classic_selected or keypoint_selected,
        )
        self._set_form_row_visible(
            self._training_form, self.yolo_plots_checkbox, yolo_selected
        )

        # Batch size tooltip
        self.batch_spin.setEnabled(True)
        if dino_selected:
            self.batch_spin.setToolTip(
                "DINO KPSEG supports batch_size > 1 via padded feature grids.\n"
                "Higher batch sizes use more memory; reduce if you hit OOM."
            )
        else:
            self.batch_spin.setToolTip("")

        # IO labels
        self._io_config_label.setText(
            "Dataset YAML / Folder"
            if yolo_selected
            else ("Dataset YAML / Spec" if dino_selected else "Config folder")
        )
        if keypoint_selected:
            self._io_config_label.setText("Dataset folder (COCO keypoints)")
        self._io_model_label.setText(
            "Fine-tune / Resume (.pt)" if yolo_selected else "Model weights (.pth)"
        )
        self.configFileButton.setText(
            "Browse YAML\u2026" if (yolo_selected or dino_selected) else "Browse\u2026"
        )
        self.configFolderButton.setVisible(yolo_selected)

        # Resume / model weights row — show for YOLO and Keypoint RCNN
        self._set_form_row_visible(
            self._io_form, self._io_model_row, bool(yolo_selected or keypoint_selected)
        )
        self._set_form_row_visible(
            self._io_form, self.yolo_resume_checkbox, bool(yolo_selected)
        )
        self._set_form_row_visible(
            self._io_form,
            self.yolo_dataset_summary_label,
            bool(yolo_selected and self.yolo_dataset_summary_label.text()),
        )
        self._set_form_row_visible(
            self._io_form, self.dino_data_format_combo, bool(dino_selected)
        )

        self._update_dino_augment_enabled_state()

    def _on_epochs_changed(self, value: int) -> None:
        self.epochs = int(value)
        if self.algo == "DINO KPSEG":
            self.dino_epochs = int(value)
        elif self.algo == "YOLO":
            self.yolo_epochs = int(value)

    def _on_device_changed(self) -> None:
        value = self.yolo_device_combo.currentData()
        self.yolo_device = str(value or "").strip().lower()

    def _on_yolo_preset_changed(self) -> None:
        key = str(self.yolo_preset_combo.currentData() or "").strip().lower()
        self.yolo_preset = key or "custom"
        if not key or key == "custom":
            return
        try:
            preset = get_yolo_train_preset(key)
        except ValueError:
            return
        self.apply_yolo_preset(preset.key)

    def apply_yolo_preset(self, preset_key: str) -> None:
        """Apply a curated YOLO fine-tuning preset to Basic and Advanced controls."""
        preset = get_yolo_train_preset(preset_key)
        self._applying_yolo_preset = True
        try:
            self.yolo_preset = preset.key
            idx = self.yolo_preset_combo.findData(preset.key)
            if idx >= 0 and self.yolo_preset_combo.currentIndex() != idx:
                self.yolo_preset_combo.blockSignals(True)
                self.yolo_preset_combo.setCurrentIndex(idx)
                self.yolo_preset_combo.blockSignals(False)

            self.yolo_epochs = int(preset.epochs)
            if self.algo == "YOLO":
                self.epochs_spin.setValue(int(preset.epochs))
            self.batch_spin.setValue(int(preset.batch))
            self.imgsz_spin.setValue(int(preset.imgsz))

            self.yolo_lr0 = float(preset.lr0)
            self.yolo_lrf = float(preset.lrf)
            self.yolo_weight_decay = float(preset.weight_decay)
            self.yolo_patience = int(preset.patience)
            self.yolo_close_mosaic = int(preset.close_mosaic)
            self.yolo_optimizer = str(preset.optimizer)
            self.yolo_cos_lr = bool(preset.cos_lr)
            self.yolo_cache = preset.cache
            self.yolo_freeze = int(preset.freeze)

            if hasattr(self, "_yolo_lr0_spin"):
                self._yolo_lr0_spin.setValue(float(preset.lr0))
                self._yolo_lrf_spin.setValue(float(preset.lrf))
                self._yolo_wd_spin.setValue(float(preset.weight_decay))
                self._yolo_patience_spin.setValue(int(preset.patience))
                self._yolo_close_mosaic_spin.setValue(int(preset.close_mosaic))
                self._yolo_freeze_spin.setValue(int(preset.freeze))
                self._yolo_cos_lr_cb.setChecked(bool(preset.cos_lr))

                for i in range(self._yolo_optimizer_combo.count()):
                    if (
                        str(self._yolo_optimizer_combo.itemData(i)).lower()
                        == str(preset.optimizer).lower()
                    ):
                        self._yolo_optimizer_combo.setCurrentIndex(i)
                        break
                for i in range(self._yolo_cache_combo.count()):
                    if self._yolo_cache_combo.itemData(i) == preset.cache:
                        self._yolo_cache_combo.setCurrentIndex(i)
                        break
        finally:
            self._applying_yolo_preset = False

    def _on_config_line_edited(self) -> None:
        text = self.configFileLineEdit.text().strip()
        self.config_file = text or None
        if self.algo == "YOLO" and text:
            self._inspect_yolo_dataset_path(text)

    def _inspect_yolo_dataset_path(self, path_str: str) -> None:
        if not path_str:
            self.yolo_dataset_summary_label.setText("")
            self._set_form_row_visible(
                self._io_form, self.yolo_dataset_summary_label, False
            )
            return
        try:
            from annolid.yolo.dataset_prep import inspect_yolo_dataset

            summary = inspect_yolo_dataset(path_str)
        except Exception:
            return
        if not summary.is_valid:
            msg = "; ".join(summary.issues[:2])
            self.yolo_dataset_summary_label.setStyleSheet(
                "color: #b45309; font-size: 11px;"
            )
            self.yolo_dataset_summary_label.setText(f"Dataset check: {msg}")
            self._set_form_row_visible(
                self._io_form, self.yolo_dataset_summary_label, True
            )
            return

        self.yolo_dataset_summary_label.setStyleSheet(
            "color: #15803d; font-size: 11px;"
        )
        self.yolo_dataset_summary_label.setText(format_yolo_dataset_summary(summary))
        self._set_form_row_visible(self._io_form, self.yolo_dataset_summary_label, True)
        # Auto-sync YOLO task selector when dataset task is unambiguous
        if summary.task in {"detect", "seg", "pose", "obb", "cls"}:
            task_label = task_key_to_label(summary.task)
            if task_label and self.yolo_task_combo.currentText() != task_label:
                self.yolo_task_combo.setCurrentText(task_label)

    def on_config_file_button_clicked(self) -> None:
        file_dialog = QtWidgets.QFileDialog(self)
        file_dialog.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if self.algo in {"YOLO", "DINO KPSEG"}:
            file_dialog.setNameFilter("YAML files (*.yaml *.yml)")
        else:
            file_dialog.setNameFilter("All files (*)")

        if file_dialog.exec_():
            selected_files = file_dialog.selectedFiles()
            if selected_files:
                self.config_file = selected_files[0]
                self.configFileLineEdit.setText(self.config_file)
                if self.algo == "YOLO":
                    self._inspect_yolo_dataset_path(self.config_file)

    def on_config_folder_button_clicked(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select YOLO or COCO Dataset Folder"
        )
        if folder:
            self.config_file = folder
            self.configFileLineEdit.setText(folder)
            if self.algo == "YOLO":
                self._inspect_yolo_dataset_path(folder)

    def _on_trained_model_text_changed(self, text: str) -> None:
        cleaned = str(text or "").strip()
        self.trained_model = cleaned or None
        has_ckpt = bool(cleaned)
        self.yolo_resume_checkbox.setEnabled(has_ckpt)
        if not has_ckpt and self.yolo_resume_checkbox.isChecked():
            self.yolo_resume_checkbox.setChecked(False)

    def on_trained_model_button_clicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Select Model Checkpoint (Fine-tune / Resume)",
            directory=str(Path()),
            filter="YOLO/Model Weights (*.pt *.pth);;All Files (*.*)",
        )
        if selected:
            self.trained_model = selected
            self.trainedModelLineEdit.setText(selected)

    def on_out_dir_button_clicked(self) -> None:
        self.out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if self.out_dir:
            self.outDirLineEdit.setText(self.out_dir)

    # -------------------- Hyperparams (Advanced tab)
    def _build_yolo_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Hyperparameters", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        lr0 = QtWidgets.QDoubleSpinBox(box)
        lr0.setDecimals(6)
        lr0.setRange(0.000001, 1.0)
        lr0.setSingleStep(0.001)
        lr0.setValue(float(self.yolo_lr0))
        self._bind_spin_float(lr0, "yolo_lr0")
        self._yolo_lr0_spin = lr0

        lrf = QtWidgets.QDoubleSpinBox(box)
        lrf.setDecimals(6)
        lrf.setRange(0.000001, 1.0)
        lrf.setSingleStep(0.001)
        lrf.setValue(float(self.yolo_lrf))
        self._bind_spin_float(lrf, "yolo_lrf")
        self._yolo_lrf_spin = lrf

        wd = QtWidgets.QDoubleSpinBox(box)
        wd.setDecimals(6)
        wd.setRange(0.0, 0.1)
        wd.setSingleStep(0.0001)
        wd.setValue(float(self.yolo_weight_decay))
        self._bind_spin_float(wd, "yolo_weight_decay")
        self._yolo_wd_spin = wd

        patience = QtWidgets.QSpinBox(box)
        patience.setRange(0, 1000)
        patience.setValue(int(self.yolo_patience))
        self._bind_spin_int(patience, "yolo_patience")
        self._yolo_patience_spin = patience

        close_mosaic = QtWidgets.QSpinBox(box)
        close_mosaic.setRange(0, 100)
        close_mosaic.setValue(int(self.yolo_close_mosaic))
        self._bind_spin_int(close_mosaic, "yolo_close_mosaic")
        self._yolo_close_mosaic_spin = close_mosaic

        freeze = QtWidgets.QSpinBox(box)
        freeze.setRange(0, 24)
        freeze.setValue(int(self.yolo_freeze))
        freeze.setToolTip(
            "Freeze leading backbone layers (e.g. 10) for small-dataset fine-tuning. 0 trains all layers."
        )
        self._bind_spin_int(freeze, "yolo_freeze")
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
        optimizer.currentIndexChanged.connect(
            lambda _=None: setattr(self, "yolo_optimizer", str(optimizer.currentData()))
        )
        self._yolo_optimizer_combo = optimizer

        cos_lr = QtWidgets.QCheckBox("Cosine LR schedule", box)
        cos_lr.setChecked(bool(self.yolo_cos_lr))
        self._bind_checkbox(cos_lr, "yolo_cos_lr")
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
        cache.currentIndexChanged.connect(
            lambda _=None: setattr(self, "yolo_cache", cache.currentData())
        )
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

    def _build_dino_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("DINO KPSEG Hyperparameters", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        controls = create_dino_head_loss_controls(
            box,
            head_type=str(getattr(self, "dino_head_type", dino_defaults.HEAD_TYPE)),
            attn_heads=int(getattr(self, "dino_attn_heads", dino_defaults.ATTN_HEADS)),
            attn_layers=int(
                getattr(self, "dino_attn_layers", dino_defaults.ATTN_LAYERS)
            ),
            hidden_dim=int(getattr(self, "dino_hidden_dim", dino_defaults.HIDDEN_DIM)),
            threshold=float(getattr(self, "dino_threshold", dino_defaults.THRESHOLD)),
            bce_type=str(getattr(self, "dino_bce_type", dino_defaults.BCE_TYPE)),
            focal_alpha=float(
                getattr(self, "dino_focal_alpha", dino_defaults.FOCAL_ALPHA)
            ),
            focal_gamma=float(
                getattr(self, "dino_focal_gamma", dino_defaults.FOCAL_GAMMA)
            ),
            obj_loss_weight=float(
                getattr(self, "dino_obj_loss_weight", dino_defaults.OBJ_LOSS_WEIGHT)
            ),
            box_loss_weight=float(
                getattr(self, "dino_box_loss_weight", dino_defaults.BOX_LOSS_WEIGHT)
            ),
            inst_loss_weight=float(
                getattr(self, "dino_inst_loss_weight", dino_defaults.INST_LOSS_WEIGHT)
            ),
            multitask_aux_warmup_epochs=int(
                getattr(
                    self,
                    "dino_multitask_aux_warmup_epochs",
                    dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
                )
            ),
        )
        head_type = controls.head_type_combo

        def _on_head_changed(_=None) -> None:
            setattr(
                self,
                "dino_head_type",
                str(head_type.currentData() or dino_defaults.HEAD_TYPE),
            )
            self._update_dino_head_controls()

        head_type.currentIndexChanged.connect(_on_head_changed)
        self._dino_head_type_combo = head_type

        attn_heads = controls.attn_heads_spin
        self._bind_spin_int(attn_heads, "dino_attn_heads")
        self._dino_attn_heads_spin = attn_heads

        attn_layers = controls.attn_layers_spin
        self._bind_spin_int(attn_layers, "dino_attn_layers")
        self._dino_attn_layers_spin = attn_layers

        pair_w = QtWidgets.QDoubleSpinBox(box)
        pair_w.setDecimals(6)
        pair_w.setRange(0.0, 10.0)
        pair_w.setSingleStep(0.01)
        pair_w.setValue(float(getattr(self, "dino_lr_pair_loss_weight", 0.0)))
        self._bind_spin_float(pair_w, "dino_lr_pair_loss_weight")
        self._dino_pair_loss_weight = pair_w

        pair_margin = QtWidgets.QDoubleSpinBox(box)
        pair_margin.setDecimals(2)
        pair_margin.setRange(0.0, 256.0)
        pair_margin.setSingleStep(1.0)
        pair_margin.setValue(float(getattr(self, "dino_lr_pair_margin_px", 0.0)))
        self._bind_spin_float(pair_margin, "dino_lr_pair_margin_px")
        self._dino_pair_margin_px = pair_margin

        side_w = QtWidgets.QDoubleSpinBox(box)
        side_w.setDecimals(6)
        side_w.setRange(0.0, 10.0)
        side_w.setSingleStep(0.01)
        side_w.setValue(float(getattr(self, "dino_lr_side_loss_weight", 0.0)))
        self._bind_spin_float(side_w, "dino_lr_side_loss_weight")
        self._dino_side_loss_weight = side_w

        side_margin = QtWidgets.QDoubleSpinBox(box)
        side_margin.setDecimals(3)
        side_margin.setRange(0.0, 1.0)
        side_margin.setSingleStep(0.05)
        side_margin.setValue(float(getattr(self, "dino_lr_side_loss_margin", 0.0)))
        self._bind_spin_float(side_margin, "dino_lr_side_loss_margin")
        self._dino_side_loss_margin = side_margin

        obj_w = controls.obj_loss_weight_spin
        self._bind_spin_float(obj_w, "dino_obj_loss_weight")

        box_w = controls.box_loss_weight_spin
        self._bind_spin_float(box_w, "dino_box_loss_weight")

        inst_w = controls.inst_loss_weight_spin
        self._bind_spin_float(inst_w, "dino_inst_loss_weight")

        multitask_aux_warmup = controls.multitask_aux_warmup_spin
        self._bind_spin_int(multitask_aux_warmup, "dino_multitask_aux_warmup_epochs")

        self._dino_multitask_controls = list(controls.multitask_controls)

        lr = QtWidgets.QDoubleSpinBox(box)
        lr.setDecimals(6)
        lr.setRange(1e-6, 1.0)
        lr.setSingleStep(0.0005)
        lr.setValue(float(self.dino_lr))
        self._bind_spin_float(lr, "dino_lr")

        freeze_bn = QtWidgets.QComboBox(box)
        freeze_bn.addItem("Auto (<64 images)", userData=None)
        freeze_bn.addItem("Enabled", userData=True)
        freeze_bn.addItem("Disabled", userData=False)
        freeze_bn_default = getattr(self, "dino_freeze_bn", None)
        freeze_bn_idx = freeze_bn.findData(freeze_bn_default)
        if freeze_bn_idx >= 0:
            freeze_bn.setCurrentIndex(freeze_bn_idx)
        freeze_bn.currentIndexChanged.connect(
            lambda _=None: setattr(self, "dino_freeze_bn", freeze_bn.currentData())
        )

        radius = QtWidgets.QDoubleSpinBox(box)
        radius.setDecimals(2)
        radius.setRange(1.0, 64.0)
        radius.setSingleStep(0.5)
        radius.setValue(float(self.dino_radius_px))
        self._bind_spin_float(radius, "dino_radius_px")

        hidden = controls.hidden_dim_spin
        self._bind_spin_int(hidden, "dino_hidden_dim")

        thr = controls.threshold_spin
        self._bind_spin_float(thr, "dino_threshold")

        bce_type = controls.bce_type_combo

        def _on_bce_changed(_=None) -> None:
            setattr(
                self,
                "dino_bce_type",
                str(bce_type.currentData() or dino_defaults.BCE_TYPE),
            )
            self._update_dino_focal_controls()

        bce_type.currentIndexChanged.connect(_on_bce_changed)

        focal_alpha = controls.focal_alpha_spin
        self._bind_spin_float(focal_alpha, "dino_focal_alpha")

        focal_gamma = controls.focal_gamma_spin
        self._bind_spin_float(focal_gamma, "dino_focal_gamma")

        self._dino_focal_controls = list(controls.focal_controls)

        coord_warmup = QtWidgets.QSpinBox(box)
        coord_warmup.setRange(0, 1000)
        coord_warmup.setValue(int(getattr(self, "dino_coord_warmup_epochs", 0)))
        self._bind_spin_int(coord_warmup, "dino_coord_warmup_epochs")

        radius_schedule = QtWidgets.QComboBox(box)
        radius_schedule.addItem("None", userData="none")
        radius_schedule.addItem("Linear", userData="linear")
        radius_default = str(getattr(self, "dino_radius_schedule", "none") or "none")
        radius_idx = radius_schedule.findData(radius_default)
        if radius_idx >= 0:
            radius_schedule.setCurrentIndex(radius_idx)

        def _on_radius_schedule_changed(_=None) -> None:
            setattr(
                self,
                "dino_radius_schedule",
                str(radius_schedule.currentData() or "none"),
            )
            self._update_dino_radius_schedule_controls()

        radius_schedule.currentIndexChanged.connect(_on_radius_schedule_changed)

        radius_start = QtWidgets.QDoubleSpinBox(box)
        radius_start.setDecimals(2)
        radius_start.setRange(1.0, 128.0)
        radius_start.setSingleStep(0.5)
        radius_start.setValue(
            float(getattr(self, "dino_radius_start_px", self.dino_radius_px))
        )
        self._bind_spin_float(radius_start, "dino_radius_start_px")

        radius_end = QtWidgets.QDoubleSpinBox(box)
        radius_end.setDecimals(2)
        radius_end.setRange(1.0, 128.0)
        radius_end.setSingleStep(0.5)
        radius_end.setValue(
            float(getattr(self, "dino_radius_end_px", self.dino_radius_px))
        )
        self._bind_spin_float(radius_end, "dino_radius_end_px")

        self._dino_radius_controls = [radius_start, radius_end]

        overfit_n = QtWidgets.QSpinBox(box)
        overfit_n.setRange(0, 100000)
        overfit_n.setSingleStep(10)
        overfit_n.setValue(int(getattr(self, "dino_overfit_n", 0)))
        overfit_n.setToolTip(
            "Debug mode: use N training images and mirror into validation."
        )
        self._bind_spin_int(overfit_n, "dino_overfit_n")

        auto_safe_mode = QtWidgets.QCheckBox(
            "Auto safe mode (recommended for GUI responsiveness)", box
        )
        auto_safe_mode.setChecked(bool(getattr(self, "dino_auto_safe_mode", True)))

        def _on_auto_safe_mode_changed(_=None) -> None:
            setattr(self, "dino_auto_safe_mode", bool(auto_safe_mode.isChecked()))
            self._update_dino_resource_controls()

        auto_safe_mode.stateChanged.connect(_on_auto_safe_mode_changed)

        workers = QtWidgets.QSpinBox(box)
        workers.setRange(0, 16)
        workers.setValue(int(getattr(self, "dino_workers", 0)))
        workers.setToolTip("DataLoader workers. 0 keeps loading in the main process.")
        self._bind_spin_int(workers, "dino_workers")

        max_cpu_threads = QtWidgets.QSpinBox(box)
        max_cpu_threads.setRange(1, 64)
        max_cpu_threads.setValue(int(getattr(self, "dino_max_cpu_threads", 8)))
        max_cpu_threads.setToolTip(
            "Upper bound for torch CPU threads to keep the machine responsive."
        )
        self._bind_spin_int(max_cpu_threads, "dino_max_cpu_threads")

        max_interop_threads = QtWidgets.QSpinBox(box)
        max_interop_threads.setRange(1, 16)
        max_interop_threads.setValue(int(getattr(self, "dino_max_interop_threads", 1)))
        self._bind_spin_int(max_interop_threads, "dino_max_interop_threads")

        self._dino_resource_controls = [
            workers,
            max_cpu_threads,
            max_interop_threads,
        ]

        auto_report_enable = QtWidgets.QCheckBox(
            "Auto-run evaluation report after training", box
        )
        auto_report_enable.setChecked(
            bool(getattr(self, "dino_auto_report_enabled", True))
        )

        def _on_auto_report_changed(_=None) -> None:
            setattr(
                self, "dino_auto_report_enabled", bool(auto_report_enable.isChecked())
            )
            self._update_dino_auto_report_controls()

        auto_report_enable.stateChanged.connect(_on_auto_report_changed)

        auto_report_split = QtWidgets.QComboBox(box)
        auto_report_split.addItem("Test split", userData="test")
        auto_report_split.addItem("Validation split", userData="val")
        auto_report_split.addItem("Train split", userData="train")
        split_default = str(getattr(self, "dino_auto_report_split", "test") or "test")
        split_idx = auto_report_split.findData(split_default)
        if split_idx >= 0:
            auto_report_split.setCurrentIndex(split_idx)

        def _on_auto_report_split_changed(_=None) -> None:
            setattr(
                self,
                "dino_auto_report_split",
                str(auto_report_split.currentData() or "test"),
            )
            self._update_dino_auto_report_controls()

        auto_report_split.currentIndexChanged.connect(_on_auto_report_split_changed)

        auto_report_fallback = QtWidgets.QCheckBox(
            "If test split is missing, fallback to val", box
        )
        auto_report_fallback.setChecked(
            bool(getattr(self, "dino_auto_report_fallback_to_val", True))
        )
        auto_report_fallback.stateChanged.connect(
            lambda _=None: (
                setattr(
                    self,
                    "dino_auto_report_fallback_to_val",
                    bool(auto_report_fallback.isChecked()),
                ),
                self._update_dino_auto_report_controls(),
            )
        )

        auto_report_thresholds = QtWidgets.QLineEdit(box)
        auto_report_thresholds.setPlaceholderText("4,8,16")
        auto_report_thresholds.setText(
            str(getattr(self, "dino_auto_report_thresholds", "4,8,16"))
        )
        self._bind_lineedit_str(auto_report_thresholds, "dino_auto_report_thresholds")

        auto_report_per_kpt = QtWidgets.QCheckBox("Include per-keypoint metrics", box)
        auto_report_per_kpt.setChecked(
            bool(getattr(self, "dino_auto_report_per_keypoint", False))
        )
        auto_report_per_kpt.stateChanged.connect(
            lambda _=None: setattr(
                self,
                "dino_auto_report_per_keypoint",
                bool(auto_report_per_kpt.isChecked()),
            )
        )

        auto_report_paper = QtWidgets.QCheckBox(
            "Generate paper artifacts (JSON/MD/CSV/LaTeX)", box
        )
        auto_report_paper.setChecked(
            bool(getattr(self, "dino_auto_report_paper", True))
        )
        auto_report_paper.stateChanged.connect(
            lambda _=None: setattr(
                self, "dino_auto_report_paper", bool(auto_report_paper.isChecked())
            )
        )

        auto_report_hint = QtWidgets.QLabel(box)
        auto_report_hint.setWordWrap(True)
        auto_report_hint.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self._dino_auto_report_output_hint = auto_report_hint

        self._dino_auto_report_controls = [
            auto_report_split,
            auto_report_fallback,
            auto_report_thresholds,
            auto_report_per_kpt,
            auto_report_paper,
            auto_report_hint,
        ]
        self._dino_auto_report_split_control = auto_report_split
        self._dino_auto_report_fallback_control = auto_report_fallback

        cache = QtWidgets.QCheckBox("Cache frozen DINO features to disk", box)
        cache.setChecked(bool(self.dino_cache_features))
        self._bind_checkbox(cache, "dino_cache_features")

        tb_graph = QtWidgets.QCheckBox("Log model graph to TensorBoard (slow)", box)
        tb_graph.setChecked(bool(self.dino_tb_add_graph))
        self._bind_checkbox(tb_graph, "dino_tb_add_graph")

        tb_projector = QtWidgets.QCheckBox(
            "Write TensorBoard Projector embeddings (interactive)", box
        )
        tb_projector.setChecked(
            bool(getattr(self, "dino_tb_projector", dino_defaults.TB_PROJECTOR))
        )

        def _on_projector_changed(_=None) -> None:
            setattr(self, "dino_tb_projector", bool(tb_projector.isChecked()))
            self._update_dino_projector_enabled_state()

        tb_projector.stateChanged.connect(_on_projector_changed)

        tb_projector_split = QtWidgets.QComboBox(box)
        tb_projector_split.addItem("Validation (recommended)", userData="val")
        tb_projector_split.addItem("Train", userData="train")
        tb_projector_split.addItem("Both", userData="both")
        split_default = str(
            getattr(self, "dino_tb_projector_split", dino_defaults.TB_PROJECTOR_SPLIT)
            or dino_defaults.TB_PROJECTOR_SPLIT
        )
        idx = tb_projector_split.findData(split_default)
        if idx >= 0:
            tb_projector_split.setCurrentIndex(idx)
        tb_projector_split.currentIndexChanged.connect(
            lambda _=None: setattr(
                self,
                "dino_tb_projector_split",
                str(
                    tb_projector_split.currentData() or dino_defaults.TB_PROJECTOR_SPLIT
                ),
            )
        )

        tb_max_images = QtWidgets.QSpinBox(box)
        tb_max_images.setRange(1, 10_000)
        tb_max_images.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_max_images",
                    dino_defaults.TB_PROJECTOR_MAX_IMAGES,
                )
            )
        )
        self._bind_spin_int(tb_max_images, "dino_tb_projector_max_images")

        tb_max_patches = QtWidgets.QSpinBox(box)
        tb_max_patches.setRange(64, 200_000)
        tb_max_patches.setSingleStep(256)
        tb_max_patches.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_max_patches",
                    dino_defaults.TB_PROJECTOR_MAX_PATCHES,
                )
            )
        )
        self._bind_spin_int(tb_max_patches, "dino_tb_projector_max_patches")

        tb_per_image_per_kpt = QtWidgets.QSpinBox(box)
        tb_per_image_per_kpt.setRange(0, 1000)
        tb_per_image_per_kpt.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_per_image_per_keypoint",
                    dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT,
                )
            )
        )
        self._bind_spin_int(
            tb_per_image_per_kpt, "dino_tb_projector_per_image_per_keypoint"
        )

        tb_pos_thr = QtWidgets.QDoubleSpinBox(box)
        tb_pos_thr.setDecimals(3)
        tb_pos_thr.setRange(0.0, 1.0)
        tb_pos_thr.setSingleStep(0.05)
        tb_pos_thr.setValue(
            float(
                getattr(
                    self,
                    "dino_tb_projector_pos_threshold",
                    dino_defaults.TB_PROJECTOR_POS_THRESHOLD,
                )
            )
        )
        self._bind_spin_float(tb_pos_thr, "dino_tb_projector_pos_threshold")

        tb_crop = QtWidgets.QSpinBox(box)
        tb_crop.setRange(16, 512)
        tb_crop.setSingleStep(16)
        tb_crop.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_crop_px",
                    dino_defaults.TB_PROJECTOR_CROP_PX,
                )
            )
        )
        self._bind_spin_int(tb_crop, "dino_tb_projector_crop_px")

        tb_border = QtWidgets.QSpinBox(box)
        tb_border.setRange(0, 16)
        tb_border.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_sprite_border_px",
                    dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX,
                )
            )
        )
        self._bind_spin_int(tb_border, "dino_tb_projector_sprite_border_px")

        tb_add_negs = QtWidgets.QCheckBox("Also sample background patches", box)
        tb_add_negs.setChecked(
            bool(
                getattr(
                    self,
                    "dino_tb_projector_add_negatives",
                    dino_defaults.TB_PROJECTOR_ADD_NEGATIVES,
                )
            )
        )
        tb_add_negs.stateChanged.connect(
            lambda _=None: setattr(
                self, "dino_tb_projector_add_negatives", bool(tb_add_negs.isChecked())
            )
        )

        tb_neg_thr = QtWidgets.QDoubleSpinBox(box)
        tb_neg_thr.setDecimals(3)
        tb_neg_thr.setRange(0.0, 1.0)
        tb_neg_thr.setSingleStep(0.01)
        tb_neg_thr.setValue(
            float(
                getattr(
                    self,
                    "dino_tb_projector_neg_threshold",
                    dino_defaults.TB_PROJECTOR_NEG_THRESHOLD,
                )
            )
        )
        self._bind_spin_float(tb_neg_thr, "dino_tb_projector_neg_threshold")

        tb_negs_per_img = QtWidgets.QSpinBox(box)
        tb_negs_per_img.setRange(0, 10_000)
        tb_negs_per_img.setValue(
            int(
                getattr(
                    self,
                    "dino_tb_projector_negatives_per_image",
                    dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE,
                )
            )
        )
        self._bind_spin_int(tb_negs_per_img, "dino_tb_projector_negatives_per_image")

        self._dino_projector_controls = [
            tb_projector_split,
            tb_max_images,
            tb_max_patches,
            tb_per_image_per_kpt,
            tb_pos_thr,
            tb_crop,
            tb_border,
            tb_add_negs,
            tb_neg_thr,
            tb_negs_per_img,
        ]

        patience = QtWidgets.QSpinBox(box)
        patience.setRange(0, 1000)
        patience.setValue(int(self.dino_patience))
        self._bind_spin_int(patience, "dino_patience")

        min_delta = QtWidgets.QDoubleSpinBox(box)
        min_delta.setDecimals(6)
        min_delta.setRange(0.0, 1.0)
        min_delta.setSingleStep(0.0001)
        min_delta.setValue(float(self.dino_min_delta))
        self._bind_spin_float(min_delta, "dino_min_delta")

        min_epochs = QtWidgets.QSpinBox(box)
        min_epochs.setRange(0, 1000)
        min_epochs.setValue(int(self.dino_min_epochs))
        self._bind_spin_int(min_epochs, "dino_min_epochs")

        best_metric = QtWidgets.QComboBox(box)
        best_metric.addItem("PCK@8px (pose)", "pck@8px")
        best_metric.addItem("Weighted PCK (2/4/8/16px)", "pck_weighted")
        best_metric.addItem("Val loss", "val_loss")
        best_metric.addItem("Train loss (no val)", "train_loss")
        best_metric.setCurrentIndex(
            max(
                0,
                best_metric.findData(
                    getattr(self, "dino_best_metric", dino_defaults.BEST_METRIC)
                ),
            )
        )
        best_metric.currentIndexChanged.connect(
            lambda _=None: (
                setattr(
                    self,
                    "dino_best_metric",
                    str(best_metric.currentData() or dino_defaults.BEST_METRIC),
                ),
                self._update_dino_model_selection_controls(),
            )
        )

        early_stop_metric = QtWidgets.QComboBox(box)
        early_stop_metric.addItem("Same as best (auto)", "auto")
        early_stop_metric.addItem("PCK@8px (pose)", "pck@8px")
        early_stop_metric.addItem("Weighted PCK (2/4/8/16px)", "pck_weighted")
        early_stop_metric.addItem("Val loss", "val_loss")
        early_stop_metric.addItem("Train loss (no val)", "train_loss")
        early_stop_metric.setCurrentIndex(
            max(
                0,
                early_stop_metric.findData(
                    getattr(self, "dino_early_stop_metric", "auto")
                ),
            )
        )
        early_stop_metric.currentIndexChanged.connect(
            lambda _=None: (
                setattr(
                    self,
                    "dino_early_stop_metric",
                    str(early_stop_metric.currentData() or "auto"),
                ),
                self._update_dino_model_selection_controls(),
            )
        )

        pck_weights = QtWidgets.QLineEdit(box)
        pck_weights.setPlaceholderText("1,1,1,1")
        pck_weights.setText(
            str(
                getattr(
                    self,
                    "dino_pck_weighted_weights",
                    dino_defaults.PCK_WEIGHTED_WEIGHTS,
                )
            )
        )
        self._bind_lineedit_str(pck_weights, "dino_pck_weighted_weights")

        self._dino_best_metric_combo = best_metric
        self._dino_early_stop_metric_combo = early_stop_metric
        self._dino_pck_weighted_weights_edit = pck_weights

        # Form rows
        form.addRow("Head type", head_type)
        form.addRow("Relational heads", attn_heads)
        form.addRow("Relational layers", attn_layers)
        form.addRow("Pair loss weight", pair_w)
        form.addRow("Pair margin (px)", pair_margin)
        form.addRow("LR side loss weight", side_w)
        form.addRow("LR side loss margin", side_margin)
        form.addRow("Multitask objectness weight", obj_w)
        form.addRow("Multitask box weight", box_w)
        form.addRow("Multitask instance-mask weight", inst_w)
        form.addRow("Multitask aux warmup (epochs)", multitask_aux_warmup)
        form.addRow("Learning rate", lr)
        form.addRow("Freeze BatchNorm stats", freeze_bn)
        form.addRow("Circle radius (px)", radius)
        form.addRow("Radius schedule", radius_schedule)
        form.addRow("Radius start (px)", radius_start)
        form.addRow("Radius end (px)", radius_end)
        form.addRow("Head hidden dim", hidden)
        form.addRow("Mask threshold", thr)
        form.addRow("Mask BCE type", bce_type)
        form.addRow("Focal alpha", focal_alpha)
        form.addRow("Focal gamma", focal_gamma)
        form.addRow("Coord warmup (epochs)", coord_warmup)
        form.addRow("Overfit N (debug)", overfit_n)
        form.addRow("", auto_safe_mode)
        form.addRow("DataLoader workers", workers)
        form.addRow("Max CPU threads", max_cpu_threads)
        form.addRow("Max interop threads", max_interop_threads)
        form.addRow("", auto_report_enable)
        form.addRow("Auto-report split", auto_report_split)
        form.addRow("", auto_report_fallback)
        form.addRow("Auto-report PCK thresholds", auto_report_thresholds)
        form.addRow("", auto_report_per_kpt)
        form.addRow("", auto_report_paper)
        form.addRow("Auto-report output", auto_report_hint)
        form.addRow("Best checkpoint metric", best_metric)
        form.addRow("Early stop metric", early_stop_metric)
        form.addRow("Weighted PCK weights", pck_weights)
        form.addRow("Early stop patience (0=off)", patience)
        form.addRow("Early stop min delta", min_delta)
        form.addRow("Early stop min epochs", min_epochs)
        form.addRow("", tb_graph)
        form.addRow("", tb_projector)
        form.addRow("Projector split", tb_projector_split)
        form.addRow("Projector max images", tb_max_images)
        form.addRow("Projector max patches", tb_max_patches)
        form.addRow("Projector patches / image / kpt", tb_per_image_per_kpt)
        form.addRow("Projector pos threshold", tb_pos_thr)
        form.addRow("Projector crop (px)", tb_crop)
        form.addRow("Projector border (px)", tb_border)
        form.addRow("", tb_add_negs)
        form.addRow("Projector neg threshold", tb_neg_thr)
        form.addRow("Projector negatives / image", tb_negs_per_img)
        form.addRow("", cache)

        self._update_dino_head_controls()
        self._update_dino_projector_enabled_state()
        self._update_dino_focal_controls()
        self._update_dino_radius_schedule_controls()
        self._update_dino_model_selection_controls()
        self._update_dino_resource_controls()
        self._update_dino_auto_report_controls()
        return box

    def _update_dino_model_selection_controls(self) -> None:
        best_combo = getattr(self, "_dino_best_metric_combo", None)
        stop_combo = getattr(self, "_dino_early_stop_metric_combo", None)
        weights_edit = getattr(self, "_dino_pck_weighted_weights_edit", None)
        if best_combo is None or stop_combo is None or weights_edit is None:
            return
        best_val = str(best_combo.currentData() or "")
        stop_val = str(stop_combo.currentData() or "")
        enabled = (best_val == "pck_weighted") or (stop_val == "pck_weighted")
        try:
            weights_edit.setEnabled(enabled)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed updating DINO weighted-PCK edit enabled state", exc_info=True
            )

    def _update_dino_head_controls(self) -> None:
        head_type = str(getattr(self, "dino_head_type", dino_defaults.HEAD_TYPE) or "")
        relational_controls = [
            w
            for w in (
                getattr(self, "_dino_attn_heads_spin", None),
                getattr(self, "_dino_attn_layers_spin", None),
                getattr(self, "_dino_pair_loss_weight", None),
                getattr(self, "_dino_pair_margin_px", None),
                getattr(self, "_dino_side_loss_weight", None),
                getattr(self, "_dino_side_loss_margin", None),
            )
            if w is not None
        ]
        apply_dino_head_control_state(
            head_type=head_type,
            relational_controls=relational_controls,
            multitask_controls=list(
                getattr(self, "_dino_multitask_controls", []) or []
            ),
        )

    def _update_dino_projector_enabled_state(self) -> None:
        enabled = bool(getattr(self, "dino_tb_projector", dino_defaults.TB_PROJECTOR))
        controls = getattr(self, "_dino_projector_controls", None)
        if not controls:
            return
        for widget in controls:
            try:
                widget.setEnabled(enabled)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating DINO projector control enabled state",
                    exc_info=True,
                )

    def _update_dino_focal_controls(self) -> None:
        bce_type = str(
            getattr(self, "dino_bce_type", dino_defaults.BCE_TYPE)
            or dino_defaults.BCE_TYPE
        )
        controls = list(getattr(self, "_dino_focal_controls", None) or [])
        apply_dino_bce_control_state(
            bce_type=bce_type,
            focal_controls=controls,
        )

    def _update_dino_radius_schedule_controls(self) -> None:
        schedule = (
            str(getattr(self, "dino_radius_schedule", "none") or "none").strip().lower()
        )
        enabled = schedule != "none"
        controls = getattr(self, "_dino_radius_controls", None)
        if not controls:
            return
        for widget in controls:
            try:
                widget.setEnabled(enabled)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating DINO radius schedule control enabled state",
                    exc_info=True,
                )

    def _update_dino_resource_controls(self) -> None:
        auto_safe = bool(getattr(self, "dino_auto_safe_mode", True))
        controls = getattr(self, "_dino_resource_controls", None)
        if not controls:
            return
        enabled = not auto_safe
        for widget in controls:
            try:
                widget.setEnabled(enabled)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating DINO resource control enabled state",
                    exc_info=True,
                )

    def _update_dino_auto_report_controls(self) -> None:
        enabled = bool(getattr(self, "dino_auto_report_enabled", True))
        controls = getattr(self, "_dino_auto_report_controls", None)
        if controls:
            for widget in controls:
                try:
                    widget.setEnabled(enabled)
                except (RuntimeError, TypeError, AttributeError):
                    logger.debug(
                        "Failed updating DINO auto-report control enabled state",
                        exc_info=True,
                    )

        split_control = getattr(self, "_dino_auto_report_split_control", None)
        fallback_control = getattr(self, "_dino_auto_report_fallback_control", None)
        if split_control is None or fallback_control is None:
            return
        split_value = str(split_control.currentData() or "test").strip().lower()
        fallback_control.setEnabled(enabled and split_value == "test")
        hint = getattr(self, "_dino_auto_report_output_hint", None)
        if hint is not None:
            used_split = (
                "test|val"
                if split_value == "test"
                and bool(getattr(self, "dino_auto_report_fallback_to_val", True))
                else split_value
            )
            hint_text = (
                "Saved after training under run directory:\n"
                f"<run_dir>/reports/eval/{used_split}/\n"
                "- <split>_summary.json\n"
                "- <split>_paper_metrics.json/.md/.csv/.tex (if enabled)"
            )
            hint.setText(hint_text)

    def _build_dino_augment_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("DINO KPSEG Augmentations", self)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        enable = QtWidgets.QCheckBox("Enable YOLO-like pose augmentations", box)
        enable.setChecked(bool(self.dino_augment_enabled))

        def _on_aug_enable(_=None) -> None:
            setattr(self, "dino_augment_enabled", bool(enable.isChecked()))
            self._update_dino_augment_enabled_state()

        enable.stateChanged.connect(_on_aug_enable)

        hflip = QtWidgets.QDoubleSpinBox(box)
        hflip.setDecimals(3)
        hflip.setRange(0.0, 1.0)
        hflip.setSingleStep(0.05)
        hflip.setValue(float(self.dino_hflip_prob))
        self._bind_spin_float(hflip, "dino_hflip_prob")

        degrees = QtWidgets.QDoubleSpinBox(box)
        degrees.setDecimals(2)
        degrees.setRange(0.0, 45.0)
        degrees.setSingleStep(1.0)
        degrees.setValue(float(self.dino_degrees))
        self._bind_spin_float(degrees, "dino_degrees")

        translate = QtWidgets.QDoubleSpinBox(box)
        translate.setDecimals(3)
        translate.setRange(0.0, 0.5)
        translate.setSingleStep(0.01)
        translate.setValue(float(self.dino_translate))
        self._bind_spin_float(translate, "dino_translate")

        scale = QtWidgets.QDoubleSpinBox(box)
        scale.setDecimals(3)
        scale.setRange(0.0, 0.9)
        scale.setSingleStep(0.01)
        scale.setValue(float(self.dino_scale))
        self._bind_spin_float(scale, "dino_scale")

        brightness = QtWidgets.QDoubleSpinBox(box)
        brightness.setDecimals(3)
        brightness.setRange(0.0, 1.0)
        brightness.setSingleStep(0.01)
        brightness.setValue(float(self.dino_brightness))
        self._bind_spin_float(brightness, "dino_brightness")

        contrast = QtWidgets.QDoubleSpinBox(box)
        contrast.setDecimals(3)
        contrast.setRange(0.0, 1.0)
        contrast.setSingleStep(0.01)
        contrast.setValue(float(self.dino_contrast))
        self._bind_spin_float(contrast, "dino_contrast")

        saturation = QtWidgets.QDoubleSpinBox(box)
        saturation.setDecimals(3)
        saturation.setRange(0.0, 1.0)
        saturation.setSingleStep(0.01)
        saturation.setValue(float(self.dino_saturation))
        self._bind_spin_float(saturation, "dino_saturation")

        seed = QtWidgets.QSpinBox(box)
        seed.setRange(-1, 2_147_483_647)
        seed.setValue(int(self.dino_seed))
        self._bind_spin_int(seed, "dino_seed")

        self._dino_augment_controls = [
            hflip,
            degrees,
            translate,
            scale,
            brightness,
            contrast,
            saturation,
            seed,
        ]

        form.addRow("", enable)
        form.addRow("HFlip prob", hflip)
        form.addRow("Rotate degrees", degrees)
        form.addRow("Translate (frac)", translate)
        form.addRow("Scale (frac)", scale)
        form.addRow("Brightness", brightness)
        form.addRow("Contrast", contrast)
        form.addRow("Saturation", saturation)
        form.addRow("Seed (-1=random)", seed)

        self._update_dino_augment_enabled_state()
        return box

    def _update_dino_augment_enabled_state(self) -> None:
        enabled = bool(getattr(self, "dino_augment_enabled", False))
        controls = getattr(self, "_dino_augment_controls", None)
        if not controls:
            return
        for widget in controls:
            try:
                widget.setEnabled(enabled)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating DINO augmentation control enabled state",
                    exc_info=True,
                )

    # -------------------- Accept
    def accept(self) -> None:
        if self.algo in {"YOLO", "DINO KPSEG"} and not self.config_file:
            QtWidgets.QMessageBox.warning(
                self, "Error", "Please select a dataset YAML file."
            )
            return

        if self.algo == "YOLO" and not str(self.yolo_model_file or "").strip():
            QtWidgets.QMessageBox.warning(self, "Error", "Please select YOLO weights.")
            return

        super().accept()
