"""Parameter configuration page for TrainingWizard."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.training_launch import (
    BEHAVIOR_BACKBONE_CHOICES,
    FASTPOSE_BACKBONE_CHOICES,
    FASTPOSE_INPUT_SIZE_CHOICES,
    FASTPOSE_MODE_CHOICES,
    FASTPOSE_PRESET_SPECS,
    FASTPOSE_VARIANT_CHOICES,
    MASKRCNN_ARCH_CHOICES,
    POLYGON_MODEL_TYPE_CHOICES,
    inspect_polygon_classifier_input,
    normalize_cli_device,
    normalize_training_backend,
)
from annolid.gui.widgets.dino_training_ui_shared import (
    apply_dino_bce_control_state,
    apply_dino_head_control_state,
    configure_dino_model_combo,
    create_dino_head_loss_controls,
)
from annolid.gui.widgets.training_wizard_common import (
    _AutoHeightStackedWidget,
    _compute_yolo_weight_name,
    _default_yolo_weight_from_registry,
    _has_training_wizard_pages,
    _header,
)
from annolid.gui.widgets.yolo_training_ui_shared import (
    default_yolo_plots_enabled,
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
)
from annolid.segmentation.dino_kpseg import defaults as dino_defaults
from annolid.utils.devices import get_device
from annolid.utils.runs import shared_runs_root
from annolid.yolo import recommend_preset_for_dataset

logger = logging.getLogger(__name__)


class ConfigureParametersPage(QtWidgets.QWizardPage):
    """Backend-specific parameter configuration + shared output options."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Configure")
        self.setSubTitle("")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(14)

        layout.addWidget(
            _header(
                "Training Settings",
                "Defaults are good. Use presets for quick tuning, or expand advanced options.",
            )
        )

        self._applying_yolo_preset = False
        self._applying_fastpose_preset = False
        self._yolo_preset_manually_set = False
        self._yolo_weights_locked = False

        self.stack = _AutoHeightStackedWidget()
        self.yolo_widget = self._create_yolo_options()
        self.fastpose_widget = self._create_fastpose_options()
        self.dino_widget = self._create_dino_options()
        self.maskrcnn_widget = self._create_maskrcnn_options()
        self.behavior_widget = self._create_behavior_options()
        self.tcn_widget = self._create_tcn_options()
        self.polygon_widget = self._create_polygon_options()

        self.stack.addWidget(self.yolo_widget)
        self.stack.addWidget(self.fastpose_widget)
        self.stack.addWidget(self.dino_widget)
        self.stack.addWidget(self.maskrcnn_widget)
        self.stack.addWidget(self.behavior_widget)
        self.stack.addWidget(self.tcn_widget)
        self.stack.addWidget(self.polygon_widget)
        self.stack.currentChanged.connect(lambda _idx: self.stack.updateGeometry())

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self.stack)
        layout.addWidget(scroll, 1)

        # Output options (common)
        common_group = QtWidgets.QGroupBox("Output")
        common_layout = QtWidgets.QFormLayout(common_group)

        dir_layout = QtWidgets.QHBoxLayout()
        self.output_dir_edit = QtWidgets.QLineEdit()
        self.output_dir_edit.setClearButtonEnabled(True)
        self.output_dir_edit.setPlaceholderText(
            f"Optional: default {shared_runs_root()} (auto-allocated per run)"
        )
        dir_layout.addWidget(self.output_dir_edit, 1)
        browse_btn = QtWidgets.QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_output)
        dir_layout.addWidget(browse_btn)
        common_layout.addRow("Output directory:", dir_layout)

        layout.addWidget(common_group)

    def initializePage(self) -> None:
        wizard = self.wizard()
        if _has_training_wizard_pages(wizard):
            backend = wizard.select_backend_page.get_backend()
            if backend == "yolo":
                self.stack.setCurrentWidget(self.yolo_widget)
                self._sync_yolo_defaults_from_dataset(
                    wizard.select_dataset_page.get_dataset_summary()
                )
            elif backend == "fast_pose":
                self.stack.setCurrentWidget(self.fastpose_widget)
            elif backend == "dino_kpseg":
                self.stack.setCurrentWidget(self.dino_widget)
            elif backend == "behavior_classifier":
                self.stack.setCurrentWidget(self.behavior_widget)
            elif backend == "tcn_behavior":
                self.stack.setCurrentWidget(self.tcn_widget)
            elif backend == "polygon_classifier":
                self.stack.setCurrentWidget(self.polygon_widget)
            else:
                self._configure_rcnn_view(backend)
                self.stack.setCurrentWidget(self.maskrcnn_widget)

    def _sync_yolo_defaults_from_dataset(self, summary: Any) -> None:
        if summary is None or not getattr(summary, "is_valid", False):
            return
        dataset_key = str(getattr(summary, "source_path", ""))
        if dataset_key and dataset_key == getattr(self, "_synced_yolo_dataset_key", ""):
            return
        self._synced_yolo_dataset_key = dataset_key

        task = str(getattr(summary, "task", "") or "").strip().lower()
        task_label = task_key_to_label(task)
        if (
            task_label
            and self.yolo_task_combo.currentText() != task_label
            and not getattr(self, "_yolo_weights_locked", False)
        ):
            # Only auto-sync task when user hasn't picked a local checkpoint path.
            current_weight = str(self.yolo_weights_combo.currentData() or "").strip()
            if not (current_weight and Path(current_weight).expanduser().is_file()):
                self.yolo_task_combo.setCurrentText(task_label)

        train_images = int(getattr(summary, "train_images", 0) or 0)
        if train_images > 0 and not getattr(self, "_yolo_preset_manually_set", False):
            rec = recommend_preset_for_dataset(train_images)
            self._apply_yolo_train_preset(rec.key)

    # ---- YOLO ----

    def _create_yolo_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Model selection
        model_group = QtWidgets.QGroupBox("YOLO Model")
        model_layout = QtWidgets.QGridLayout(model_group)
        model_layout.setHorizontalSpacing(12)
        model_layout.setVerticalSpacing(10)

        # Preset + Recent trained runs dropdown
        self.yolo_weights_combo = QtWidgets.QComboBox()
        populate_yolo_weight_combo(
            self.yolo_weights_combo,
            default_weight=_default_yolo_weight_from_registry(),
            include_recent_runs=True,
        )

        # Optional browse button for custom weight path
        self.yolo_weights_browse_btn = QtWidgets.QPushButton("Browse…")
        self.yolo_weights_browse_btn.clicked.connect(self._browse_yolo_weights)

        preset_row = QtWidgets.QWidget()
        preset_row_layout = QtWidgets.QHBoxLayout(preset_row)
        preset_row_layout.setContentsMargins(0, 0, 0, 0)
        preset_row_layout.addWidget(self.yolo_weights_combo, 1)
        preset_row_layout.addWidget(self.yolo_weights_browse_btn, 0)

        model_layout.addWidget(QtWidgets.QLabel("Weights / Recent:"), 0, 0)
        model_layout.addWidget(preset_row, 0, 1, 1, 5)

        # Family + Task + Size selectors
        self.yolo_family_combo = QtWidgets.QComboBox()
        populate_yolo_family_combo(self.yolo_family_combo, default="yolo11")
        self.yolo_family_combo.currentIndexChanged.connect(
            self._update_yolo_model_from_task_size
        )

        self.yolo_task_combo = QtWidgets.QComboBox()
        populate_yolo_task_combo(self.yolo_task_combo, default_task="seg")
        self.yolo_task_combo.currentTextChanged.connect(
            self._update_yolo_model_from_task_size
        )

        self.yolo_size_combo = QtWidgets.QComboBox()
        populate_yolo_size_combo(self.yolo_size_combo, default="n")
        self.yolo_size_combo.currentTextChanged.connect(
            self._update_yolo_model_from_task_size
        )

        self.yolo_model_label = QtWidgets.QLabel()
        self.yolo_model_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.yolo_model_label.setStyleSheet("font-weight: 900;")

        self.yolo_resume_check = QtWidgets.QCheckBox(
            "Resume interrupted run (exact epoch && optimizer state from checkpoint)"
        )
        self.yolo_resume_check.setChecked(False)
        self.yolo_resume_check.setEnabled(False)
        self.yolo_resume_check.setToolTip(
            "Enable when continuing an interrupted run from last.pt. "
            "Leave unchecked to fine-tune from a checkpoint on a new schedule or dataset."
        )

        model_layout.addWidget(QtWidgets.QLabel("Family:"), 1, 0)
        model_layout.addWidget(self.yolo_family_combo, 1, 1)
        model_layout.addWidget(QtWidgets.QLabel("Task:"), 1, 2)
        model_layout.addWidget(self.yolo_task_combo, 1, 3)
        model_layout.addWidget(QtWidgets.QLabel("Size:"), 1, 4)
        model_layout.addWidget(self.yolo_size_combo, 1, 5)

        model_layout.addWidget(QtWidgets.QLabel("Selected:"), 2, 0)
        model_layout.addWidget(self.yolo_model_label, 2, 1, 1, 5)
        model_layout.addWidget(self.yolo_resume_check, 3, 0, 1, 6)

        self.yolo_weights_combo.currentIndexChanged.connect(
            self._on_yolo_preset_changed
        )

        layout.addWidget(model_group)

        # Training params
        train_group = QtWidgets.QGroupBox("Core Parameters")
        train_layout = QtWidgets.QFormLayout(train_group)

        self.yolo_train_preset_combo = QtWidgets.QComboBox()
        populate_yolo_preset_combo(
            self.yolo_train_preset_combo, default_key="balanced", include_custom=True
        )
        self.yolo_train_preset_combo.currentIndexChanged.connect(
            self._on_yolo_train_preset_changed
        )
        train_layout.addRow("Fine-tune preset:", self.yolo_train_preset_combo)

        self.yolo_device_combo = QtWidgets.QComboBox()
        self._populate_device_combo(self.yolo_device_combo)
        train_layout.addRow("Device:", self.yolo_device_combo)

        self.yolo_epochs_spin = QtWidgets.QSpinBox()
        self.yolo_epochs_spin.setRange(1, 1000)
        self.yolo_epochs_spin.setValue(100)
        self.yolo_epochs_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        train_layout.addRow("Epochs:", self.yolo_epochs_spin)

        self.yolo_batch_spin = QtWidgets.QSpinBox()
        self.yolo_batch_spin.setRange(1, 128)
        self.yolo_batch_spin.setValue(8)
        self.yolo_batch_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        train_layout.addRow("Batch size:", self.yolo_batch_spin)

        self.yolo_imgsz_spin = QtWidgets.QSpinBox()
        self.yolo_imgsz_spin.setRange(320, 1280)
        self.yolo_imgsz_spin.setSingleStep(32)
        self.yolo_imgsz_spin.setValue(640)
        self.yolo_imgsz_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        train_layout.addRow("Image size:", self.yolo_imgsz_spin)

        layout.addWidget(train_group)

        # Advanced (collapsible)
        advanced_group = QtWidgets.QGroupBox("Advanced Fine-tuning Options")
        advanced_group.setCheckable(True)
        advanced_group.setChecked(False)
        advanced_layout = QtWidgets.QFormLayout(advanced_group)

        self.yolo_lr_spin = QtWidgets.QDoubleSpinBox()
        self.yolo_lr_spin.setRange(0.00001, 0.2)
        self.yolo_lr_spin.setDecimals(5)
        self.yolo_lr_spin.setSingleStep(0.001)
        self.yolo_lr_spin.setValue(0.01)
        self.yolo_lr_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Learning rate (lr0):", self.yolo_lr_spin)

        self.yolo_lrf_spin = QtWidgets.QDoubleSpinBox()
        self.yolo_lrf_spin.setRange(0.0001, 1.0)
        self.yolo_lrf_spin.setDecimals(4)
        self.yolo_lrf_spin.setSingleStep(0.005)
        self.yolo_lrf_spin.setValue(0.01)
        self.yolo_lrf_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Final LR fraction (lrf):", self.yolo_lrf_spin)

        self.yolo_weight_decay_spin = QtWidgets.QDoubleSpinBox()
        self.yolo_weight_decay_spin.setRange(0.0, 0.1)
        self.yolo_weight_decay_spin.setDecimals(6)
        self.yolo_weight_decay_spin.setSingleStep(0.0001)
        self.yolo_weight_decay_spin.setValue(0.0005)
        self.yolo_weight_decay_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Weight decay:", self.yolo_weight_decay_spin)

        self.yolo_patience_spin = QtWidgets.QSpinBox()
        self.yolo_patience_spin.setRange(0, 500)
        self.yolo_patience_spin.setValue(50)
        self.yolo_patience_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Early stop patience:", self.yolo_patience_spin)

        self.yolo_freeze_spin = QtWidgets.QSpinBox()
        self.yolo_freeze_spin.setRange(0, 24)
        self.yolo_freeze_spin.setValue(0)
        self.yolo_freeze_spin.setToolTip(
            "Freeze leading backbone layers (e.g. 10) for small lab datasets. 0 trains all layers."
        )
        self.yolo_freeze_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Freeze backbone layers:", self.yolo_freeze_spin)

        self.yolo_close_mosaic_spin = QtWidgets.QSpinBox()
        self.yolo_close_mosaic_spin.setRange(0, 100)
        self.yolo_close_mosaic_spin.setValue(10)
        self.yolo_close_mosaic_spin.valueChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow(
            "Close mosaic (last N epochs):", self.yolo_close_mosaic_spin
        )

        self.yolo_optimizer_combo = QtWidgets.QComboBox()
        for label, value in (
            ("Auto", "auto"),
            ("SGD", "SGD"),
            ("Adam", "Adam"),
            ("AdamW", "AdamW"),
        ):
            self.yolo_optimizer_combo.addItem(label, userData=value)
        self.yolo_optimizer_combo.currentIndexChanged.connect(
            self._mark_yolo_preset_custom
        )
        advanced_layout.addRow("Optimizer:", self.yolo_optimizer_combo)

        self.yolo_cos_lr_check = QtWidgets.QCheckBox("Use cosine LR schedule")
        self.yolo_cos_lr_check.setChecked(True)
        self.yolo_cos_lr_check.stateChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("", self.yolo_cos_lr_check)

        self.yolo_cache_combo = QtWidgets.QComboBox()
        for label, value in (
            ("Off", False),
            ("RAM", True),
            ("Disk", "disk"),
        ):
            self.yolo_cache_combo.addItem(label, userData=value)
        self.yolo_cache_combo.currentIndexChanged.connect(self._mark_yolo_preset_custom)
        advanced_layout.addRow("Dataset cache:", self.yolo_cache_combo)

        self.yolo_plots_check = QtWidgets.QCheckBox(
            "Save Ultralytics training plots (PNG curves, confusion matrix)"
        )
        self.yolo_plots_check.setChecked(default_yolo_plots_enabled())
        advanced_layout.addRow("", self.yolo_plots_check)

        layout.addWidget(advanced_group)
        layout.addStretch()

        self._on_yolo_preset_changed()
        self._apply_yolo_train_preset("balanced")

        return widget

    # ---- DINO KPSEG ----

    def _create_dino_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        tabs = QtWidgets.QTabWidget()
        tabs.setDocumentMode(True)
        tabs.setToolTip(
            "Core: backbone/training basics\n"
            "Head Type: choose relational/conv/multitask\n"
            "Loss: mask loss setup\n"
            "Runtime: execution guidance"
        )

        # ---------------- Core tab ----------------
        core_tab = QtWidgets.QWidget()
        core_layout = QtWidgets.QVBoxLayout(core_tab)
        core_layout.setContentsMargins(8, 8, 8, 8)
        core_layout.setSpacing(12)
        core_hint = QtWidgets.QLabel(
            "Set backbone and core optimization settings used in most runs."
        )
        core_hint.setWordWrap(True)
        core_hint.setProperty("muted", True)
        core_layout.addWidget(core_hint)

        model_group = QtWidgets.QGroupBox("DINO Backbone")
        model_layout = QtWidgets.QFormLayout(model_group)

        self.dino_model_combo = QtWidgets.QComboBox()
        configure_dino_model_combo(
            self.dino_model_combo,
            default_identifier=str(dino_defaults.MODEL_NAME),
        )
        model_layout.addRow("Model:", self.dino_model_combo)

        self.dino_short_side_spin = QtWidgets.QSpinBox()
        self.dino_short_side_spin.setRange(224, 2048)
        self.dino_short_side_spin.setSingleStep(32)
        self.dino_short_side_spin.setValue(int(dino_defaults.SHORT_SIDE))
        model_layout.addRow("Short side:", self.dino_short_side_spin)

        self.dino_layers_edit = QtWidgets.QLineEdit()
        self.dino_layers_edit.setPlaceholderText("-1 or -2,-1")
        self.dino_layers_edit.setText(str(dino_defaults.LAYERS))
        model_layout.addRow("Layers:", self.dino_layers_edit)
        core_layout.addWidget(model_group)

        train_group = QtWidgets.QGroupBox("Training Parameters")
        train_layout = QtWidgets.QFormLayout(train_group)

        self.dino_device_combo = QtWidgets.QComboBox()
        default_dev = str(get_device() or "cpu").strip().lower()
        populate_yolo_device_combo(
            self.dino_device_combo,
            default_device=("0" if default_dev == "cuda" else default_dev),
        )
        train_layout.addRow("Device:", self.dino_device_combo)

        self.dino_epochs_spin = QtWidgets.QSpinBox()
        self.dino_epochs_spin.setRange(1, 500)
        self.dino_epochs_spin.setValue(210)
        train_layout.addRow("Epochs:", self.dino_epochs_spin)

        self.dino_batch_spin = QtWidgets.QSpinBox()
        self.dino_batch_spin.setRange(1, 64)
        self.dino_batch_spin.setValue(int(dino_defaults.BATCH))
        train_layout.addRow("Batch size:", self.dino_batch_spin)

        self.dino_lr_spin = QtWidgets.QDoubleSpinBox()
        self.dino_lr_spin.setRange(0.000001, 0.05)
        self.dino_lr_spin.setDecimals(6)
        self.dino_lr_spin.setValue(5e-4)
        train_layout.addRow("Learning rate:", self.dino_lr_spin)

        self.dino_freeze_bn_combo = QtWidgets.QComboBox()
        self.dino_freeze_bn_combo.addItem("Auto (<64 images)", userData=None)
        self.dino_freeze_bn_combo.addItem("Enabled", userData=True)
        self.dino_freeze_bn_combo.addItem("Disabled", userData=False)
        train_layout.addRow("Freeze BatchNorm stats:", self.dino_freeze_bn_combo)

        self.dino_radius_spin = QtWidgets.QDoubleSpinBox()
        self.dino_radius_spin.setRange(1.0, 30.0)
        self.dino_radius_spin.setValue(float(dino_defaults.RADIUS_PX))
        train_layout.addRow("Keypoint radius (px):", self.dino_radius_spin)
        core_layout.addWidget(train_group)
        core_layout.addStretch()

        # ---------------- Head tab ----------------
        head_tab = QtWidgets.QWidget()
        head_layout_root = QtWidgets.QVBoxLayout(head_tab)
        head_layout_root.setContentsMargins(8, 8, 8, 8)
        head_layout_root.setSpacing(12)
        head_hint = QtWidgets.QLabel(
            "Pick a head type first. Use Relational for strongest pose modeling, "
            "Conv for speed, Multitask when you need auxiliary object/box/mask heads."
        )
        head_hint.setWordWrap(True)
        head_hint.setProperty("muted", True)
        head_layout_root.addWidget(head_hint)

        head_group = QtWidgets.QGroupBox("Head Type")
        head_layout = QtWidgets.QFormLayout(head_group)
        controls = create_dino_head_loss_controls(
            head_group,
            head_type="conv",
            attn_heads=int(dino_defaults.ATTN_HEADS),
            attn_layers=int(dino_defaults.ATTN_LAYERS),
            hidden_dim=int(dino_defaults.HIDDEN_DIM),
            threshold=float(dino_defaults.THRESHOLD),
            bce_type=str(dino_defaults.BCE_TYPE),
            focal_alpha=float(dino_defaults.FOCAL_ALPHA),
            focal_gamma=float(dino_defaults.FOCAL_GAMMA),
            obj_loss_weight=float(dino_defaults.OBJ_LOSS_WEIGHT),
            box_loss_weight=float(dino_defaults.BOX_LOSS_WEIGHT),
            inst_loss_weight=float(dino_defaults.INST_LOSS_WEIGHT),
            multitask_aux_warmup_epochs=int(dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS),
        )

        self.dino_head_type_combo = controls.head_type_combo
        self.dino_head_type_combo.currentIndexChanged.connect(
            self._on_dino_head_type_changed
        )
        head_layout.addRow("Head type:", self.dino_head_type_combo)
        self.dino_hidden_dim_spin = controls.hidden_dim_spin
        head_layout.addRow("Hidden dim:", self.dino_hidden_dim_spin)
        head_layout_root.addWidget(head_group)

        self.dino_head_detail_tabs = QtWidgets.QTabWidget()
        self.dino_head_detail_tabs.setDocumentMode(True)
        self.dino_head_detail_tabs.setToolTip(
            "Relational: attention-based keypoint reasoning\n"
            "Conv: fastest/simple option\n"
            "Multitask: adds object/box/instance auxiliary losses"
        )

        relational_tab = QtWidgets.QWidget()
        relational_form = QtWidgets.QFormLayout(relational_tab)
        relational_tab.setToolTip(
            "Best default when left-right relationships and long-range context matter."
        )
        self.dino_attn_heads_spin = controls.attn_heads_spin
        relational_form.addRow("Relational heads:", self.dino_attn_heads_spin)
        self.dino_attn_layers_spin = controls.attn_layers_spin
        relational_form.addRow("Relational layers:", self.dino_attn_layers_spin)
        self.dino_head_detail_tabs.addTab(relational_tab, "Relational")

        conv_tab = QtWidgets.QWidget()
        conv_tab.setToolTip(
            "Fastest head for lightweight experiments and quick iteration."
        )
        conv_layout = QtWidgets.QVBoxLayout(conv_tab)
        conv_hint = QtWidgets.QLabel(
            "Conv head is faster and simpler. No extra relational or multitask settings."
        )
        conv_hint.setWordWrap(True)
        conv_hint.setProperty("muted", True)
        conv_layout.addWidget(conv_hint)
        conv_layout.addStretch()
        self.dino_head_detail_tabs.addTab(conv_tab, "Conv")

        multitask_tab = QtWidgets.QWidget()
        multitask_tab.setToolTip(
            "Use when you want auxiliary objectness/box/instance losses."
        )
        multitask_form = QtWidgets.QFormLayout(multitask_tab)

        self.dino_obj_loss_weight_spin = controls.obj_loss_weight_spin
        multitask_form.addRow("Objectness loss weight:", self.dino_obj_loss_weight_spin)

        self.dino_box_loss_weight_spin = controls.box_loss_weight_spin
        multitask_form.addRow("Box loss weight:", self.dino_box_loss_weight_spin)

        self.dino_inst_loss_weight_spin = controls.inst_loss_weight_spin
        multitask_form.addRow("Instance loss weight:", self.dino_inst_loss_weight_spin)

        self.dino_multitask_aux_warmup_spin = controls.multitask_aux_warmup_spin
        multitask_form.addRow(
            "Multitask aux warmup (epochs):", self.dino_multitask_aux_warmup_spin
        )
        self.dino_head_detail_tabs.addTab(multitask_tab, "Multitask")

        head_layout_root.addWidget(self.dino_head_detail_tabs)
        head_layout_root.addStretch()

        self._dino_multitask_controls = [
            self.dino_obj_loss_weight_spin,
            self.dino_box_loss_weight_spin,
            self.dino_inst_loss_weight_spin,
            self.dino_multitask_aux_warmup_spin,
        ]

        # ---------------- Loss tab ----------------
        loss_tab = QtWidgets.QWidget()
        loss_layout_root = QtWidgets.QVBoxLayout(loss_tab)
        loss_layout_root.setContentsMargins(8, 8, 8, 8)
        loss_layout_root.setSpacing(12)
        loss_hint = QtWidgets.QLabel(
            "Tune mask decision threshold and BCE/focal loss behavior."
        )
        loss_hint.setWordWrap(True)
        loss_hint.setProperty("muted", True)
        loss_layout_root.addWidget(loss_hint)

        advanced_group = QtWidgets.QGroupBox("Advanced")
        advanced_layout = QtWidgets.QFormLayout(advanced_group)

        self.dino_threshold_spin = controls.threshold_spin
        advanced_layout.addRow("Mask threshold:", self.dino_threshold_spin)

        self.dino_bce_type_combo = controls.bce_type_combo
        self.dino_bce_type_combo.currentIndexChanged.connect(
            self._update_dino_focal_controls
        )
        advanced_layout.addRow("Mask BCE type:", self.dino_bce_type_combo)

        self.dino_focal_alpha_spin = controls.focal_alpha_spin
        advanced_layout.addRow("Focal alpha:", self.dino_focal_alpha_spin)

        self.dino_focal_gamma_spin = controls.focal_gamma_spin
        advanced_layout.addRow("Focal gamma:", self.dino_focal_gamma_spin)
        self._dino_focal_controls = list(controls.focal_controls)

        self.dino_cache_features_check = QtWidgets.QCheckBox(
            "Cache frozen DINO features to disk"
        )
        self.dino_cache_features_check.setChecked(True)
        advanced_layout.addRow("", self.dino_cache_features_check)

        loss_layout_root.addWidget(advanced_group)
        loss_layout_root.addStretch()

        # ---------------- Runtime tab ----------------
        runtime_tab = QtWidgets.QWidget()
        runtime_layout = QtWidgets.QVBoxLayout(runtime_tab)
        runtime_layout.setContentsMargins(8, 8, 8, 8)
        runtime_layout.setSpacing(12)
        runtime_hint_top = QtWidgets.QLabel(
            "Wizard keeps runtime options simple; use Train Models dialog for full controls."
        )
        runtime_hint_top.setWordWrap(True)
        runtime_hint_top.setProperty("muted", True)
        runtime_layout.addWidget(runtime_hint_top)

        runtime_group = QtWidgets.QGroupBox("Runtime Guidance")
        runtime_form = QtWidgets.QFormLayout(runtime_group)
        runtime_hint = QtWidgets.QLabel(
            "Use Train Models dialog for full runtime controls:\n"
            "- Auto safe mode\n"
            "- CPU/DataLoader thread tuning\n"
            "- TensorBoard projector options\n"
            "- Post-training report automation"
        )
        runtime_hint.setWordWrap(True)
        runtime_hint.setProperty("muted", True)
        runtime_form.addRow(runtime_hint)
        runtime_layout.addWidget(runtime_group)
        runtime_layout.addStretch()

        tabs.addTab(core_tab, "Core")
        tabs.addTab(head_tab, "Head Type")
        tabs.addTab(loss_tab, "Loss")
        tabs.addTab(runtime_tab, "Runtime")
        layout.addWidget(tabs)

        self._sync_dino_head_detail_tab()
        self._update_dino_head_controls()
        self._update_dino_focal_controls()
        return widget

    def _on_dino_head_type_changed(self) -> None:
        self._sync_dino_head_detail_tab()
        self._update_dino_head_controls()

    def _sync_dino_head_detail_tab(self) -> None:
        tabs = getattr(self, "dino_head_detail_tabs", None)
        combo = getattr(self, "dino_head_type_combo", None)
        if tabs is None or combo is None:
            return
        head_type = str(combo.currentData() or "").strip().lower()
        index_by_type = {
            "relational": 0,
            "conv": 1,
            "multitask": 2,
        }
        idx = index_by_type.get(head_type, 0)
        try:
            tabs.setCurrentIndex(int(idx))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug(
                "Could not switch DINO head detail tab to index %s",
                idx,
                exc_info=True,
            )

    def _update_dino_head_controls(self) -> None:
        head_type = str(self.dino_head_type_combo.currentData() or "").strip().lower()
        relational_controls = [
            self.dino_attn_heads_spin,
            self.dino_attn_layers_spin,
        ]
        apply_dino_head_control_state(
            head_type=head_type,
            relational_controls=relational_controls,
            multitask_controls=list(getattr(self, "_dino_multitask_controls", [])),
        )

    def _update_dino_focal_controls(self) -> None:
        bce_type = str(self.dino_bce_type_combo.currentData() or "bce").strip().lower()
        apply_dino_bce_control_state(
            bce_type=bce_type,
            focal_controls=list(getattr(self, "_dino_focal_controls", [])),
        )

    # ---- Mask R-CNN & Keypoint R-CNN ----

    def _create_maskrcnn_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.rcnn_group = QtWidgets.QGroupBox("Torchvision R-CNN Parameters")
        self._rcnn_form = QtWidgets.QFormLayout(self.rcnn_group)

        self.maskrcnn_arch_combo = QtWidgets.QComboBox()
        for label, value in MASKRCNN_ARCH_CHOICES:
            self.maskrcnn_arch_combo.addItem(label, userData=value)
        self._rcnn_form.addRow("Backbone:", self.maskrcnn_arch_combo)

        self.maskrcnn_iter_spin = QtWidgets.QSpinBox()
        self.maskrcnn_iter_spin.setRange(100, 50000)
        self.maskrcnn_iter_spin.setSingleStep(100)
        self.maskrcnn_iter_spin.setValue(2000)
        self._rcnn_form.addRow("Max iterations:", self.maskrcnn_iter_spin)

        self.maskrcnn_batch_spin = QtWidgets.QSpinBox()
        self.maskrcnn_batch_spin.setRange(1, 32)
        self.maskrcnn_batch_spin.setValue(2)
        self._rcnn_form.addRow("Batch size:", self.maskrcnn_batch_spin)

        self.rcnn_lr_spin = QtWidgets.QDoubleSpinBox()
        self.rcnn_lr_spin.setDecimals(6)
        self.rcnn_lr_spin.setRange(1e-6, 1.0)
        self.rcnn_lr_spin.setSingleStep(0.0005)
        self.rcnn_lr_spin.setValue(0.0025)
        self._rcnn_form.addRow("Base learning rate:", self.rcnn_lr_spin)

        self.rcnn_score_spin = QtWidgets.QDoubleSpinBox()
        self.rcnn_score_spin.setDecimals(2)
        self.rcnn_score_spin.setRange(0.01, 0.99)
        self.rcnn_score_spin.setSingleStep(0.05)
        self.rcnn_score_spin.setValue(0.15)
        self._rcnn_form.addRow("Score threshold:", self.rcnn_score_spin)

        self.rcnn_ckpt_period_spin = QtWidgets.QSpinBox()
        self.rcnn_ckpt_period_spin.setRange(50, 50000)
        self.rcnn_ckpt_period_spin.setSingleStep(100)
        self.rcnn_ckpt_period_spin.setValue(1000)
        self._rcnn_form.addRow("Checkpoint period:", self.rcnn_ckpt_period_spin)

        weights_row = QtWidgets.QHBoxLayout()
        self.rcnn_weights_edit = QtWidgets.QLineEdit()
        self.rcnn_weights_edit.setClearButtonEnabled(True)
        self.rcnn_weights_edit.setPlaceholderText(
            "Optional: pretrained .pth checkpoint to fine-tune from"
        )
        weights_row.addWidget(self.rcnn_weights_edit, 1)
        rcnn_browse = QtWidgets.QPushButton("Browse…")
        rcnn_browse.clicked.connect(self._browse_rcnn_weights)
        weights_row.addWidget(rcnn_browse)
        self._rcnn_form.addRow("Initial weights (.pth):", weights_row)

        layout.addWidget(self.rcnn_group)
        layout.addStretch()
        return widget

    def _configure_rcnn_view(self, backend: str) -> None:
        is_mask = normalize_training_backend(backend) == "maskrcnn"
        self.rcnn_group.setTitle(
            "Mask R-CNN (Torchvision) Parameters"
            if is_mask
            else "Keypoint R-CNN (Torchvision) Parameters"
        )
        lbl = self._rcnn_form.labelForField(self.maskrcnn_arch_combo)
        if lbl is not None:
            lbl.setVisible(is_mask)
        self.maskrcnn_arch_combo.setVisible(is_mask)

    def _browse_rcnn_weights(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Torchvision Checkpoint",
            "",
            "Checkpoints (*.pth *.pt);;All Files (*)",
        )
        if path:
            self.rcnn_weights_edit.setText(path)

    # ---- Annolid FastPose ----

    def _create_fastpose_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        group = QtWidgets.QGroupBox("Annolid FastPose Parameters")
        form = QtWidgets.QFormLayout(group)

        self.fastpose_preset_combo = QtWidgets.QComboBox()
        for key, spec in FASTPOSE_PRESET_SPECS.items():
            self.fastpose_preset_combo.addItem(str(spec["label"]), userData=key)
        self.fastpose_preset_combo.addItem("Custom", userData="custom")
        self.fastpose_preset_combo.currentIndexChanged.connect(
            self._on_fastpose_preset_changed
        )
        form.addRow("Preset:", self.fastpose_preset_combo)

        self.fastpose_backbone_combo = QtWidgets.QComboBox()
        for label, value in FASTPOSE_BACKBONE_CHOICES:
            self.fastpose_backbone_combo.addItem(label, userData=value)
        self.fastpose_backbone_combo.currentIndexChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("Backbone:", self.fastpose_backbone_combo)

        self.fastpose_variant_combo = QtWidgets.QComboBox()
        for label, value in FASTPOSE_VARIANT_CHOICES:
            self.fastpose_variant_combo.addItem(label, userData=value)
        self.fastpose_variant_combo.setCurrentIndex(1)
        self.fastpose_variant_combo.currentIndexChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("Variant:", self.fastpose_variant_combo)

        self.fastpose_mode_combo = QtWidgets.QComboBox()
        for label, value in FASTPOSE_MODE_CHOICES:
            self.fastpose_mode_combo.addItem(label, userData=value)
        self.fastpose_mode_combo.currentIndexChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("Mode:", self.fastpose_mode_combo)

        self.fastpose_input_size_combo = QtWidgets.QComboBox()
        self.fastpose_input_size_combo.setEditable(True)
        for sz in FASTPOSE_INPUT_SIZE_CHOICES:
            self.fastpose_input_size_combo.addItem(sz)
        self.fastpose_input_size_combo.setCurrentText("256")
        self.fastpose_input_size_combo.currentTextChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("Input size:", self.fastpose_input_size_combo)

        self.fastpose_epochs_spin = QtWidgets.QSpinBox()
        self.fastpose_epochs_spin.setRange(1, 500)
        self.fastpose_epochs_spin.setValue(35)
        self.fastpose_epochs_spin.valueChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("Epochs:", self.fastpose_epochs_spin)

        self.fastpose_batch_spin = QtWidgets.QSpinBox()
        self.fastpose_batch_spin.setRange(1, 128)
        self.fastpose_batch_spin.setValue(16)
        self.fastpose_batch_spin.valueChanged.connect(self._mark_fastpose_preset_custom)
        form.addRow("Batch size:", self.fastpose_batch_spin)

        self.fastpose_lr_spin = QtWidgets.QDoubleSpinBox()
        self.fastpose_lr_spin.setDecimals(6)
        self.fastpose_lr_spin.setRange(1e-6, 1.0)
        self.fastpose_lr_spin.setSingleStep(0.0005)
        self.fastpose_lr_spin.setValue(2.0e-3)
        self.fastpose_lr_spin.valueChanged.connect(self._mark_fastpose_preset_custom)
        form.addRow("Peak learning rate:", self.fastpose_lr_spin)

        self.fastpose_device_combo = QtWidgets.QComboBox()
        self._populate_device_combo(self.fastpose_device_combo)
        form.addRow("Device:", self.fastpose_device_combo)

        self.fastpose_pretrained_check = QtWidgets.QCheckBox(
            "Initialize backbone from ImageNet pretrained weights"
        )
        self.fastpose_pretrained_check.setChecked(True)
        self.fastpose_pretrained_check.stateChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("", self.fastpose_pretrained_check)

        self.fastpose_export_onnx_check = QtWidgets.QCheckBox(
            "Export fused standalone ONNX model after training"
        )
        self.fastpose_export_onnx_check.setChecked(True)
        self.fastpose_export_onnx_check.stateChanged.connect(
            self._mark_fastpose_preset_custom
        )
        form.addRow("", self.fastpose_export_onnx_check)

        schema_row = QtWidgets.QHBoxLayout()
        self.fastpose_schema_edit = QtWidgets.QLineEdit()
        self.fastpose_schema_edit.setClearButtonEnabled(True)
        self.fastpose_schema_edit.setPlaceholderText(
            "Optional: pose_schema.json / .yaml (auto-discovered by default)"
        )
        schema_row.addWidget(self.fastpose_schema_edit, 1)
        schema_btn = QtWidgets.QPushButton("Browse…")
        schema_btn.clicked.connect(self._browse_fastpose_schema)
        schema_row.addWidget(schema_btn)
        form.addRow("Pose schema:", schema_row)

        layout.addWidget(group)
        layout.addStretch()

        idx_default = self.fastpose_preset_combo.findData("multi_peak_accuracy")
        if idx_default >= 0:
            self.fastpose_preset_combo.setCurrentIndex(idx_default)
        self._on_fastpose_preset_changed()
        return widget

    def _mark_fastpose_preset_custom(self, *_args: Any) -> None:
        if getattr(self, "_applying_fastpose_preset", False):
            return
        idx = self.fastpose_preset_combo.findData("custom")
        if idx >= 0 and self.fastpose_preset_combo.currentIndex() != idx:
            self.fastpose_preset_combo.blockSignals(True)
            self.fastpose_preset_combo.setCurrentIndex(idx)
            self.fastpose_preset_combo.blockSignals(False)

    def _on_fastpose_preset_changed(self) -> None:
        key = str(self.fastpose_preset_combo.currentData() or "").strip()
        spec = FASTPOSE_PRESET_SPECS.get(key)
        if spec is None:
            return
        self._applying_fastpose_preset = True
        try:
            bb_idx = self.fastpose_backbone_combo.findData(spec["backbone"])
            if bb_idx >= 0:
                self.fastpose_backbone_combo.setCurrentIndex(bb_idx)
            v_idx = self.fastpose_variant_combo.findData(spec["variant"])
            if v_idx >= 0:
                self.fastpose_variant_combo.setCurrentIndex(v_idx)
            m_idx = self.fastpose_mode_combo.findData(spec["mode"])
            if m_idx >= 0:
                self.fastpose_mode_combo.setCurrentIndex(m_idx)
            self.fastpose_input_size_combo.setCurrentText(str(spec["input_size"]))
            self.fastpose_epochs_spin.setValue(int(spec["epochs"]))
            self.fastpose_batch_spin.setValue(int(spec["batch_size"]))
            self.fastpose_lr_spin.setValue(float(spec["lr"]))
            self.fastpose_pretrained_check.setChecked(bool(spec["pretrained"]))
            self.fastpose_export_onnx_check.setChecked(bool(spec["export_onnx"]))
        finally:
            self._applying_fastpose_preset = False

    def _browse_fastpose_schema(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Pose Schema",
            "",
            "Pose Schema (*.json *.yaml *.yml);;All Files (*)",
        )
        if path:
            self.fastpose_schema_edit.setText(path)

    # ---- Behavior Classifier (Video) ----

    def _create_behavior_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        group = QtWidgets.QGroupBox("Behavior Classifier (Video) Parameters")
        form = QtWidgets.QFormLayout(group)

        self.behavior_backbone_combo = QtWidgets.QComboBox()
        for label, value in BEHAVIOR_BACKBONE_CHOICES:
            self.behavior_backbone_combo.addItem(label, userData=value)
        form.addRow("Feature backbone:", self.behavior_backbone_combo)

        self.behavior_epochs_spin = QtWidgets.QSpinBox()
        self.behavior_epochs_spin.setRange(1, 500)
        self.behavior_epochs_spin.setValue(10)
        form.addRow("Epochs:", self.behavior_epochs_spin)

        self.behavior_batch_spin = QtWidgets.QSpinBox()
        self.behavior_batch_spin.setRange(1, 64)
        self.behavior_batch_spin.setValue(1)
        form.addRow("Batch size:", self.behavior_batch_spin)

        self.behavior_lr_spin = QtWidgets.QDoubleSpinBox()
        self.behavior_lr_spin.setDecimals(6)
        self.behavior_lr_spin.setRange(1e-6, 1.0)
        self.behavior_lr_spin.setSingleStep(1e-4)
        self.behavior_lr_spin.setValue(1e-3)
        form.addRow("Learning rate:", self.behavior_lr_spin)

        self.behavior_val_split_spin = QtWidgets.QDoubleSpinBox()
        self.behavior_val_split_spin.setDecimals(2)
        self.behavior_val_split_spin.setRange(0.05, 0.50)
        self.behavior_val_split_spin.setSingleStep(0.05)
        self.behavior_val_split_spin.setValue(0.20)
        form.addRow("Validation split:", self.behavior_val_split_spin)

        self.behavior_device_combo = QtWidgets.QComboBox()
        self._populate_device_combo(self.behavior_device_combo)
        form.addRow("Device:", self.behavior_device_combo)

        self.behavior_unfreeze_check = QtWidgets.QCheckBox(
            "Unfreeze DINOv3 backbone weights"
        )
        form.addRow("", self.behavior_unfreeze_check)

        layout.addWidget(group)
        layout.addStretch()
        return widget

    # ---- TCN Behavior (Pose / CSV) ----

    def _create_tcn_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        group = QtWidgets.QGroupBox("TCN Behavior Parameters")
        form = QtWidgets.QFormLayout(group)

        self.tcn_epochs_spin = QtWidgets.QSpinBox()
        self.tcn_epochs_spin.setRange(0, 2000)
        self.tcn_epochs_spin.setSpecialValueText("Use config YAML value")
        self.tcn_epochs_spin.setValue(0)
        form.addRow("Epochs override:", self.tcn_epochs_spin)

        self.tcn_ckpt_edit = QtWidgets.QLineEdit("best_model.pt")
        form.addRow("Checkpoint filename:", self.tcn_ckpt_edit)

        self.tcn_device_combo = QtWidgets.QComboBox()
        self._populate_device_combo(self.tcn_device_combo)
        form.addRow("Device:", self.tcn_device_combo)

        hint = QtWidgets.QLabel(
            "Session splits, feature extraction, sequence length, and TCN layers are loaded "
            "from the selected YAML config file."
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        form.addRow("", hint)

        layout.addWidget(group)
        layout.addStretch()
        return widget

    # ---- Polygon Classifier (Tracking) ----

    def _create_polygon_options(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        group = QtWidgets.QGroupBox("Polygon Classifier Parameters")
        form = QtWidgets.QFormLayout(group)

        self.polygon_model_type_combo = QtWidgets.QComboBox()
        for label, value in POLYGON_MODEL_TYPE_CHOICES:
            self.polygon_model_type_combo.addItem(label, userData=value)
        form.addRow("Architecture:", self.polygon_model_type_combo)

        test_row = QtWidgets.QHBoxLayout()
        self.polygon_test_csv_edit = QtWidgets.QLineEdit()
        self.polygon_test_csv_edit.setClearButtonEnabled(True)
        self.polygon_test_csv_edit.setPlaceholderText(
            "Optional: test_polygon_points.csv (only when training from a CSV)"
        )
        test_row.addWidget(self.polygon_test_csv_edit, 1)
        test_btn = QtWidgets.QPushButton("Browse…")
        test_btn.clicked.connect(self._browse_polygon_test_csv)
        test_row.addWidget(test_btn)
        form.addRow("Test CSV:", test_row)

        self.polygon_epochs_spin = QtWidgets.QSpinBox()
        self.polygon_epochs_spin.setRange(0, 5000)
        self.polygon_epochs_spin.setSpecialValueText("Model default")
        self.polygon_epochs_spin.setValue(0)
        form.addRow("Epochs:", self.polygon_epochs_spin)

        self.polygon_batch_spin = QtWidgets.QSpinBox()
        self.polygon_batch_spin.setRange(0, 512)
        self.polygon_batch_spin.setSpecialValueText("Model default")
        self.polygon_batch_spin.setValue(0)
        form.addRow("Batch size:", self.polygon_batch_spin)

        self.polygon_lr_spin = QtWidgets.QDoubleSpinBox()
        self.polygon_lr_spin.setDecimals(6)
        self.polygon_lr_spin.setRange(0.0, 1.0)
        self.polygon_lr_spin.setSingleStep(1e-4)
        self.polygon_lr_spin.setSpecialValueText("Model default")
        self.polygon_lr_spin.setValue(0.0)
        form.addRow("Learning rate:", self.polygon_lr_spin)

        self.polygon_device_combo = QtWidgets.QComboBox()
        self._populate_device_combo(self.polygon_device_combo)
        form.addRow("Device:", self.polygon_device_combo)

        layout.addWidget(group)
        layout.addStretch()
        return widget

    def _browse_polygon_test_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Polygon Test CSV",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if path:
            self.polygon_test_csv_edit.setText(path)

    # ---- helpers ----

    def _mark_yolo_preset_custom(self, *_args: Any) -> None:
        if getattr(self, "_applying_yolo_preset", False):
            return
        self._yolo_preset_manually_set = True
        custom_idx = self.yolo_train_preset_combo.findData("custom")
        if (
            custom_idx >= 0
            and self.yolo_train_preset_combo.currentIndex() != custom_idx
        ):
            self.yolo_train_preset_combo.blockSignals(True)
            self.yolo_train_preset_combo.setCurrentIndex(custom_idx)
            self.yolo_train_preset_combo.blockSignals(False)

    def _populate_device_combo(self, combo: QtWidgets.QComboBox) -> None:
        populate_yolo_device_combo(combo)

    def _on_yolo_train_preset_changed(self) -> None:
        key = str(self.yolo_train_preset_combo.currentData() or "").strip().lower()
        if not key or key == "custom":
            return
        self._yolo_preset_manually_set = True
        self._apply_yolo_train_preset(key)

    def _apply_yolo_train_preset(self, preset_key: str) -> None:
        try:
            preset = get_yolo_train_preset(preset_key)
        except ValueError:
            return
        self._applying_yolo_preset = True
        try:
            idx = self.yolo_train_preset_combo.findData(preset.key)
            if idx >= 0 and self.yolo_train_preset_combo.currentIndex() != idx:
                self.yolo_train_preset_combo.blockSignals(True)
                self.yolo_train_preset_combo.setCurrentIndex(idx)
                self.yolo_train_preset_combo.blockSignals(False)

            self.yolo_epochs_spin.setValue(int(preset.epochs))
            self.yolo_batch_spin.setValue(int(preset.batch))
            self.yolo_imgsz_spin.setValue(int(preset.imgsz))
            self.yolo_lr_spin.setValue(float(preset.lr0))
            self.yolo_lrf_spin.setValue(float(preset.lrf))
            if hasattr(self, "yolo_weight_decay_spin"):
                self.yolo_weight_decay_spin.setValue(float(preset.weight_decay))
            self.yolo_patience_spin.setValue(int(preset.patience))
            self.yolo_freeze_spin.setValue(int(preset.freeze))
            self.yolo_close_mosaic_spin.setValue(int(preset.close_mosaic))
            self.yolo_cos_lr_check.setChecked(bool(preset.cos_lr))
            for i in range(self.yolo_cache_combo.count()):
                if self.yolo_cache_combo.itemData(i) == preset.cache:
                    self.yolo_cache_combo.setCurrentIndex(i)
                    break

            for i in range(self.yolo_optimizer_combo.count()):
                if (
                    str(self.yolo_optimizer_combo.itemData(i)).lower()
                    == str(preset.optimizer).lower()
                ):
                    self.yolo_optimizer_combo.setCurrentIndex(i)
                    break
        finally:
            self._applying_yolo_preset = False

    def _update_yolo_model(self) -> None:
        family = str(self.yolo_family_combo.currentData() or "yolo11")
        task = self.yolo_task_combo.currentText()
        size = self.yolo_size_combo.currentText()
        computed = _compute_yolo_weight_name(task, size, family=family)
        self.yolo_model_label.setText(computed)

    def _on_yolo_preset_changed(self) -> None:
        """Handle weight dropdown change - sync family/task/size combos and resume state."""
        wf = str(self.yolo_weights_combo.currentData() or "").strip()
        if wf:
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

        is_local_ckpt = bool(wf and Path(wf).expanduser().is_file())
        self.yolo_resume_check.setEnabled(is_local_ckpt)
        if not is_local_ckpt and self.yolo_resume_check.isChecked():
            self.yolo_resume_check.setChecked(False)
        self._update_yolo_model_label()

    def _update_yolo_model_from_task_size(self) -> None:
        """Update model selection when family/task/size combos change."""
        family = str(self.yolo_family_combo.currentData() or "yolo11")
        task = self.yolo_task_combo.currentText()
        size = self.yolo_size_combo.currentText()
        expected_name = _compute_yolo_weight_name(task, size, family=family)

        self.yolo_weights_combo.blockSignals(True)
        select_or_insert_yolo_weight(self.yolo_weights_combo, expected_name)
        self.yolo_weights_combo.blockSignals(False)
        self.yolo_resume_check.setEnabled(False)
        self.yolo_resume_check.setChecked(False)
        self._update_yolo_model_label()

    def _update_yolo_model_label(self) -> None:
        """Update the model label based on current selection."""
        wf = str(self.yolo_weights_combo.currentData() or "").strip()
        if not wf:
            self.yolo_model_label.setText("Selected weights: (none)")
            return
        display = format_yolo_weight_display(wf)
        self.yolo_model_label.setText(f"Selected weights: {display or wf}")

    def _parse_task_size_from_weight(
        self, weight_file: str
    ) -> tuple[str | None, str | None]:
        parsed = parse_yolo_weight_spec(weight_file)
        if parsed is None:
            return (None, None)
        _family, task_label, size = parsed
        return (task_label, size)

    def _browse_yolo_weights(self) -> None:
        """Browse for custom YOLO weights file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select YOLO Weights", "", "Model Files (*.pt *.pth);;All Files (*)"
        )
        if path:
            select_or_insert_yolo_weight(
                self.yolo_weights_combo,
                path,
                display_label=f"Custom: {Path(path).name}",
            )
            self._on_yolo_preset_changed()

    def _browse_output(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if folder:
            self.output_dir_edit.setText(folder)

    def validatePage(self) -> bool:
        wizard = self.wizard()
        if not _has_training_wizard_pages(wizard):
            return True
        backend = wizard.select_backend_page.get_backend()
        ds_path = wizard.select_dataset_page.get_dataset_path().strip()
        if backend == "polygon_classifier" and ds_path:
            res = inspect_polygon_classifier_input(
                ds_path,
                test_csv=self.polygon_test_csv_edit.text().strip() or None,
                require_test_csv=True,
            )
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Missing Polygon Test CSV",
                    "\n".join(res.issues),
                )
                return False
        return True

    def get_config(self) -> Dict[str, Any]:
        wizard = self.wizard()
        backend = (
            wizard.select_backend_page.get_backend()
            if _has_training_wizard_pages(wizard)
            else "yolo"
        )

        config: Dict[str, Any] = {
            "backend": backend,
            "output_dir": self.output_dir_edit.text().strip() or None,
        }

        if backend == "yolo":
            preset_key = str(self.yolo_train_preset_combo.currentData() or "custom")
            config.update(
                {
                    "model": str(self.yolo_weights_combo.currentData() or ""),
                    "preset": self.yolo_train_preset_combo.currentText(),
                    "preset_key": preset_key,
                    "epochs": self.yolo_epochs_spin.value(),
                    "batch": self.yolo_batch_spin.value(),
                    "imgsz": self.yolo_imgsz_spin.value(),
                    "device": self.yolo_device_combo.currentData() or "",
                    "lr0": self.yolo_lr_spin.value(),
                    "lrf": self.yolo_lrf_spin.value(),
                    "weight_decay": self.yolo_weight_decay_spin.value(),
                    "patience": self.yolo_patience_spin.value(),
                    "freeze": self.yolo_freeze_spin.value(),
                    "close_mosaic": self.yolo_close_mosaic_spin.value(),
                    "optimizer": str(self.yolo_optimizer_combo.currentData() or "auto"),
                    "cos_lr": self.yolo_cos_lr_check.isChecked(),
                    "cache": self.yolo_cache_combo.currentData(),
                    "plots": self.yolo_plots_check.isChecked(),
                    "resume": self.yolo_resume_check.isChecked(),
                }
            )

        elif backend == "fast_pose":
            preset_key = str(self.fastpose_preset_combo.currentData() or "custom")
            config.update(
                {
                    "preset": self.fastpose_preset_combo.currentText(),
                    "preset_key": preset_key,
                    "backbone": str(
                        self.fastpose_backbone_combo.currentData() or "resnet18"
                    ),
                    "variant": str(
                        self.fastpose_variant_combo.currentData() or "small"
                    ),
                    "mode": str(self.fastpose_mode_combo.currentData() or "auto"),
                    "input_size": self.fastpose_input_size_combo.currentText().strip()
                    or "256",
                    "epochs": int(self.fastpose_epochs_spin.value()),
                    "batch": int(self.fastpose_batch_spin.value()),
                    "lr": float(self.fastpose_lr_spin.value()),
                    "device": normalize_cli_device(
                        str(self.fastpose_device_combo.currentData() or "")
                    ),
                    "pretrained": bool(self.fastpose_pretrained_check.isChecked()),
                    "export_onnx": bool(self.fastpose_export_onnx_check.isChecked()),
                    "pose_schema": self.fastpose_schema_edit.text().strip() or None,
                }
            )

        elif backend == "behavior_classifier":
            config.update(
                {
                    "feature_backbone": str(
                        self.behavior_backbone_combo.currentData() or "dinov3"
                    ),
                    "epochs": int(self.behavior_epochs_spin.value()),
                    "batch": int(self.behavior_batch_spin.value()),
                    "learning_rate": float(self.behavior_lr_spin.value()),
                    "validation_split": float(self.behavior_val_split_spin.value()),
                    "device": normalize_cli_device(
                        str(self.behavior_device_combo.currentData() or "")
                    ),
                    "unfreeze_dinov3": bool(self.behavior_unfreeze_check.isChecked()),
                }
            )

        elif backend == "tcn_behavior":
            ep = int(self.tcn_epochs_spin.value())
            config.update(
                {
                    "epochs": ep if ep > 0 else None,
                    "checkpoint_name": self.tcn_ckpt_edit.text().strip()
                    or "best_model.pt",
                    "device": normalize_cli_device(
                        str(self.tcn_device_combo.currentData() or "")
                    ),
                }
            )

        elif backend == "polygon_classifier":
            ep = int(self.polygon_epochs_spin.value())
            bs = int(self.polygon_batch_spin.value())
            lr_val = float(self.polygon_lr_spin.value())
            config.update(
                {
                    "model_type": str(
                        self.polygon_model_type_combo.currentData() or "tcn"
                    ),
                    "test_csv": self.polygon_test_csv_edit.text().strip() or None,
                    "epochs": ep if ep > 0 else None,
                    "batch": bs if bs > 0 else None,
                    "learning_rate": lr_val if lr_val > 0 else None,
                    "device": normalize_cli_device(
                        str(self.polygon_device_combo.currentData() or "")
                    ),
                }
            )

        elif backend == "dino_kpseg":
            dataset_type = wizard.select_dataset_page.get_dataset_type()
            if dataset_type == "labelme":
                data_format = "labelme"
            elif dataset_type == "coco":
                data_format = "coco"
            else:
                data_format = "yolo"
            config.update(
                {
                    "model": self.dino_model_combo.currentData(),
                    "device": str(self.dino_device_combo.currentData() or ""),
                    "epochs": self.dino_epochs_spin.value(),
                    "batch": self.dino_batch_spin.value(),
                    "short_side": self.dino_short_side_spin.value(),
                    "layers": self.dino_layers_edit.text().strip()
                    or str(dino_defaults.LAYERS),
                    "lr": self.dino_lr_spin.value(),
                    "freeze_bn": self.dino_freeze_bn_combo.currentData(),
                    "radius_px": self.dino_radius_spin.value(),
                    "hidden_dim": self.dino_hidden_dim_spin.value(),
                    "head_type": str(self.dino_head_type_combo.currentData() or ""),
                    "attn_heads": self.dino_attn_heads_spin.value(),
                    "attn_layers": self.dino_attn_layers_spin.value(),
                    "threshold": self.dino_threshold_spin.value(),
                    "bce_type": str(self.dino_bce_type_combo.currentData() or "bce"),
                    "focal_alpha": self.dino_focal_alpha_spin.value(),
                    "focal_gamma": self.dino_focal_gamma_spin.value(),
                    "cache_features": self.dino_cache_features_check.isChecked(),
                    "obj_loss_weight": self.dino_obj_loss_weight_spin.value(),
                    "box_loss_weight": self.dino_box_loss_weight_spin.value(),
                    "inst_loss_weight": self.dino_inst_loss_weight_spin.value(),
                    "multitask_aux_warmup_epochs": self.dino_multitask_aux_warmup_spin.value(),
                    "data_format": data_format,
                }
            )

        else:  # maskrcnn / keypoint_rcnn
            rcnn_cfg: Dict[str, Any] = {
                "max_iterations": self.maskrcnn_iter_spin.value(),
                "batch": self.maskrcnn_batch_spin.value(),
                "base_lr": self.rcnn_lr_spin.value(),
                "score_threshold": self.rcnn_score_spin.value(),
                "checkpoint_period": self.rcnn_ckpt_period_spin.value(),
                "weights": self.rcnn_weights_edit.text().strip() or None,
            }
            if backend == "maskrcnn":
                rcnn_cfg["model_arch"] = str(
                    self.maskrcnn_arch_combo.currentData() or "resnet50_fpn_v2"
                )
            config.update(rcnn_cfg)

        return config
