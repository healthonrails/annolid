"""Unified Train Models dialog supporting YOLO, FastPose, DINO KPSEG, R-CNN, and behavior models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from qtpy import QtCore, QtWidgets

from annolid.gui.theme import semantic_color
from annolid.gui.training_launch import (
    BACKEND_DESCRIPTIONS,
    MASKRCNN_ARCH_CHOICES,
    backend_to_dialog_algo,
    format_dataset_inspection_summary,
    inspect_behavior_video_folder,
    inspect_dino_dataset,
    inspect_fastpose_dataset,
    inspect_polygon_classifier_input,
    inspect_rcnn_dataset,
    inspect_tcn_behavior_config,
    normalize_training_backend,
)
from annolid.gui.widgets.train_model_dino_panel import TrainModelDinoPanelMixin
from annolid.gui.widgets.train_model_extra_panels import TrainModelExtraPanelsMixin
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
from annolid.utils.devices import get_device
from annolid.utils.runs import shared_runs_root
from annolid.yolo import (
    YOLO_MODEL_SIZES as YOLO11_MODEL_SIZES,  # noqa: F401
    YOLO_TASK_SUFFIXES as YOLO11_TASK_SUFFIXES,  # noqa: F401
)

logger = logging.getLogger(__name__)


class TrainModelDialog(
    TrainModelDinoPanelMixin, TrainModelExtraPanelsMixin, QtWidgets.QDialog
):
    """Advanced model training dialog supporting YOLO, FastPose, DINO KPSEG, R-CNN, and behavior classifiers."""

    colab_requested = QtCore.Signal(dict)
    open_wizard_requested = QtCore.Signal(dict)
    open_monitor_requested = QtCore.Signal()
    open_fastpose_studio_requested = QtCore.Signal(str)
    open_polygon_workbench_requested = QtCore.Signal()

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        dataset_path: Optional[str] = None,
        initial_algo: Optional[str] = None,
        initial_weights: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Train Models")

        # -------------------- Defaults (consumed by TrainingWorkflowMixin)
        self.batch_size = 8
        self.algo = backend_to_dialog_algo(initial_algo) if initial_algo else "YOLO"
        self.config_file: Optional[str] = None
        self.out_dir: Optional[str] = None
        self.max_iterations = 2000
        self.trained_model: Optional[str] = None

        # Torchvision R-CNN hyperparameters (Advanced tab)
        self.rcnn_base_lr = 0.0025
        self.rcnn_score_threshold = 0.15
        self.rcnn_checkpoint_period = 1000
        self.maskrcnn_arch = "resnet50_fpn_v2"

        # YOLO defaults
        self.image_size = 640
        self.epochs = 100
        self.yolo_epochs = 100
        self.yolo_device = self._default_yolo_device()
        self.yolo_plots = default_yolo_plots_enabled()
        self.yolo_preset = "balanced"
        self.yolo_resume = False
        self.yolo_model_file = self._default_yolo_weight_from_registry()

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
        self._dataset_summary_tone = "muted"

        # DINO KPSEG & extra backend defaults
        self._init_dino_defaults()
        self._init_extra_backend_defaults()
        self._syncing_shared_spins = False

        self._build_ui()
        self._select_algo_radio(self.algo)
        self.update_ui_for_algorithm()

        if dataset_path and str(dataset_path).strip():
            self.configFileLineEdit.setText(str(dataset_path).strip())
        if initial_weights and str(initial_weights).strip():
            self._apply_initial_weights(str(initial_weights).strip())

        self._update_summary_strip()
        self.resize(900, 680)
        self.setSizeGripEnabled(True)

    # -------------------- Public API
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

    def get_rcnn_train_options(self) -> Dict[str, Any]:
        """Return optional Torchvision Mask R-CNN / Keypoint R-CNN hyperparameters."""
        opts: Dict[str, Any] = {
            "base_lr": float(self.rcnn_base_lr),
            "score_threshold": float(self.rcnn_score_threshold),
            "checkpoint_period": int(self.rcnn_checkpoint_period),
        }
        if self.algo == "MaskRCNN":
            opts["model_arch"] = str(self.maskrcnn_arch or "resnet50_fpn_v2")
        return opts

    def _flush_pending_dataset_inspection(self) -> None:
        timer = getattr(self, "_dataset_inspect_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            self._run_debounced_dataset_inspection()

    def get_training_config(self) -> Dict[str, Any]:
        """Return a standardized training config dict compatible with Colab Studio and TrainingWizard."""
        self._flush_pending_dataset_inspection()
        backend = normalize_training_backend(self.algo)
        config: Dict[str, Any] = {
            "backend": backend,
            "dataset_path": self.config_file or "",
            "output_dir": self.out_dir,
            "batch": int(self.batch_size),
        }
        if backend == "yolo":
            config.update(
                {
                    "model": str(self.trained_model or self.yolo_model_file or ""),
                    "preset_key": str(self.yolo_preset or "custom"),
                    "epochs": int(self.epochs),
                    "imgsz": int(self.image_size),
                    "device": str(self.yolo_device or ""),
                    "plots": bool(self.yolo_plots),
                    "resume": bool(self.yolo_resume),
                    **self.get_yolo_train_overrides(),
                }
            )
        elif backend == "fast_pose":
            fp_opts = self.get_fastpose_train_options()
            config.update(
                {
                    "backbone": fp_opts["backbone"],
                    "variant": fp_opts["variant"],
                    "mode": fp_opts["mode"],
                    "input_size": fp_opts["input_size"],
                    "epochs": fp_opts["epochs"],
                    "batch": fp_opts["batch_size"],
                    "lr": fp_opts["lr"],
                    "device": fp_opts["device"],
                    "pretrained": fp_opts["pretrained"],
                    "export_onnx": fp_opts["export_onnx"],
                    "seed": fp_opts["seed"],
                    "pose_schema": fp_opts["pose_schema"],
                }
            )
        elif backend == "dino_kpseg":
            config.update(
                {
                    "model": str(self.dino_model_name or ""),
                    "epochs": int(self.epochs),
                    "device": str(self.yolo_device or ""),
                    "data_format": str(self.dino_data_format or "auto"),
                    "short_side": int(self.dino_short_side),
                    "layers": str(self.dino_layers),
                    "lr": float(self.dino_lr),
                    "head_type": str(self.dino_head_type),
                }
            )
        elif backend == "behavior_classifier":
            beh_opts = self.get_behavior_train_options()
            config.update(
                {
                    "feature_backbone": beh_opts["feature_backbone"],
                    "epochs": beh_opts["epochs"],
                    "batch": beh_opts["batch_size"],
                    "learning_rate": beh_opts["learning_rate"],
                    "validation_split": beh_opts["validation_split"],
                    "dinov3_model_name": beh_opts["dinov3_model_name"],
                    "unfreeze_dinov3": beh_opts["unfreeze_dinov3"],
                    "transformer_dim": beh_opts["transformer_dim"],
                    "feature_dim": beh_opts["feature_dim"],
                    "device": beh_opts["device"],
                }
            )
        elif backend == "tcn_behavior":
            tcn_opts = self.get_tcn_train_options()
            config.update(
                {
                    "checkpoint_name": tcn_opts["checkpoint_name"],
                    "epochs": tcn_opts["epochs"],
                    "device": tcn_opts["device"],
                }
            )
        elif backend == "polygon_classifier":
            poly_opts = self.get_polygon_train_options()
            config.update(
                {
                    "model_type": poly_opts["model_type"],
                    "test_csv": poly_opts["test_csv"],
                    "run_name": poly_opts["run_name"],
                    "epochs": poly_opts["num_epochs"],
                    "batch": poly_opts["batch_size"],
                    "learning_rate": poly_opts["learning_rate"],
                    "window_size": poly_opts["window_size"],
                    "hidden_dim": poly_opts["hidden_dim"],
                    "num_residual_blocks": poly_opts["num_residual_blocks"],
                    "kernel_size": poly_opts["kernel_size"],
                    "dropout": poly_opts["dropout"],
                    "device": poly_opts["device"],
                }
            )
        else:
            config.update(
                {
                    "max_iterations": int(self.max_iterations),
                    "weights": self.trained_model,
                    **self.get_rcnn_train_options(),
                }
            )
        return config

    # -------------------- UI construction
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

    def _select_algo_radio(self, algo_name: str) -> None:
        key = normalize_training_backend(algo_name)
        btn_map = {
            "yolo": self.radio_btn_yolo,
            "fast_pose": self.radio_btn_fast_pose,
            "dino_kpseg": self.radio_btn_dino_kpseg,
            "maskrcnn": self.radio_btn_maskrcnn,
            "keypoint_rcnn": self.radio_btn_keypoint_rcnn,
            "behavior_classifier": self.radio_btn_behavior_classifier,
            "tcn_behavior": self.radio_btn_tcn_behavior,
            "polygon_classifier": self.radio_btn_polygon_classifier,
        }
        target_btn = btn_map.get(key, self.radio_btn_yolo)
        target_btn.blockSignals(True)
        target_btn.setChecked(True)
        target_btn.blockSignals(False)
        self.algo = str(target_btn.text())

    def _apply_initial_weights(self, weights_path: str) -> None:
        if self.algo == "YOLO":
            if Path(weights_path).expanduser().is_file():
                self.trainedModelLineEdit.setText(weights_path)
            else:
                self.yolo_model_file = weights_path
                self.yolo_weights_combo.blockSignals(True)
                select_or_insert_yolo_weight(self.yolo_weights_combo, weights_path)
                self.yolo_weights_combo.blockSignals(False)
                parsed = parse_yolo_weight_spec(weights_path)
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
        elif self.algo in {"MaskRCNN", "Keypoint RCNN"}:
            self.trainedModelLineEdit.setText(weights_path)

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

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if obj is getattr(self, "configFileLineEdit", None):
            if event.type() == QtCore.QEvent.DragEnter:
                if event.mimeData().hasUrls():
                    event.setDropAction(QtCore.Qt.CopyAction)
                    event.accept()
                    return True
            elif event.type() == QtCore.QEvent.Drop:
                urls = event.mimeData().urls()
                if urls:
                    local_path = urls[0].toLocalFile()
                    if local_path:
                        self.configFileLineEdit.setText(local_path)
                event.setDropAction(QtCore.Qt.CopyAction)
                event.accept()
                return True
        return super().eventFilter(obj, event)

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
        else:
            display = format_yolo_weight_display(wf)
            if display and display != wf:
                self.yolo_model_label.setText(f"Selected weights: {display}")
            else:
                self.yolo_model_label.setText(f"Selected weights: {wf}")
        self._update_summary_strip()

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

    def update_yolo_model_filename(self) -> None:
        task_text = self.yolo_task_combo.currentText()
        size_text = self.yolo_size_combo.currentText()
        computed = self._compute_yolo_weight_name(task_text, size_text)

        self.yolo_weights_combo.blockSignals(True)
        selected = select_or_insert_yolo_weight(self.yolo_weights_combo, computed)
        self.yolo_weights_combo.blockSignals(False)
        self.yolo_model_file = selected or computed
        self._update_yolo_resume_enabled()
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
        self._update_yolo_resume_enabled()
        self._update_yolo_model_label()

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

    def _on_open_wizard_clicked(self) -> None:
        self.open_wizard_requested.emit(self.get_training_config())
        self.reject()

    def _on_open_colab_clicked(self) -> None:
        self.colab_requested.emit(self.get_training_config())
        self.reject()

    # -------------------- Binding helpers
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

    def _mark_yolo_preset_custom(self) -> None:
        if self._applying_yolo_preset or self.algo != "YOLO":
            return
        if self.yolo_preset == "custom":
            return
        self.yolo_preset = "custom"
        custom_idx = self.yolo_preset_combo.findData("custom")
        if custom_idx >= 0 and self.yolo_preset_combo.currentIndex() != custom_idx:
            self.yolo_preset_combo.blockSignals(True)
            self.yolo_preset_combo.setCurrentIndex(custom_idx)
            self.yolo_preset_combo.blockSignals(False)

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

    def _update_summary_strip(self) -> None:
        lbl = getattr(self, "summary_strip_label", None)
        if lbl is None:
            return
        ds = (
            Path(self.config_file).name if self.config_file else "(no dataset selected)"
        )
        out = self.out_dir or "default runs root"
        if self.algo == "YOLO":
            model_name = (
                Path(self.trained_model).name
                if self.trained_model
                else (self.yolo_model_file or "—")
            )
            mode = "Resume" if self.yolo_resume else "Train"
            dev = self.yolo_device or "auto"
            text = (
                f"Ready: YOLO {mode} ({model_name}, {self.epochs} epochs, batch {self.batch_size}, "
                f"{self.image_size}px, device={dev})  •  Dataset: {ds}  •  Output: {out}"
            )
        elif self.algo == "Annolid FastPose":
            dev = self.yolo_device or "auto"
            onnx_lbl = "+ONNX" if self.fastpose_export_onnx else "PyTorch"
            text = (
                f"Ready: FastPose ({self.fastpose_backbone}/{self.fastpose_variant}, "
                f"mode={self.fastpose_mode}, {self.fastpose_input_size}, {self.fastpose_epochs} epochs, "
                f"batch {self.fastpose_batch_size}, {onnx_lbl}, device={dev})  •  Dataset: {ds}  •  Output: {out}"
            )
        elif self.algo == "DINO KPSEG":
            dev = self.yolo_device or "auto"
            text = (
                f"Ready: DINO KPSEG ({self.dino_model_name}, {self.epochs} epochs, "
                f"batch {self.batch_size}, head={self.dino_head_type}, device={dev})  •  "
                f"Dataset: {ds}  •  Output: {out}"
            )
        elif self.algo == "Behavior Classifier":
            dev = self.yolo_device or "auto"
            text = (
                f"Ready: Behavior Classifier ({self.behavior_backbone}, {self.behavior_epochs} epochs, "
                f"batch {self.behavior_batch_size}, lr={self.behavior_lr:g}, device={dev})  •  "
                f"Videos: {ds}  •  Output: {out}"
            )
        elif self.algo == "TCN Behavior":
            dev = self.yolo_device or "auto"
            ep_str = (
                f"{self.tcn_epochs} epochs" if self.tcn_epochs > 0 else "config epochs"
            )
            text = (
                f"Ready: TCN Behavior ({ep_str}, ckpt={self.tcn_checkpoint_name}, device={dev})  •  "
                f"Config: {ds}  •  Output: {out}"
            )
        elif self.algo == "Polygon Classifier":
            dev = self.yolo_device or "auto"
            ep_str = (
                f"{self.polygon_epochs} epochs"
                if self.polygon_epochs > 0
                else "default epochs"
            )
            text = (
                f"Ready: Polygon Classifier ({self.polygon_model_type.upper()}, {ep_str}, device={dev})  •  "
                f"Input: {ds}  •  Output: {out}"
            )
        else:
            arch_part = f", {self.maskrcnn_arch}" if self.algo == "MaskRCNN" else ""
            text = (
                f"Ready: {self.algo} ({self.max_iterations} iters, batch {self.batch_size}, "
                f"lr={self.rcnn_base_lr:g}{arch_part})  •  Dataset: {ds}  •  Output: {out}"
            )
        lbl.setText(text)

    # -------------------- Callbacks
    def on_radio_button_checked(self) -> None:
        radio_btn = self.sender()
        if radio_btn and radio_btn.isChecked():
            self.algo = str(radio_btn.text())
            self.update_ui_for_algorithm()

    def update_ui_for_algorithm(self) -> None:
        yolo_selected = self.algo == "YOLO"
        fastpose_selected = self.algo == "Annolid FastPose"
        dino_selected = self.algo == "DINO KPSEG"
        keypoint_selected = self.algo == "Keypoint RCNN"
        maskrcnn_selected = self.algo == "MaskRCNN"
        behavior_selected = self.algo == "Behavior Classifier"
        tcn_selected = self.algo == "TCN Behavior"
        polygon_selected = self.algo == "Polygon Classifier"
        rcnn_selected = maskrcnn_selected or keypoint_selected

        backend_key = normalize_training_backend(self.algo)
        self.backend_description_label.setText(
            BACKEND_DESCRIPTIONS.get(backend_key, "")
        )

        # Synchronize shared Epochs & Batch spinboxes for the active backend
        self._syncing_shared_spins = True
        try:
            self.epochs_spin.blockSignals(True)
            self.batch_spin.blockSignals(True)
            if tcn_selected or polygon_selected:
                self.epochs_spin.setMinimum(0)
                self.epochs_spin.setSpecialValueText(
                    "Use config" if tcn_selected else "Model default"
                )
            else:
                self.epochs_spin.setMinimum(1)
                self.epochs_spin.setSpecialValueText("")

            if polygon_selected:
                self.batch_spin.setMinimum(0)
                self.batch_spin.setSpecialValueText("Model default")
            else:
                self.batch_spin.setMinimum(1)
                self.batch_spin.setSpecialValueText("")

            if yolo_selected:
                self.epochs_spin.setValue(int(self.yolo_epochs))
                self.epochs = int(self.yolo_epochs)
                self.batch_spin.setValue(max(1, int(self.batch_size)))
            elif fastpose_selected:
                self.epochs_spin.setValue(int(self.fastpose_epochs))
                self.epochs = int(self.fastpose_epochs)
                self.batch_spin.setValue(max(1, int(self.fastpose_batch_size)))
            elif dino_selected:
                self.epochs_spin.setValue(int(self.dino_epochs))
                self.epochs = int(self.dino_epochs)
                self.batch_spin.setValue(max(1, int(self.batch_size)))
            elif behavior_selected:
                self.epochs_spin.setValue(int(self.behavior_epochs))
                self.epochs = int(self.behavior_epochs)
                self.batch_spin.setValue(max(1, int(self.behavior_batch_size)))
            elif tcn_selected:
                self.epochs_spin.setValue(int(self.tcn_epochs))
                self.epochs = int(self.tcn_epochs)
            elif polygon_selected:
                self.epochs_spin.setValue(int(self.polygon_epochs))
                self.epochs = int(self.polygon_epochs)
                self.batch_spin.setValue(max(0, int(self.polygon_batch_size)))
            else:
                self.batch_spin.setValue(max(1, int(self.batch_size)))
            self.epochs_spin.blockSignals(False)
            self.batch_spin.blockSignals(False)
        finally:
            self._syncing_shared_spins = False

        self.yolo_model_groupbox.setVisible(yolo_selected)
        self.dino_model_groupbox.setVisible(dino_selected)
        self.fastpose_model_groupbox.setVisible(fastpose_selected)
        self.behavior_model_groupbox.setVisible(behavior_selected)
        self.polygon_model_groupbox.setVisible(polygon_selected)

        # Advanced tab enabled for all backends
        self.tabs.setTabEnabled(1, True)
        if hasattr(self, "_adv_non_dino_scroll"):
            self._adv_non_dino_scroll.setVisible(not dino_selected)
        self.yolo_hyperparams_groupbox.setVisible(yolo_selected)
        self.dino_hyperparams_groupbox.setVisible(dino_selected)
        self.rcnn_hyperparams_groupbox.setVisible(rcnn_selected)
        self.fastpose_hyperparams_groupbox.setVisible(fastpose_selected)
        self.behavior_hyperparams_groupbox.setVisible(behavior_selected)
        self.tcn_hyperparams_groupbox.setVisible(tcn_selected)
        self.polygon_hyperparams_groupbox.setVisible(polygon_selected)
        if hasattr(self, "_maskrcnn_arch_combo") and hasattr(self, "_rcnn_form"):
            self._set_form_row_visible(
                self._rcnn_form, self._maskrcnn_arch_combo, maskrcnn_selected
            )

        # Training form rows
        self._set_form_row_visible(
            self._training_form, self.yolo_preset_combo, yolo_selected
        )
        self._set_form_row_visible(
            self._training_form,
            self.yolo_device_combo,
            not rcnn_selected,
        )
        self._set_form_row_visible(
            self._training_form,
            self.batch_spin,
            not tcn_selected,
        )
        self._set_form_row_visible(self._training_form, self.imgsz_spin, yolo_selected)
        self._set_form_row_visible(
            self._training_form,
            self.epochs_spin,
            not rcnn_selected,
        )
        self._set_form_row_visible(
            self._training_form,
            self.max_iter_spin,
            rcnn_selected,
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

        # IO labels, buttons & placeholders
        if yolo_selected:
            self._io_config_label.setText("Dataset YAML / Folder")
            self.configFileLineEdit.setPlaceholderText(
                "Drop or select data.yaml, YOLO folder, or COCO folder"
            )
            self.configFileButton.setText("YAML…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(True)
        elif fastpose_selected:
            self._io_config_label.setText("Pose dataset")
            self.configFileLineEdit.setPlaceholderText(
                "LabelMe dir, COCO JSON/dir, SLEAP .slp/.h5, DLC CSV/H5, or annotated video"
            )
            self.configFileButton.setText("File…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(True)
        elif dino_selected:
            self._io_config_label.setText("Dataset YAML / Folder")
            self.configFileLineEdit.setPlaceholderText(
                "Drop or select pose data.yaml, labelme_spec.yaml, or COCO folder"
            )
            self.configFileButton.setText("YAML…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(True)
        elif keypoint_selected:
            self._io_config_label.setText("Dataset folder (COCO keypoints)")
            self.configFileLineEdit.setPlaceholderText(
                "Folder containing train/annotations.json (COCO keypoints)"
            )
            self.configFileButton.setText("JSON…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(True)
        elif maskrcnn_selected:
            self._io_config_label.setText("Dataset folder (COCO)")
            self.configFileLineEdit.setPlaceholderText(
                "Folder containing train/annotations.json (COCO masks)"
            )
            self.configFileButton.setText("JSON…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(True)
        elif behavior_selected:
            self._io_config_label.setText("Labeled video folder")
            self.configFileLineEdit.setPlaceholderText(
                "Folder with one subfolder per behavior class containing videos"
            )
            self.configFileButton.setVisible(False)
            self.configFolderButton.setVisible(True)
        elif tcn_selected:
            self._io_config_label.setText("TCN config YAML")
            self.configFileLineEdit.setPlaceholderText(
                "YAML config with train/test sessions, labels, features, and TCN settings"
            )
            self.configFileButton.setText("YAML…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(False)
        else:
            self._io_config_label.setText("Run YAML / Train CSV")
            self.configFileLineEdit.setPlaceholderText(
                "Polygon classifier run_config.yaml or train_polygon_points.csv"
            )
            self.configFileButton.setText("File…")
            self.configFileButton.setVisible(True)
            self.configFolderButton.setVisible(False)

        self._io_model_label.setText(
            "Fine-tune / Resume (.pt)" if yolo_selected else "Initial weights (.pth)"
        )
        self.trainedModelLineEdit.setPlaceholderText(
            "Optional: local best.pt / last.pt for fine-tuning or resuming"
            if yolo_selected
            else "Optional: pretrained .pth checkpoint to continue from"
        )

        # Resume / model weights row — show for YOLO, MaskRCNN, and Keypoint RCNN
        self._set_form_row_visible(
            self._io_form, self._io_model_row, bool(yolo_selected or rcnn_selected)
        )
        self._set_form_row_visible(
            self._io_form, self.yolo_resume_checkbox, bool(yolo_selected)
        )
        self._set_form_row_visible(
            self._io_form, self.dino_data_format_combo, bool(dino_selected)
        )

        if self.config_file:
            self._inspect_current_dataset(self.config_file)
        else:
            self._set_dataset_summary_display("", tone="muted")

        self._update_dino_augment_enabled_state()
        self._update_summary_strip()

    def _on_batch_changed(self, value: int) -> None:
        if getattr(self, "_syncing_shared_spins", False):
            return
        if self.algo == "Annolid FastPose":
            self.fastpose_batch_size = int(value)
            self._mark_fastpose_preset_custom()
        elif self.algo == "Behavior Classifier":
            self.behavior_batch_size = int(value)
        elif self.algo == "Polygon Classifier":
            self.polygon_batch_size = int(value)
        else:
            self.batch_size = int(value)
            self._mark_yolo_preset_custom()
        self._update_summary_strip()

    def _on_imgsz_changed(self, value: int) -> None:
        self.image_size = int(value)
        self._mark_yolo_preset_custom()
        self._update_summary_strip()

    def _on_epochs_changed(self, value: int) -> None:
        if getattr(self, "_syncing_shared_spins", False):
            return
        self.epochs = int(value)
        if self.algo == "DINO KPSEG":
            self.dino_epochs = int(value)
        elif self.algo == "Annolid FastPose":
            self.fastpose_epochs = int(value)
            self._mark_fastpose_preset_custom()
        elif self.algo == "Behavior Classifier":
            self.behavior_epochs = int(value)
        elif self.algo == "TCN Behavior":
            self.tcn_epochs = int(value)
        elif self.algo == "Polygon Classifier":
            self.polygon_epochs = int(value)
        elif self.algo == "YOLO":
            self.yolo_epochs = int(value)
            self._mark_yolo_preset_custom()
        self._update_summary_strip()

    def _on_device_changed(self) -> None:
        value = self.yolo_device_combo.currentData()
        self.yolo_device = str(value or "").strip().lower()
        self._update_summary_strip()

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
        self._update_summary_strip()

    def _refresh_semantic_styles(self) -> None:
        muted = semantic_color("muted", widget=self)
        if hasattr(self, "backend_description_label"):
            self.backend_description_label.setStyleSheet(
                f"color: {muted}; font-size: 11px;"
            )
        if hasattr(self, "summary_strip_label"):
            self.summary_strip_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        if hasattr(self, "yolo_dataset_summary_label"):
            tone = getattr(self, "_dataset_summary_tone", "muted")
            self.yolo_dataset_summary_label.setStyleSheet(
                f"color: {semantic_color(tone, widget=self)}; font-size: 11px;"
            )

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self._refresh_semantic_styles()

    def _set_dataset_summary_display(self, text: str, *, tone: str = "muted") -> None:
        self._dataset_summary_tone = tone
        self.yolo_dataset_summary_label.setText(text)
        if text:
            self.yolo_dataset_summary_label.setStyleSheet(
                f"color: {semantic_color(tone, widget=self)}; font-size: 11px;"
            )
            self._set_form_row_visible(
                self._io_form, self.yolo_dataset_summary_label, True
            )
        else:
            self._set_form_row_visible(
                self._io_form, self.yolo_dataset_summary_label, False
            )

    def _on_config_text_changed(self, text: str) -> None:
        cleaned = str(text or "").strip()
        self.config_file = cleaned or None
        if not cleaned:
            self._dataset_inspect_timer.stop()
            self._set_dataset_summary_display("", tone="muted")
        elif self.configFileLineEdit.hasFocus():
            # Debounce interactive keystrokes to avoid rescanning disk on every char.
            self._dataset_inspect_timer.start()
        else:
            self._dataset_inspect_timer.stop()
            self._inspect_current_dataset(cleaned)
        self._update_summary_strip()

    def _run_debounced_dataset_inspection(self) -> None:
        cleaned = str(self.config_file or "").strip()
        if cleaned:
            self._inspect_current_dataset(cleaned)
        else:
            self._set_dataset_summary_display("", tone="muted")

    def _on_config_line_edited(self) -> None:
        self._dataset_inspect_timer.stop()
        text = self.configFileLineEdit.text().strip()
        self.config_file = text or None
        if text:
            self._inspect_current_dataset(text)
        else:
            self._set_dataset_summary_display("", tone="muted")
        self._update_summary_strip()

    def _inspect_current_dataset(self, path_str: str) -> None:
        if not path_str:
            self._set_dataset_summary_display("", tone="muted")
            return
        if self.algo == "YOLO":
            self._inspect_yolo_dataset_path(path_str)
            return
        if self.algo == "Annolid FastPose":
            try:
                res = inspect_fastpose_dataset(path_str)
            except (OSError, ValueError, TypeError, RuntimeError):
                logger.debug("FastPose dataset inspection failed", exc_info=True)
                return
            self._set_dataset_summary_display(
                format_dataset_inspection_summary(res),
                tone="success" if res.is_valid else "warning",
            )
            return
        if self.algo == "DINO KPSEG":
            try:
                res = inspect_dino_dataset(
                    path_str, data_format=str(self.dino_data_format or "auto")
                )
            except (OSError, ValueError, TypeError, RuntimeError):
                logger.debug("DINO dataset inspection failed", exc_info=True)
                return
            self._set_dataset_summary_display(
                format_dataset_inspection_summary(res),
                tone="success" if res.is_valid else "warning",
            )
            return
        if self.algo == "Behavior Classifier":
            try:
                res = inspect_behavior_video_folder(path_str)
            except (OSError, ValueError, TypeError, RuntimeError):
                logger.debug("Behavior video folder inspection failed", exc_info=True)
                return
            self._set_dataset_summary_display(
                format_dataset_inspection_summary(res),
                tone="success" if res.is_valid else "warning",
            )
            return
        if self.algo == "TCN Behavior":
            try:
                res = inspect_tcn_behavior_config(path_str)
            except (OSError, ValueError, TypeError, RuntimeError):
                logger.debug("TCN config inspection failed", exc_info=True)
                return
            self._set_dataset_summary_display(
                format_dataset_inspection_summary(res),
                tone="success" if res.is_valid else "warning",
            )
            return
        if self.algo == "Polygon Classifier":
            try:
                res = inspect_polygon_classifier_input(
                    path_str, test_csv=self.polygon_test_csv or None
                )
            except (OSError, ValueError, TypeError, RuntimeError):
                logger.debug(
                    "Polygon classifier input inspection failed", exc_info=True
                )
                return
            self._set_dataset_summary_display(
                format_dataset_inspection_summary(res),
                tone="success" if res.is_valid else "warning",
            )
            return
        require_kpts = self.algo == "Keypoint RCNN"
        try:
            res = inspect_rcnn_dataset(path_str, require_keypoints=require_kpts)
        except (OSError, ValueError, TypeError, RuntimeError):
            logger.debug("R-CNN dataset inspection failed", exc_info=True)
            return
        self._set_dataset_summary_display(
            format_dataset_inspection_summary(res),
            tone="success" if res.is_valid else "warning",
        )

    def _inspect_yolo_dataset_path(self, path_str: str) -> None:
        if not path_str:
            self._set_dataset_summary_display("", tone="muted")
            return
        try:
            from annolid.yolo.dataset_prep import inspect_yolo_dataset

            summary = inspect_yolo_dataset(path_str)
        except (OSError, ValueError, TypeError, RuntimeError, ImportError):
            logger.debug("YOLO dataset inspection failed", exc_info=True)
            return
        if not summary.is_valid:
            msg = "; ".join(summary.issues[:2])
            self._set_dataset_summary_display(f"Dataset check: {msg}", tone="warning")
            return

        self._set_dataset_summary_display(
            format_yolo_dataset_summary(summary), tone="success"
        )
        # Auto-sync YOLO task selector when dataset task is unambiguous and no local ckpt selected
        if summary.task in {"detect", "seg", "pose", "obb", "cls"}:
            has_trained_ckpt = bool(str(self.trained_model or "").strip())
            current_weight = str(self.yolo_model_file or "").strip()
            has_local_base = bool(
                current_weight and Path(current_weight).expanduser().is_file()
            )
            if not has_trained_ckpt and not has_local_base:
                task_label = task_key_to_label(summary.task)
                if task_label and self.yolo_task_combo.currentText() != task_label:
                    self.yolo_task_combo.setCurrentText(task_label)

    def on_config_file_button_clicked(self) -> None:
        file_dialog = QtWidgets.QFileDialog(self)
        file_dialog.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if self.algo in {"YOLO", "DINO KPSEG", "TCN Behavior"}:
            file_dialog.setNameFilter("YAML files (*.yaml *.yml);;All files (*)")
        elif self.algo == "Annolid FastPose":
            file_dialog.setNameFilter(
                "Pose datasets (*.json *.slp *.h5 *.csv *.yaml *.yml *.mp4 *.avi *.mov);;All files (*)"
            )
        elif self.algo == "Polygon Classifier":
            file_dialog.setNameFilter(
                "Config or CSV (*.yaml *.yml *.csv);;All files (*)"
            )
        else:
            file_dialog.setNameFilter(
                "COCO annotations (*.json);;YAML files (*.yaml *.yml);;All files (*)"
            )

        if file_dialog.exec_():
            selected_files = file_dialog.selectedFiles()
            if selected_files:
                self.configFileLineEdit.setText(selected_files[0])

    def on_config_folder_button_clicked(self) -> None:
        caption_map = {
            "Keypoint RCNN": "Select COCO Keypoints Dataset Folder",
            "MaskRCNN": "Select COCO Dataset Folder",
            "Annolid FastPose": "Select LabelMe, COCO, or DLC Pose Folder",
            "Behavior Classifier": "Select Labeled Behavior Video Folder",
        }
        caption = caption_map.get(self.algo, "Select YOLO or COCO Dataset Folder")
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, caption)
        if folder:
            self.configFileLineEdit.setText(folder)

    def _update_yolo_resume_enabled(self) -> None:
        if not hasattr(self, "yolo_resume_checkbox"):
            return
        has_trained_ckpt = bool(str(self.trained_model or "").strip())
        wf = str(self.yolo_model_file or "").strip()
        has_local_base_ckpt = bool(wf and Path(wf).expanduser().is_file())
        has_ckpt = has_trained_ckpt or has_local_base_ckpt
        self.yolo_resume_checkbox.setEnabled(has_ckpt)
        if not has_ckpt and self.yolo_resume_checkbox.isChecked():
            self.yolo_resume_checkbox.setChecked(False)

    def _on_trained_model_text_changed(self, text: str) -> None:
        cleaned = str(text or "").strip()
        self.trained_model = cleaned or None
        self._update_yolo_resume_enabled()
        self._update_summary_strip()

    def on_trained_model_button_clicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Select Model Checkpoint (Fine-tune / Resume)",
            directory=str(Path()),
            filter="YOLO/Model Weights (*.pt *.pth);;All Files (*.*)",
        )
        if selected:
            self.trainedModelLineEdit.setText(selected)

    def _on_out_dir_text_changed(self, text: str) -> None:
        cleaned = str(text or "").strip()
        self.out_dir = cleaned or None
        self._update_summary_strip()

    def on_out_dir_button_clicked(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if folder:
            self.out_dir = folder
            self.outDirLineEdit.setText(folder)

    # -------------------- Hyperparams (Advanced tab)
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

    # -------------------- Accept / Reject
    def reject(self) -> None:
        timer = getattr(self, "_dataset_inspect_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        super().reject()

    def accept(self) -> None:
        self._flush_pending_dataset_inspection()
        cfg_text = str(self.config_file or "").strip()
        if not cfg_text:
            missing_msgs = {
                "YOLO": "Please select a dataset YAML file or dataset folder.",
                "DINO KPSEG": "Please select a pose YAML file or dataset folder.",
                "Annolid FastPose": "Please select a LabelMe folder, COCO JSON/folder, SLEAP/DLC file, or annotated video.",
                "Behavior Classifier": "Please select a folder containing behavior class subfolders of videos.",
                "TCN Behavior": "Please select a TCN behavior YAML configuration file.",
                "Polygon Classifier": "Please select a polygon classifier run_config.yaml or train feature CSV.",
            }
            msg = missing_msgs.get(
                self.algo, f"Please select a COCO dataset folder for {self.algo}."
            )
            QtWidgets.QMessageBox.warning(self, "Missing Dataset", msg)
            return

        is_remote = cfg_text.startswith(("http://", "https://", "rtsp://", "rtmp://"))
        if is_remote:
            QtWidgets.QMessageBox.warning(
                self,
                "Unsupported Remote Dataset",
                "Remote URLs are not supported as local training datasets.\n"
                "Please select a local dataset file or folder.",
            )
            return
        if not Path(cfg_text).expanduser().exists():
            QtWidgets.QMessageBox.warning(
                self,
                "Dataset Not Found",
                f"The selected dataset path does not exist:\n{cfg_text}",
            )
            return

        if self.algo == "YOLO":
            yolo_wf = str(self.yolo_model_file or "").strip()
            if not yolo_wf:
                QtWidgets.QMessageBox.warning(
                    self, "Missing Weights", "Please select YOLO weights."
                )
                return
            looks_like_path = (
                "/" in yolo_wf
                or "\\" in yolo_wf
                or yolo_wf.startswith((".", "~"))
                or Path(yolo_wf).is_absolute()
            )
            if looks_like_path and not Path(yolo_wf).expanduser().exists():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Weights Not Found",
                    f"The selected YOLO weights path does not exist:\n{yolo_wf}",
                )
                return

        if (
            self.algo in {"YOLO", "MaskRCNN", "Keypoint RCNN"}
            and self.trained_model
            and not Path(self.trained_model).expanduser().is_file()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Checkpoint Not Found",
                f"The selected checkpoint file does not exist:\n{self.trained_model}",
            )
            return

        if self.algo == "YOLO" and self.yolo_resume:
            has_local_resume = bool(
                (self.trained_model and Path(self.trained_model).expanduser().is_file())
                or (
                    self.yolo_model_file
                    and Path(str(self.yolo_model_file)).expanduser().is_file()
                )
            )
            if not has_local_resume:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Resume Checkpoint Required",
                    "Resuming YOLO training requires an existing local checkpoint file (e.g., last.pt).",
                )
                return

        if not is_remote and self.algo == "YOLO":
            from annolid.yolo.dataset_prep import inspect_yolo_dataset

            res = inspect_yolo_dataset(cfg_text)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid YOLO Dataset",
                    "\n".join(res.issues),
                )
                return

        if not is_remote and self.algo in {"MaskRCNN", "Keypoint RCNN"}:
            res = inspect_rcnn_dataset(
                cfg_text, require_keypoints=(self.algo == "Keypoint RCNN")
            )
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid COCO Dataset",
                    "\n".join(res.issues)
                    + f"\n\nResolved folder:\n{res.resolved_path}",
                )
                return

        if not is_remote and self.algo == "Annolid FastPose":
            res = inspect_fastpose_dataset(cfg_text)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid FastPose Dataset",
                    "\n".join(res.issues),
                )
                return

        if not is_remote and self.algo == "DINO KPSEG":
            res = inspect_dino_dataset(
                cfg_text, data_format=str(self.dino_data_format or "auto")
            )
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid DINO KPSEG Dataset",
                    "\n".join(res.issues),
                )
                return

        if not is_remote and self.algo == "Behavior Classifier":
            res = inspect_behavior_video_folder(cfg_text)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Behavior Video Folder",
                    "\n".join(res.issues),
                )
                return

        if not is_remote and self.algo == "TCN Behavior":
            res = inspect_tcn_behavior_config(cfg_text)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid TCN Behavior Config",
                    "\n".join(res.issues),
                )
                return

        if not is_remote and self.algo == "Polygon Classifier":
            res = inspect_polygon_classifier_input(
                cfg_text, test_csv=self.polygon_test_csv or None
            )
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Polygon Classifier Input",
                    "\n".join(res.issues),
                )
                return

        super().accept()


__all__ = ["TrainModelDialog"]
