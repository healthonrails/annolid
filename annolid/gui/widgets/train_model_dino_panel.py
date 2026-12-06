"""Organized DINO KPSEG configuration panel mixin for TrainModelDialog."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.models_registry import PATCH_SIMILARITY_DEFAULT_MODEL
from annolid.gui.widgets.dino_training_ui_shared import (
    apply_dino_bce_control_state,
    apply_dino_head_control_state,
    configure_dino_model_combo,
    create_dino_head_loss_controls,
)
from annolid.segmentation.dino_kpseg import defaults as dino_defaults

logger = logging.getLogger(__name__)


class TrainModelDinoPanelMixin:
    """Builds and manages DINO KPSEG backbone and tabbed Advanced controls."""

    def _init_dino_defaults(self) -> None:
        self.dino_epochs = 210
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

    def get_dino_training_kwargs(self) -> Dict[str, Any]:
        """Return all keyword arguments expected by ``DinoKPSEGTrainingManager.start_training``."""
        seed_val = int(getattr(self, "dino_seed", -1))
        return {
            "data_format": str(getattr(self, "dino_data_format", "auto") or "auto"),
            "out_dir": getattr(self, "out_dir", None),
            "model_name": str(getattr(self, "dino_model_name", "") or ""),
            "short_side": int(
                getattr(self, "dino_short_side", dino_defaults.SHORT_SIDE)
            ),
            "layers": str(
                getattr(self, "dino_layers", dino_defaults.LAYERS)
                or dino_defaults.LAYERS
            ),
            "radius_px": float(
                getattr(self, "dino_radius_px", dino_defaults.RADIUS_PX)
            ),
            "hidden_dim": int(
                getattr(self, "dino_hidden_dim", dino_defaults.HIDDEN_DIM)
            ),
            "lr": float(getattr(self, "dino_lr", dino_defaults.LR)),
            "epochs": int(getattr(self, "epochs", self.dino_epochs)),
            "batch_size": int(getattr(self, "batch_size", dino_defaults.BATCH)),
            "threshold": float(
                getattr(self, "dino_threshold", dino_defaults.THRESHOLD)
            ),
            "bce_type": str(
                getattr(self, "dino_bce_type", dino_defaults.BCE_TYPE)
                or dino_defaults.BCE_TYPE
            ),
            "focal_alpha": float(
                getattr(self, "dino_focal_alpha", dino_defaults.FOCAL_ALPHA)
            ),
            "focal_gamma": float(
                getattr(self, "dino_focal_gamma", dino_defaults.FOCAL_GAMMA)
            ),
            "coord_warmup_epochs": int(
                getattr(
                    self, "dino_coord_warmup_epochs", dino_defaults.COORD_WARMUP_EPOCHS
                )
            ),
            "radius_schedule": str(
                getattr(self, "dino_radius_schedule", dino_defaults.RADIUS_SCHEDULE)
                or dino_defaults.RADIUS_SCHEDULE
            ),
            "radius_start_px": float(
                getattr(self, "dino_radius_start_px", dino_defaults.RADIUS_START_PX)
            ),
            "radius_end_px": float(
                getattr(self, "dino_radius_end_px", dino_defaults.RADIUS_END_PX)
            ),
            "overfit_n": int(getattr(self, "dino_overfit_n", 0)),
            "device": getattr(self, "yolo_device", None),
            "cache_features": bool(getattr(self, "dino_cache_features", True)),
            "head_type": str(
                getattr(self, "dino_head_type", dino_defaults.HEAD_TYPE)
                or dino_defaults.HEAD_TYPE
            ),
            "attn_heads": int(
                getattr(self, "dino_attn_heads", dino_defaults.ATTN_HEADS)
            ),
            "attn_layers": int(
                getattr(self, "dino_attn_layers", dino_defaults.ATTN_LAYERS)
            ),
            "lr_pair_loss_weight": float(
                getattr(
                    self, "dino_lr_pair_loss_weight", dino_defaults.LR_PAIR_LOSS_WEIGHT
                )
            ),
            "lr_pair_margin_px": float(
                getattr(self, "dino_lr_pair_margin_px", dino_defaults.LR_PAIR_MARGIN_PX)
            ),
            "lr_side_loss_weight": float(
                getattr(
                    self, "dino_lr_side_loss_weight", dino_defaults.LR_SIDE_LOSS_WEIGHT
                )
            ),
            "lr_side_loss_margin": float(
                getattr(
                    self, "dino_lr_side_loss_margin", dino_defaults.LR_SIDE_LOSS_MARGIN
                )
            ),
            "obj_loss_weight": float(
                getattr(self, "dino_obj_loss_weight", dino_defaults.OBJ_LOSS_WEIGHT)
            ),
            "box_loss_weight": float(
                getattr(self, "dino_box_loss_weight", dino_defaults.BOX_LOSS_WEIGHT)
            ),
            "inst_loss_weight": float(
                getattr(self, "dino_inst_loss_weight", dino_defaults.INST_LOSS_WEIGHT)
            ),
            "multitask_aux_warmup_epochs": int(
                getattr(
                    self,
                    "dino_multitask_aux_warmup_epochs",
                    dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
                )
            ),
            "early_stop_patience": int(
                getattr(self, "dino_patience", dino_defaults.EARLY_STOP_PATIENCE)
            ),
            "early_stop_min_delta": float(
                getattr(self, "dino_min_delta", dino_defaults.EARLY_STOP_MIN_DELTA)
            ),
            "early_stop_min_epochs": int(
                getattr(self, "dino_min_epochs", dino_defaults.EARLY_STOP_MIN_EPOCHS)
            ),
            "best_metric": str(
                getattr(self, "dino_best_metric", dino_defaults.BEST_METRIC)
                or dino_defaults.BEST_METRIC
            ),
            "early_stop_metric": str(
                getattr(self, "dino_early_stop_metric", dino_defaults.EARLY_STOP_METRIC)
                or dino_defaults.EARLY_STOP_METRIC
            ),
            "pck_weighted_weights": str(
                getattr(
                    self,
                    "dino_pck_weighted_weights",
                    dino_defaults.PCK_WEIGHTED_WEIGHTS,
                )
                or dino_defaults.PCK_WEIGHTED_WEIGHTS
            ),
            "augment": bool(
                getattr(self, "dino_augment_enabled", dino_defaults.AUGMENT_ENABLED)
            ),
            "hflip": float(getattr(self, "dino_hflip_prob", dino_defaults.HFLIP)),
            "degrees": float(getattr(self, "dino_degrees", dino_defaults.DEGREES)),
            "translate": float(
                getattr(self, "dino_translate", dino_defaults.TRANSLATE)
            ),
            "scale": float(getattr(self, "dino_scale", dino_defaults.SCALE)),
            "brightness": float(
                getattr(self, "dino_brightness", dino_defaults.BRIGHTNESS)
            ),
            "contrast": float(getattr(self, "dino_contrast", dino_defaults.CONTRAST)),
            "saturation": float(
                getattr(self, "dino_saturation", dino_defaults.SATURATION)
            ),
            "seed": (seed_val if seed_val >= 0 else None),
            "tb_add_graph": bool(getattr(self, "dino_tb_add_graph", False)),
            "tb_projector": bool(
                getattr(self, "dino_tb_projector", dino_defaults.TB_PROJECTOR)
            ),
            "tb_projector_split": str(
                getattr(
                    self, "dino_tb_projector_split", dino_defaults.TB_PROJECTOR_SPLIT
                )
                or dino_defaults.TB_PROJECTOR_SPLIT
            ),
            "tb_projector_max_images": int(
                getattr(
                    self,
                    "dino_tb_projector_max_images",
                    dino_defaults.TB_PROJECTOR_MAX_IMAGES,
                )
            ),
            "tb_projector_max_patches": int(
                getattr(
                    self,
                    "dino_tb_projector_max_patches",
                    dino_defaults.TB_PROJECTOR_MAX_PATCHES,
                )
            ),
            "tb_projector_per_image_per_keypoint": int(
                getattr(
                    self,
                    "dino_tb_projector_per_image_per_keypoint",
                    dino_defaults.TB_PROJECTOR_PER_IMAGE_PER_KEYPOINT,
                )
            ),
            "tb_projector_pos_threshold": float(
                getattr(
                    self,
                    "dino_tb_projector_pos_threshold",
                    dino_defaults.TB_PROJECTOR_POS_THRESHOLD,
                )
            ),
            "tb_projector_crop_px": int(
                getattr(
                    self,
                    "dino_tb_projector_crop_px",
                    dino_defaults.TB_PROJECTOR_CROP_PX,
                )
            ),
            "tb_projector_sprite_border_px": int(
                getattr(
                    self,
                    "dino_tb_projector_sprite_border_px",
                    dino_defaults.TB_PROJECTOR_SPRITE_BORDER_PX,
                )
            ),
            "tb_projector_add_negatives": bool(
                getattr(
                    self,
                    "dino_tb_projector_add_negatives",
                    dino_defaults.TB_PROJECTOR_ADD_NEGATIVES,
                )
            ),
            "tb_projector_neg_threshold": float(
                getattr(
                    self,
                    "dino_tb_projector_neg_threshold",
                    dino_defaults.TB_PROJECTOR_NEG_THRESHOLD,
                )
            ),
            "tb_projector_negatives_per_image": int(
                getattr(
                    self,
                    "dino_tb_projector_negatives_per_image",
                    dino_defaults.TB_PROJECTOR_NEGATIVES_PER_IMAGE,
                )
            ),
            "auto_safe_mode": bool(getattr(self, "dino_auto_safe_mode", True)),
            "workers": int(getattr(self, "dino_workers", 0)),
            "max_cpu_threads": int(getattr(self, "dino_max_cpu_threads", 8)),
            "max_interop_threads": int(getattr(self, "dino_max_interop_threads", 1)),
            "auto_report_enabled": bool(
                getattr(self, "dino_auto_report_enabled", True)
            ),
            "auto_report_split": str(
                getattr(self, "dino_auto_report_split", "test") or "test"
            ),
            "auto_report_fallback_to_val": bool(
                getattr(self, "dino_auto_report_fallback_to_val", True)
            ),
            "auto_report_thresholds": str(
                getattr(self, "dino_auto_report_thresholds", "4,8,16") or "4,8,16"
            ),
            "auto_report_per_keypoint": bool(
                getattr(self, "dino_auto_report_per_keypoint", False)
            ),
            "auto_report_paper": bool(getattr(self, "dino_auto_report_paper", True)),
            "freeze_bn": getattr(self, "dino_freeze_bn", None),
        }

    # -------------------- DINO model selector (Basic tab)
    def _build_dino_model_selector(self) -> None:
        self.dino_model_groupbox = QtWidgets.QGroupBox("DINO Backbone", self)
        form = QtWidgets.QFormLayout(self.dino_model_groupbox)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        self.dino_model_combo = QtWidgets.QComboBox(self.dino_model_groupbox)
        configure_dino_model_combo(
            self.dino_model_combo, default_identifier=str(self.dino_model_name)
        )

        def _on_dino_model_changed(_=None) -> None:
            self.dino_model_name = str(
                self.dino_model_combo.currentData() or ""
            ).strip()
            self._update_summary_strip()

        self.dino_model_combo.currentIndexChanged.connect(_on_dino_model_changed)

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

    def _wrap_scroll_tab(
        self, parent: QtWidgets.QWidget, content: QtWidgets.QWidget
    ) -> QtWidgets.QScrollArea:
        scroll = QtWidgets.QScrollArea(parent)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(content)
        return scroll

    # -------------------- Tabbed DINO KPSEG Advanced Controls
    def _build_dino_hyperparams_groupbox(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("DINO KPSEG Configuration", self)
        root = QtWidgets.QVBoxLayout(box)
        root.setContentsMargins(8, 10, 8, 8)
        root.setSpacing(8)

        subtabs = QtWidgets.QTabWidget(box)
        subtabs.setDocumentMode(True)
        self.dino_advanced_tabs = subtabs

        subtabs.addTab(
            self._wrap_scroll_tab(subtabs, self._build_dino_head_loss_tab(subtabs)),
            "Head && Loss",
        )
        subtabs.addTab(
            self._wrap_scroll_tab(
                subtabs, self._build_dino_schedule_stopping_tab(subtabs)
            ),
            "Schedule && Stopping",
        )
        self.dino_augment_groupbox = self._build_dino_augment_groupbox()
        aug_tab = QtWidgets.QWidget(subtabs)
        aug_layout = QtWidgets.QVBoxLayout(aug_tab)
        aug_layout.setContentsMargins(6, 6, 6, 6)
        aug_layout.addWidget(self.dino_augment_groupbox)
        aug_layout.addStretch(1)
        subtabs.addTab(self._wrap_scroll_tab(subtabs, aug_tab), "Augmentations")
        subtabs.addTab(
            self._wrap_scroll_tab(subtabs, self._build_dino_eval_report_tab(subtabs)),
            "Evaluation",
        )
        subtabs.addTab(
            self._wrap_scroll_tab(subtabs, self._build_dino_runtime_tb_tab(subtabs)),
            "Runtime && TensorBoard",
        )

        root.addWidget(subtabs)

        self._update_dino_head_controls()
        self._update_dino_projector_enabled_state()
        self._update_dino_focal_controls()
        self._update_dino_radius_schedule_controls()
        self._update_dino_model_selection_controls()
        self._update_dino_resource_controls()
        self._update_dino_auto_report_controls()
        self._update_dino_augment_enabled_state()
        return box

    def _build_dino_head_loss_tab(self, parent: QtWidgets.QWidget) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        controls = create_dino_head_loss_controls(
            tab,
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

        # Head Architecture group
        head_box = QtWidgets.QGroupBox("Head Architecture", tab)
        head_form = QtWidgets.QFormLayout(head_box)
        head_form.setLabelAlignment(QtCore.Qt.AlignRight)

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

        hidden = controls.hidden_dim_spin
        self._bind_spin_int(hidden, "dino_hidden_dim")

        attn_heads = controls.attn_heads_spin
        self._bind_spin_int(attn_heads, "dino_attn_heads")
        self._dino_attn_heads_spin = attn_heads

        attn_layers = controls.attn_layers_spin
        self._bind_spin_int(attn_layers, "dino_attn_layers")
        self._dino_attn_layers_spin = attn_layers

        head_form.addRow("Head type", head_type)
        head_form.addRow("Head hidden dim", hidden)
        head_form.addRow("Relational heads", attn_heads)
        head_form.addRow("Relational layers", attn_layers)
        layout.addWidget(head_box)

        # Relational L/R Regularization
        lr_box = QtWidgets.QGroupBox("Left/Right Pair Regularization (Relational)", tab)
        lr_form = QtWidgets.QFormLayout(lr_box)
        lr_form.setLabelAlignment(QtCore.Qt.AlignRight)

        pair_w = QtWidgets.QDoubleSpinBox(lr_box)
        pair_w.setDecimals(6)
        pair_w.setRange(0.0, 10.0)
        pair_w.setSingleStep(0.01)
        pair_w.setValue(float(getattr(self, "dino_lr_pair_loss_weight", 0.0)))
        self._bind_spin_float(pair_w, "dino_lr_pair_loss_weight")
        self._dino_pair_loss_weight = pair_w

        pair_margin = QtWidgets.QDoubleSpinBox(lr_box)
        pair_margin.setDecimals(2)
        pair_margin.setRange(0.0, 256.0)
        pair_margin.setSingleStep(1.0)
        pair_margin.setValue(float(getattr(self, "dino_lr_pair_margin_px", 0.0)))
        self._bind_spin_float(pair_margin, "dino_lr_pair_margin_px")
        self._dino_pair_margin_px = pair_margin

        side_w = QtWidgets.QDoubleSpinBox(lr_box)
        side_w.setDecimals(6)
        side_w.setRange(0.0, 10.0)
        side_w.setSingleStep(0.01)
        side_w.setValue(float(getattr(self, "dino_lr_side_loss_weight", 0.0)))
        self._bind_spin_float(side_w, "dino_lr_side_loss_weight")
        self._dino_side_loss_weight = side_w

        side_margin = QtWidgets.QDoubleSpinBox(lr_box)
        side_margin.setDecimals(3)
        side_margin.setRange(0.0, 1.0)
        side_margin.setSingleStep(0.05)
        side_margin.setValue(float(getattr(self, "dino_lr_side_loss_margin", 0.0)))
        self._bind_spin_float(side_margin, "dino_lr_side_loss_margin")
        self._dino_side_loss_margin = side_margin

        lr_form.addRow("Pair loss weight", pair_w)
        lr_form.addRow("Pair margin (px)", pair_margin)
        lr_form.addRow("LR side loss weight", side_w)
        lr_form.addRow("LR side loss margin", side_margin)
        layout.addWidget(lr_box)

        # Multitask Losses
        mt_box = QtWidgets.QGroupBox("Multitask Auxiliary Losses", tab)
        mt_form = QtWidgets.QFormLayout(mt_box)
        mt_form.setLabelAlignment(QtCore.Qt.AlignRight)

        obj_w = controls.obj_loss_weight_spin
        self._bind_spin_float(obj_w, "dino_obj_loss_weight")
        box_w = controls.box_loss_weight_spin
        self._bind_spin_float(box_w, "dino_box_loss_weight")
        inst_w = controls.inst_loss_weight_spin
        self._bind_spin_float(inst_w, "dino_inst_loss_weight")
        multitask_aux_warmup = controls.multitask_aux_warmup_spin
        self._bind_spin_int(multitask_aux_warmup, "dino_multitask_aux_warmup_epochs")
        self._dino_multitask_controls = list(controls.multitask_controls)

        mt_form.addRow("Objectness weight", obj_w)
        mt_form.addRow("Box weight", box_w)
        mt_form.addRow("Instance-mask weight", inst_w)
        mt_form.addRow("Aux warmup (epochs)", multitask_aux_warmup)
        layout.addWidget(mt_box)

        # Mask Loss & Threshold
        mask_box = QtWidgets.QGroupBox("Mask Loss && Decision Threshold", tab)
        mask_form = QtWidgets.QFormLayout(mask_box)
        mask_form.setLabelAlignment(QtCore.Qt.AlignRight)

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

        mask_form.addRow("Mask threshold", thr)
        mask_form.addRow("Mask BCE type", bce_type)
        mask_form.addRow("Focal alpha", focal_alpha)
        mask_form.addRow("Focal gamma", focal_gamma)
        layout.addWidget(mask_box)
        layout.addStretch(1)
        return tab

    def _build_dino_schedule_stopping_tab(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        # Optimization & Radius Curriculum
        opt_box = QtWidgets.QGroupBox("Optimization && Target Radius", tab)
        opt_form = QtWidgets.QFormLayout(opt_box)
        opt_form.setLabelAlignment(QtCore.Qt.AlignRight)

        lr = QtWidgets.QDoubleSpinBox(opt_box)
        lr.setDecimals(6)
        lr.setRange(1e-6, 1.0)
        lr.setSingleStep(0.0005)
        lr.setValue(float(self.dino_lr))
        self._bind_spin_float(lr, "dino_lr")

        freeze_bn = QtWidgets.QComboBox(opt_box)
        freeze_bn.addItem("Auto (<64 images)", userData=None)
        freeze_bn.addItem("Enabled", userData=True)
        freeze_bn.addItem("Disabled", userData=False)
        freeze_bn_idx = freeze_bn.findData(getattr(self, "dino_freeze_bn", None))
        if freeze_bn_idx >= 0:
            freeze_bn.setCurrentIndex(freeze_bn_idx)
        freeze_bn.currentIndexChanged.connect(
            lambda _=None: setattr(self, "dino_freeze_bn", freeze_bn.currentData())
        )

        radius = QtWidgets.QDoubleSpinBox(opt_box)
        radius.setDecimals(2)
        radius.setRange(1.0, 64.0)
        radius.setSingleStep(0.5)
        radius.setValue(float(self.dino_radius_px))
        self._bind_spin_float(radius, "dino_radius_px")

        radius_schedule = QtWidgets.QComboBox(opt_box)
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

        radius_start = QtWidgets.QDoubleSpinBox(opt_box)
        radius_start.setDecimals(2)
        radius_start.setRange(1.0, 128.0)
        radius_start.setSingleStep(0.5)
        radius_start.setValue(
            float(getattr(self, "dino_radius_start_px", self.dino_radius_px))
        )
        self._bind_spin_float(radius_start, "dino_radius_start_px")

        radius_end = QtWidgets.QDoubleSpinBox(opt_box)
        radius_end.setDecimals(2)
        radius_end.setRange(1.0, 128.0)
        radius_end.setSingleStep(0.5)
        radius_end.setValue(
            float(getattr(self, "dino_radius_end_px", self.dino_radius_px))
        )
        self._bind_spin_float(radius_end, "dino_radius_end_px")
        self._dino_radius_controls = [radius_start, radius_end]

        coord_warmup = QtWidgets.QSpinBox(opt_box)
        coord_warmup.setRange(0, 1000)
        coord_warmup.setValue(int(getattr(self, "dino_coord_warmup_epochs", 0)))
        self._bind_spin_int(coord_warmup, "dino_coord_warmup_epochs")

        overfit_n = QtWidgets.QSpinBox(opt_box)
        overfit_n.setRange(0, 100000)
        overfit_n.setSingleStep(10)
        overfit_n.setValue(int(getattr(self, "dino_overfit_n", 0)))
        overfit_n.setToolTip(
            "Debug mode: use N training images and mirror into validation."
        )
        self._bind_spin_int(overfit_n, "dino_overfit_n")

        opt_form.addRow("Learning rate", lr)
        opt_form.addRow("Freeze BatchNorm stats", freeze_bn)
        opt_form.addRow("Circle radius (px)", radius)
        opt_form.addRow("Radius schedule", radius_schedule)
        opt_form.addRow("Radius start (px)", radius_start)
        opt_form.addRow("Radius end (px)", radius_end)
        opt_form.addRow("Coord warmup (epochs)", coord_warmup)
        opt_form.addRow("Overfit N (debug)", overfit_n)
        layout.addWidget(opt_box)

        # Model Selection & Early Stopping
        stop_box = QtWidgets.QGroupBox("Model Selection && Early Stopping", tab)
        stop_form = QtWidgets.QFormLayout(stop_box)
        stop_form.setLabelAlignment(QtCore.Qt.AlignRight)

        best_metric = QtWidgets.QComboBox(stop_box)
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

        early_stop_metric = QtWidgets.QComboBox(stop_box)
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

        pck_weights = QtWidgets.QLineEdit(stop_box)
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

        patience = QtWidgets.QSpinBox(stop_box)
        patience.setRange(0, 1000)
        patience.setValue(int(self.dino_patience))
        self._bind_spin_int(patience, "dino_patience")

        min_delta = QtWidgets.QDoubleSpinBox(stop_box)
        min_delta.setDecimals(6)
        min_delta.setRange(0.0, 1.0)
        min_delta.setSingleStep(0.0001)
        min_delta.setValue(float(self.dino_min_delta))
        self._bind_spin_float(min_delta, "dino_min_delta")

        min_epochs = QtWidgets.QSpinBox(stop_box)
        min_epochs.setRange(0, 1000)
        min_epochs.setValue(int(self.dino_min_epochs))
        self._bind_spin_int(min_epochs, "dino_min_epochs")

        stop_form.addRow("Best checkpoint metric", best_metric)
        stop_form.addRow("Early stop metric", early_stop_metric)
        stop_form.addRow("Weighted PCK weights", pck_weights)
        stop_form.addRow("Early stop patience (0=off)", patience)
        stop_form.addRow("Early stop min delta", min_delta)
        stop_form.addRow("Early stop min epochs", min_epochs)
        layout.addWidget(stop_box)
        layout.addStretch(1)
        return tab

    def _build_dino_eval_report_tab(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)

        box = QtWidgets.QGroupBox("Post-Training Evaluation && Paper Reports", tab)
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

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
        self._bind_checkbox(auto_report_per_kpt, "dino_auto_report_per_keypoint")

        auto_report_paper = QtWidgets.QCheckBox(
            "Generate paper artifacts (JSON/MD/CSV/LaTeX)", box
        )
        auto_report_paper.setChecked(
            bool(getattr(self, "dino_auto_report_paper", True))
        )
        self._bind_checkbox(auto_report_paper, "dino_auto_report_paper")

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

        form.addRow("", auto_report_enable)
        form.addRow("Auto-report split", auto_report_split)
        form.addRow("", auto_report_fallback)
        form.addRow("Auto-report PCK thresholds", auto_report_thresholds)
        form.addRow("", auto_report_per_kpt)
        form.addRow("", auto_report_paper)
        form.addRow("Auto-report output", auto_report_hint)

        layout.addWidget(box)
        layout.addStretch(1)
        return tab

    def _build_dino_runtime_tb_tab(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        # Runtime & Caching
        rt_box = QtWidgets.QGroupBox("Runtime && Feature Caching", tab)
        rt_form = QtWidgets.QFormLayout(rt_box)
        rt_form.setLabelAlignment(QtCore.Qt.AlignRight)

        auto_safe_mode = QtWidgets.QCheckBox(
            "Auto safe mode (recommended for GUI responsiveness)", rt_box
        )
        auto_safe_mode.setChecked(bool(getattr(self, "dino_auto_safe_mode", True)))

        def _on_auto_safe_mode_changed(_=None) -> None:
            setattr(self, "dino_auto_safe_mode", bool(auto_safe_mode.isChecked()))
            self._update_dino_resource_controls()

        auto_safe_mode.stateChanged.connect(_on_auto_safe_mode_changed)

        workers = QtWidgets.QSpinBox(rt_box)
        workers.setRange(0, 16)
        workers.setValue(int(getattr(self, "dino_workers", 0)))
        workers.setToolTip("DataLoader workers. 0 keeps loading in the main process.")
        self._bind_spin_int(workers, "dino_workers")

        max_cpu_threads = QtWidgets.QSpinBox(rt_box)
        max_cpu_threads.setRange(1, 64)
        max_cpu_threads.setValue(int(getattr(self, "dino_max_cpu_threads", 8)))
        max_cpu_threads.setToolTip(
            "Upper bound for torch CPU threads to keep the machine responsive."
        )
        self._bind_spin_int(max_cpu_threads, "dino_max_cpu_threads")

        max_interop_threads = QtWidgets.QSpinBox(rt_box)
        max_interop_threads.setRange(1, 16)
        max_interop_threads.setValue(int(getattr(self, "dino_max_interop_threads", 1)))
        self._bind_spin_int(max_interop_threads, "dino_max_interop_threads")
        self._dino_resource_controls = [workers, max_cpu_threads, max_interop_threads]

        cache = QtWidgets.QCheckBox("Cache frozen DINO features to disk", rt_box)
        cache.setChecked(bool(self.dino_cache_features))
        self._bind_checkbox(cache, "dino_cache_features")

        rt_form.addRow("", auto_safe_mode)
        rt_form.addRow("DataLoader workers", workers)
        rt_form.addRow("Max CPU threads", max_cpu_threads)
        rt_form.addRow("Max interop threads", max_interop_threads)
        rt_form.addRow("", cache)
        layout.addWidget(rt_box)

        # TensorBoard & Projector
        tb_box = QtWidgets.QGroupBox("TensorBoard && Embedding Projector", tab)
        tb_form = QtWidgets.QFormLayout(tb_box)
        tb_form.setLabelAlignment(QtCore.Qt.AlignRight)

        tb_graph = QtWidgets.QCheckBox("Log model graph to TensorBoard (slow)", tb_box)
        tb_graph.setChecked(bool(self.dino_tb_add_graph))
        self._bind_checkbox(tb_graph, "dino_tb_add_graph")

        tb_projector = QtWidgets.QCheckBox(
            "Write TensorBoard Projector embeddings (interactive)", tb_box
        )
        tb_projector.setChecked(
            bool(getattr(self, "dino_tb_projector", dino_defaults.TB_PROJECTOR))
        )

        def _on_projector_changed(_=None) -> None:
            setattr(self, "dino_tb_projector", bool(tb_projector.isChecked()))
            self._update_dino_projector_enabled_state()

        tb_projector.stateChanged.connect(_on_projector_changed)

        tb_projector_split = QtWidgets.QComboBox(tb_box)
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

        tb_max_images = QtWidgets.QSpinBox(tb_box)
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

        tb_max_patches = QtWidgets.QSpinBox(tb_box)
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

        tb_per_image_per_kpt = QtWidgets.QSpinBox(tb_box)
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

        tb_pos_thr = QtWidgets.QDoubleSpinBox(tb_box)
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

        tb_crop = QtWidgets.QSpinBox(tb_box)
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

        tb_border = QtWidgets.QSpinBox(tb_box)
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

        tb_add_negs = QtWidgets.QCheckBox("Also sample background patches", tb_box)
        tb_add_negs.setChecked(
            bool(
                getattr(
                    self,
                    "dino_tb_projector_add_negatives",
                    dino_defaults.TB_PROJECTOR_ADD_NEGATIVES,
                )
            )
        )
        self._bind_checkbox(tb_add_negs, "dino_tb_projector_add_negatives")

        tb_neg_thr = QtWidgets.QDoubleSpinBox(tb_box)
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

        tb_negs_per_img = QtWidgets.QSpinBox(tb_box)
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

        tb_form.addRow("", tb_graph)
        tb_form.addRow("", tb_projector)
        tb_form.addRow("Projector split", tb_projector_split)
        tb_form.addRow("Projector max images", tb_max_images)
        tb_form.addRow("Projector max patches", tb_max_patches)
        tb_form.addRow("Projector patches / image / kpt", tb_per_image_per_kpt)
        tb_form.addRow("Projector pos threshold", tb_pos_thr)
        tb_form.addRow("Projector crop (px)", tb_crop)
        tb_form.addRow("Projector border (px)", tb_border)
        tb_form.addRow("", tb_add_negs)
        tb_form.addRow("Projector neg threshold", tb_neg_thr)
        tb_form.addRow("Projector negatives / image", tb_negs_per_img)
        layout.addWidget(tb_box)
        layout.addStretch(1)
        return tab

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

    # -------------------- Dynamic enabled-state updates
    def _set_widgets_enabled(self, controls: Any, enabled: bool, label: str) -> None:
        if not controls:
            return
        for widget in controls:
            try:
                widget.setEnabled(enabled)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating %s control enabled state", label, exc_info=True
                )

    def _update_dino_model_selection_controls(self) -> None:
        best_combo = getattr(self, "_dino_best_metric_combo", None)
        stop_combo = getattr(self, "_dino_early_stop_metric_combo", None)
        weights_edit = getattr(self, "_dino_pck_weighted_weights_edit", None)
        if best_combo is None or stop_combo is None or weights_edit is None:
            return
        best_val = str(best_combo.currentData() or "")
        stop_val = str(stop_combo.currentData() or "")
        enabled = (best_val == "pck_weighted") or (stop_val == "pck_weighted")
        self._set_widgets_enabled([weights_edit], enabled, "DINO weighted-PCK")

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
        self._set_widgets_enabled(
            getattr(self, "_dino_projector_controls", None), enabled, "DINO projector"
        )

    def _update_dino_focal_controls(self) -> None:
        bce_type = str(
            getattr(self, "dino_bce_type", dino_defaults.BCE_TYPE)
            or dino_defaults.BCE_TYPE
        )
        controls = list(getattr(self, "_dino_focal_controls", None) or [])
        apply_dino_bce_control_state(bce_type=bce_type, focal_controls=controls)

    def _update_dino_radius_schedule_controls(self) -> None:
        schedule = (
            str(getattr(self, "dino_radius_schedule", "none") or "none").strip().lower()
        )
        self._set_widgets_enabled(
            getattr(self, "_dino_radius_controls", None),
            schedule != "none",
            "DINO radius schedule",
        )

    def _update_dino_resource_controls(self) -> None:
        auto_safe = bool(getattr(self, "dino_auto_safe_mode", True))
        self._set_widgets_enabled(
            getattr(self, "_dino_resource_controls", None),
            not auto_safe,
            "DINO resource",
        )

    def _update_dino_auto_report_controls(self) -> None:
        enabled = bool(getattr(self, "dino_auto_report_enabled", True))
        self._set_widgets_enabled(
            getattr(self, "_dino_auto_report_controls", None),
            enabled,
            "DINO auto-report",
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
            hint.setText(
                "Saved after training under run directory:\n"
                f"<run_dir>/reports/eval/{used_split}/\n"
                "- <split>_summary.json\n"
                "- <split>_paper_metrics.json/.md/.csv/.tex (if enabled)"
            )

    def _update_dino_augment_enabled_state(self) -> None:
        enabled = bool(getattr(self, "dino_augment_enabled", False))
        self._set_widgets_enabled(
            getattr(self, "_dino_augment_controls", None),
            enabled,
            "DINO augmentation",
        )


__all__ = ["TrainModelDinoPanelMixin"]
