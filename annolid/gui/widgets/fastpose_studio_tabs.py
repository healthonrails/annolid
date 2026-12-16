"""Tab-construction mixin for Annolid FastPose Studio.

Separated from ``fastpose_studio_dialog.py`` so UI layout construction and
workflow action handlers stay concise and maintainable without eager ML imports.
"""

from __future__ import annotations

from qtpy import QtWidgets

from annolid.gui.widgets.training_charts import TrainingCurvePlotWidget
from annolid.services.fastpose_studio import (
    FASTPOSE_PRESETS,
    detect_fastpose_hardware_summary,
)

__all__ = [
    "FastPoseStudioTabsMixin",
    "_scroll_wrap",
]


def _scroll_wrap(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setWidget(widget)
    return area


class FastPoseStudioTabsMixin:
    """Mixin building the header and four studio tabs for ``FastPoseStudioWidget``."""

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top Hardware & Schema Header
        header_box = QtWidgets.QGroupBox("Annolid FastPose v4 Studio")
        header_layout = QtWidgets.QVBoxLayout(header_box)
        header_layout.setSpacing(6)

        hw_row = QtWidgets.QHBoxLayout()
        hw = detect_fastpose_hardware_summary()
        self.hardware_label = QtWidgets.QLabel(hw.badge_text())
        self.hardware_label.setStyleSheet("font-weight: 600; color: #0f766e;")
        hw_row.addWidget(self.hardware_label, 1)

        self.open_workbench_btn = QtWidgets.QPushButton("Open Pose Workbench…")
        self.open_workbench_btn.setToolTip(
            "Open the Pose Estimation Workbench (Eval, Filter, Outliers, Kinematics, Label QC)"
        )
        self.open_workbench_btn.clicked.connect(
            lambda: self.openPoseWorkbenchRequested.emit("eval")
        )
        hw_row.addWidget(self.open_workbench_btn)
        header_layout.addLayout(hw_row)

        schema_row = QtWidgets.QHBoxLayout()
        schema_row.addWidget(QtWidgets.QLabel("Pose Schema (optional):"))
        self.pose_schema_edit = QtWidgets.QLineEdit()
        self.pose_schema_edit.setPlaceholderText(
            "Auto-discovered pose_schema.json / .yaml"
        )
        schema_btn = QtWidgets.QPushButton("Browse…")
        schema_btn.clicked.connect(
            lambda: self._browse_file(
                self.pose_schema_edit,
                "Select Pose Schema",
                "Pose Schema (*.json *.yaml *.yml);;All Files (*)",
            )
        )
        schema_row.addWidget(self.pose_schema_edit, 1)
        schema_row.addWidget(schema_btn)
        header_layout.addLayout(schema_row)
        root.addWidget(header_box)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(_scroll_wrap(self._build_train_tab()), "1. Train Model")
        self.tabs.addTab(
            _scroll_wrap(self._build_infer_tab()), "2. Inference && Tracking"
        )
        self.tabs.addTab(
            _scroll_wrap(self._build_process_tab()),
            "3. Export, Process && Benchmark",
        )
        self.tabs.addTab(
            _scroll_wrap(self._build_report_tab()), "4. Results && Reports"
        )
        root.addWidget(self.tabs, 1)

        # Shared Bottom Status + Progress + Cancel Bar
        status_row = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setVisible(False)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_active_job)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.progress_bar)
        status_row.addWidget(self.cancel_btn)
        root.addLayout(status_row)

    def _build_path_row(
        self,
        label: str,
        placeholder: str,
        *,
        allow_file: bool = True,
        allow_dir: bool = True,
        file_filter: str = "All Files (*)",
    ) -> tuple[QtWidgets.QHBoxLayout, QtWidgets.QLineEdit]:
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(label))
        edit = QtWidgets.QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        row.addWidget(edit, 1)
        if allow_file:
            btn_f = QtWidgets.QPushButton("File…")
            btn_f.clicked.connect(
                lambda: self._browse_file(edit, f"Select {label}", file_filter)
            )
            row.addWidget(btn_f)
        if allow_dir:
            btn_d = QtWidgets.QPushButton("Folder…")
            btn_d.clicked.connect(lambda: self._browse_dir(edit, f"Select {label}"))
            row.addWidget(btn_d)
        return row, edit

    # ------------------------------------------------------------------
    # Tab 1: Train Model
    # ------------------------------------------------------------------
    def _build_train_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        # Data source + inspect
        src_box = QtWidgets.QGroupBox("Training Data Source (Video-Direct or Dataset)")
        src_v = QtWidgets.QVBoxLayout(src_box)
        r_src, self.train_src_edit = self._build_path_row(
            "Data / Video:",
            "LabelMe folder, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON, or .mp4 with NDJSON/LabelMe",
            file_filter="Video or Pose Data (*.mp4 *.avi *.mov *.mkv *.json *.slp *.h5 *.csv);;All Files (*)",
        )
        self.inspect_src_btn = QtWidgets.QPushButton("Inspect Source")
        self.inspect_src_btn.clicked.connect(self._run_inspect_source)
        r_src.addWidget(self.inspect_src_btn)
        self.gen_demo_btn = QtWidgets.QPushButton("Generate Demo Dataset…")
        self.gen_demo_btn.setToolTip(
            "Create a ready-to-train synthetic mouse pose dataset + demo video clip in one click"
        )
        self.gen_demo_btn.clicked.connect(self._run_generate_demo_dataset)
        r_src.addWidget(self.gen_demo_btn)
        src_v.addLayout(r_src)

        r_out, self.train_out_edit = self._build_path_row(
            "Output Run Dir:",
            "Optional (default: auto-allocated run directory under shared runs root)",
            allow_file=False,
            allow_dir=True,
        )
        src_v.addLayout(r_out)

        self.train_source_info_label = QtWidgets.QLabel(
            "Select a pose dataset folder or annotated video (or click 'Generate Demo Dataset…') and click 'Inspect Source' to auto-detect mode, resolution, and orientation."
        )
        self.train_source_info_label.setWordWrap(True)
        self.train_source_info_label.setProperty("muted", True)
        src_v.addWidget(self.train_source_info_label)
        layout.addWidget(src_box)

        # Hardware preset + Model hyperparameters
        cfg_box = QtWidgets.QGroupBox("Model && Training Configuration")
        cfg_v = QtWidgets.QVBoxLayout(cfg_box)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Quick Preset:"))
        self.train_preset_combo = QtWidgets.QComboBox()
        self.train_preset_combo.addItem("Custom / Manual", "")
        for key, pdata in FASTPOSE_PRESETS.items():
            self.train_preset_combo.addItem(str(pdata["label"]), key)
        self.train_preset_combo.currentIndexChanged.connect(self._apply_train_preset)
        preset_row.addWidget(self.train_preset_combo, 1)
        cfg_v.addLayout(preset_row)

        self.train_preset_note_label = QtWidgets.QLabel("")
        self.train_preset_note_label.setWordWrap(True)
        self.train_preset_note_label.setStyleSheet("color: #0f766e; font-size: 11px;")
        cfg_v.addWidget(self.train_preset_note_label)

        grid = QtWidgets.QGridLayout()
        grid.addWidget(QtWidgets.QLabel("Backbone:"), 0, 0)
        self.train_backbone_combo = QtWidgets.QComboBox()
        for label, key in (
            ("HRNet-W18-Small-v2 (Multi/Panoptic Peak, 4.3M)", "hrnet_w18_small_v2"),
            ("ResNet-18 (Balanced Multi / Single Peak, 3.0–3.2M)", "resnet18"),
            ("ShuffleNetV2-x1.0 (Fastest CPU, 0.35–0.44M)", "shufflenet_v2"),
            ("MobileNetV3-Small (CLE+QAT 0.57 MB, 0.34M)", "mobilenet_v3_small"),
            ("HRNet-W32 (High-Capacity / Teacher, 29.3M)", "hrnet_w32"),
            ("RepRes (Offline Scratch Dense 3x3, 1.8M)", "repres"),
        ):
            self.train_backbone_combo.addItem(label, key)
        idx_r18 = self.train_backbone_combo.findData("resnet18")
        if idx_r18 >= 0:
            self.train_backbone_combo.setCurrentIndex(idx_r18)
        grid.addWidget(self.train_backbone_combo, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Variant:"), 0, 2)
        self.train_variant_combo = QtWidgets.QComboBox()
        for v in ("nano", "small", "base"):
            self.train_variant_combo.addItem(v, v)
        self.train_variant_combo.setCurrentText("small")
        grid.addWidget(self.train_variant_combo, 0, 3)

        grid.addWidget(QtWidgets.QLabel("Mode:"), 1, 0)
        self.train_mode_combo = QtWidgets.QComboBox()
        for label, key in (
            ("Auto-detect", "auto"),
            ("Single-Animal (v4 DARK+SimCC)", "single"),
            ("Multi-Animal (CenterPose v3/v4 O(1))", "multi"),
        ):
            self.train_mode_combo.addItem(label, key)
        grid.addWidget(self.train_mode_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Input Size:"), 1, 2)
        self.train_input_size_edit = QtWidgets.QLineEdit("auto")
        self.train_input_size_edit.setToolTip(
            "'auto' (aspect-preserving) or integer (e.g. 256) or HxW (e.g. 224x384)"
        )
        grid.addWidget(self.train_input_size_edit, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Epochs:"), 2, 0)
        self.train_epochs_spin = QtWidgets.QSpinBox()
        self.train_epochs_spin.setRange(1, 500)
        self.train_epochs_spin.setValue(35)
        grid.addWidget(self.train_epochs_spin, 2, 1)

        grid.addWidget(QtWidgets.QLabel("Batch Size:"), 2, 2)
        self.train_batch_spin = QtWidgets.QSpinBox()
        self.train_batch_spin.setRange(1, 128)
        self.train_batch_spin.setValue(16)
        grid.addWidget(self.train_batch_spin, 2, 3)

        grid.addWidget(QtWidgets.QLabel("Learning Rate:"), 3, 0)
        self.train_lr_spin = QtWidgets.QDoubleSpinBox()
        self.train_lr_spin.setDecimals(5)
        self.train_lr_spin.setRange(0.00001, 0.1)
        self.train_lr_spin.setSingleStep(0.0005)
        self.train_lr_spin.setValue(0.002)
        grid.addWidget(self.train_lr_spin, 3, 1)

        grid.addWidget(QtWidgets.QLabel("Device:"), 3, 2)
        self.train_device_combo = QtWidgets.QComboBox()
        for d in ("auto", "mps", "cuda", "cpu"):
            self.train_device_combo.addItem(d, d)
        grid.addWidget(self.train_device_combo, 3, 3)

        grid.addWidget(QtWidgets.QLabel("Val Split / Gap:"), 4, 0)
        split_row = QtWidgets.QHBoxLayout()
        self.train_val_frac_spin = QtWidgets.QDoubleSpinBox()
        self.train_val_frac_spin.setRange(0.05, 0.50)
        self.train_val_frac_spin.setSingleStep(0.05)
        self.train_val_frac_spin.setValue(0.20)
        self.train_gap_frac_spin = QtWidgets.QDoubleSpinBox()
        self.train_gap_frac_spin.setRange(0.0, 0.25)
        self.train_gap_frac_spin.setSingleStep(0.01)
        self.train_gap_frac_spin.setValue(0.05)
        self.train_gap_frac_spin.setToolTip(
            "Chronological gap fraction dropped between train and val splits to prevent leakage"
        )
        split_row.addWidget(self.train_val_frac_spin)
        split_row.addWidget(QtWidgets.QLabel("gap:"))
        split_row.addWidget(self.train_gap_frac_spin)
        grid.addLayout(split_row, 4, 1)

        grid.addWidget(QtWidgets.QLabel("Seed / Max Video Frames:"), 4, 2)
        seed_row = QtWidgets.QHBoxLayout()
        self.train_seed_spin = QtWidgets.QSpinBox()
        self.train_seed_spin.setRange(0, 99999)
        self.train_seed_spin.setValue(42)
        self.train_max_video_spin = QtWidgets.QSpinBox()
        self.train_max_video_spin.setRange(16, 5000)
        self.train_max_video_spin.setValue(400)
        seed_row.addWidget(self.train_seed_spin)
        seed_row.addWidget(self.train_max_video_spin)
        grid.addLayout(seed_row, 4, 3)
        cfg_v.addLayout(grid)

        checks_row1 = QtWidgets.QHBoxLayout()
        self.train_pretrained_cb = QtWidgets.QCheckBox("ImageNet Pretrained")
        self.train_pretrained_cb.setChecked(True)
        self.train_temporal_split_cb = QtWidgets.QCheckBox(
            "Strict Temporal Split (Leak-Free)"
        )
        self.train_temporal_split_cb.setChecked(True)
        self.train_auto_orient_cb = QtWidgets.QCheckBox("Auto-Orient Augmentation")
        self.train_auto_orient_cb.setChecked(True)
        self.train_sppf_cb = QtWidgets.QCheckBox("SPPF Global Context")
        self.train_sppf_cb.setChecked(True)
        for cb in (
            self.train_pretrained_cb,
            self.train_temporal_split_cb,
            self.train_auto_orient_cb,
            self.train_sppf_cb,
        ):
            checks_row1.addWidget(cb)
        checks_row1.addStretch(1)
        cfg_v.addLayout(checks_row1)

        checks_row2 = QtWidgets.QHBoxLayout()
        self.train_export_onnx_cb = QtWidgets.QCheckBox("Export Fused ONNX FP32")
        self.train_export_onnx_cb.setChecked(True)
        self.train_quantize_int8_cb = QtWidgets.QCheckBox("Auto Static QDQ INT8 (CPU)")
        self.train_quantize_int8_cb.setChecked(False)
        self.train_val_eval_cb = QtWidgets.QCheckBox("Run Post-Train Holdout Eval")
        self.train_val_eval_cb.setChecked(True)
        self.train_preprocess_combo = QtWidgets.QComboBox()
        self.train_preprocess_combo.addItem("Preprocess: Standard", "standard")
        self.train_preprocess_combo.addItem("Preprocess: CLAHE-Blend", "clahe_blend")
        self.train_preprocess_combo.addItem("Preprocess: CLAHE", "clahe")
        self.train_preprocess_combo.setToolTip(
            "Config-persisted local contrast preprocessing (guaranteed train/ONNX/INT8 parity)."
        )
        self.train_curled_aug_cb = QtWidgets.QCheckBox("Curled-Posture Aug")
        self.train_curled_aug_cb.setChecked(False)
        self.train_curled_aug_cb.setToolTip(
            "Opt-in chirality-preserving anisotropic scale jitter (0.18) + coat-contrast augmentation (0.35) "
            "to reduce curled-compact L/R swaps."
        )
        for cb in (
            self.train_export_onnx_cb,
            self.train_quantize_int8_cb,
            self.train_val_eval_cb,
            self.train_preprocess_combo,
            self.train_curled_aug_cb,
        ):
            checks_row2.addWidget(cb)
        checks_row2.addStretch(1)
        cfg_v.addLayout(checks_row2)

        checks_row3 = QtWidgets.QHBoxLayout()
        self.train_v4_repvgg_cb = QtWidgets.QCheckBox("v4 RepVGG + Adaptive EMA")
        self.train_v4_repvgg_cb.setChecked(True)
        self.train_v4_repvgg_cb.setToolTip(
            "3-branch TrueRepConv3x3 heads (fused into 1x 3x3 Conv at ONNX export) "
            "+ adaptive small-dataset EMA (+1.8 pp OKS@0.10 at N=200)."
        )
        self.train_compact_relu_cb = QtWidgets.QCheckBox("Compact ReLU Single-Animal")
        self.train_compact_relu_cb.setChecked(False)
        self.train_compact_relu_cb.setToolTip(
            "Lean v4 ReLU single-animal head + conflict-free heatmap/SimCC/chirality loss "
            "(+31.7 pp OFT-13KP OKS on R18 @ 165 FPS; 279–303 FPS on ShuffleNetV2)."
        )
        self.train_v3_scale_oks_cb = QtWidgets.QCheckBox("v3 Scale-OKS + HRNet s32")
        self.train_v3_scale_oks_cb.setChecked(False)
        self.train_v3_scale_oks_cb.setToolTip(
            "v3 multi-animal geometry & loss (kp_stride=4, kp_offset_max=1.55, predict_scale, "
            "anatomical centroid, Scale-OKS loss, plus HRNet-W18s s32 branch fusion)."
        )
        self.train_polinv_cb = QtWidgets.QCheckBox("Polarity-Inv + IR Washout")
        self.train_polinv_cb.setChecked(False)
        self.train_polinv_cb.setToolTip(
            "Zero-inference-cost training-time figure-ground polarity inversion + IR washout "
            "for cross-coat white-mouse rescue (+41.5 pp TD / +27.7 pp single-stage zero-shot)."
        )
        for cb in (
            self.train_v4_repvgg_cb,
            self.train_compact_relu_cb,
            self.train_v3_scale_oks_cb,
            self.train_polinv_cb,
        ):
            checks_row3.addWidget(cb)
        checks_row3.addStretch(1)
        cfg_v.addLayout(checks_row3)
        layout.addWidget(cfg_box)
        layout.addWidget(self._build_train_transfer_distill_box())

        # Action Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self.train_start_btn = QtWidgets.QPushButton("Start FastPose Training")
        self.train_start_btn.setStyleSheet(
            "background-color: #0d9488; color: white; font-weight: 700; padding: 6px 14px;"
        )
        self.train_start_btn.clicked.connect(self._run_training)
        self.train_use_in_infer_btn = QtWidgets.QPushButton("Use Model in Inference →")
        self.train_use_in_infer_btn.setEnabled(False)
        self.train_use_in_infer_btn.clicked.connect(lambda: self.select_tab("infer"))
        self.train_goto_report_btn = QtWidgets.QPushButton("Generate Report →")
        self.train_goto_report_btn.setEnabled(False)
        self.train_goto_report_btn.clicked.connect(lambda: self.select_tab("report"))
        self.train_open_dir_btn = QtWidgets.QPushButton("Open Run Folder")
        self.train_open_dir_btn.setEnabled(False)
        self.train_open_dir_btn.clicked.connect(
            lambda: self._open_local_path(
                self._last_train_outcome.output_dir
                if self._last_train_outcome is not None
                else ""
            )
        )
        btn_row.addWidget(self.train_start_btn)
        btn_row.addWidget(self.train_use_in_infer_btn)
        btn_row.addWidget(self.train_goto_report_btn)
        btn_row.addWidget(self.train_open_dir_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        # Live Charts + Log
        charts_row = QtWidgets.QHBoxLayout()
        self.loss_chart = TrainingCurvePlotWidget(
            title="Live Loss Curves (Train / Val)",
            empty_text="Start training to watch live loss curves.",
        )
        self.loss_chart.setMinimumHeight(165)
        self.rmse_chart = TrainingCurvePlotWidget(
            title="Validation RMSE (px)",
            empty_text="Validation RMSE updates at each eval epoch.",
        )
        self.rmse_chart.setMinimumHeight(165)
        charts_row.addWidget(self.loss_chart, 1)
        charts_row.addWidget(self.rmse_chart, 1)
        layout.addLayout(charts_row)

        self.train_log = QtWidgets.QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setMaximumHeight(130)
        self.train_log.setPlaceholderText(
            "Training metrics & artifact paths appear here…"
        )
        layout.addWidget(self.train_log)
        return page

    def _build_train_transfer_distill_box(self) -> QtWidgets.QGroupBox:
        """Build truly collapsible Few-Shot Replay & Teacher Distillation panel for Tab 1."""
        box = QtWidgets.QGroupBox(
            "Transfer Learning, Memory Replay && Distillation (Optional)"
        )
        box.setCheckable(True)
        box.setChecked(False)
        outer = QtWidgets.QVBoxLayout(box)
        outer.setContentsMargins(6, 4, 6, 4)

        content = QtWidgets.QWidget(box)
        v = QtWidgets.QVBoxLayout(content)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(6)

        r_init, self.train_init_weights_edit = self._build_path_row(
            "Init Weights (.pt):",
            "Optional panoptic / pretrained FastPose .pt checkpoint for 5–50 frame transfer",
            allow_dir=False,
            file_filter="FastPose Checkpoints (*.pt);;All Files (*)",
        )
        v.addLayout(r_init)

        init_opts = QtWidgets.QHBoxLayout()
        init_opts.addWidget(QtWidgets.QLabel("Init Mode:"))
        self.train_init_mode_combo = QtWidgets.QComboBox()
        self.train_init_mode_combo.addItem("Fine-tune (Encoder+FPN+Head)", "finetune")
        self.train_init_mode_combo.addItem("Transfer (Encoder+FPN Only)", "transfer")
        self.train_memory_replay_cb = QtWidgets.QCheckBox(
            "Memory Replay (Zero-Forgetting)"
        )
        self.train_memory_replay_cb.setToolTip(
            "Freeze panoptic teacher to replay undefined superset keypoints (0.0/23 forgetting)."
        )
        self.train_replay_thr_spin = QtWidgets.QDoubleSpinBox()
        self.train_replay_thr_spin.setRange(0.10, 0.99)
        self.train_replay_thr_spin.setSingleStep(0.05)
        self.train_replay_thr_spin.setValue(0.65)
        self.train_replay_thr_spin.setPrefix("thr: ")
        self.train_balanced_groups_cb = QtWidgets.QCheckBox("Balanced Source Groups")
        for w in (
            self.train_init_mode_combo,
            self.train_memory_replay_cb,
            self.train_replay_thr_spin,
            self.train_balanced_groups_cb,
        ):
            init_opts.addWidget(w)
        init_opts.addStretch(1)
        v.addLayout(init_opts)

        r_tea, self.train_teacher_weights_edit = self._build_path_row(
            "Distillation Teacher (.pt):",
            "Optional frozen FastPose .pt teacher for Born-Again Self-KD / ShuffleNet KD",
            allow_dir=False,
            file_filter="FastPose Checkpoints (*.pt);;All Files (*)",
        )
        v.addLayout(r_tea)

        kd_opts = QtWidgets.QHBoxLayout()
        kd_opts.addWidget(QtWidgets.QLabel("KD / CWD Weight:"))
        self.train_distill_weight_spin = QtWidgets.QDoubleSpinBox()
        self.train_distill_weight_spin.setRange(0.0, 5.0)
        self.train_distill_weight_spin.setSingleStep(0.1)
        self.train_distill_weight_spin.setValue(0.50)
        self.train_distill_cwd_spin = QtWidgets.QDoubleSpinBox()
        self.train_distill_cwd_spin.setRange(0.0, 5.0)
        self.train_distill_cwd_spin.setSingleStep(0.1)
        self.train_distill_cwd_spin.setValue(0.50)
        self.train_distill_tta_cb = QtWidgets.QCheckBox("UDP Flip-TTA Teacher")
        self.train_distill_tta_cb.setChecked(True)
        for w in (
            self.train_distill_weight_spin,
            self.train_distill_cwd_spin,
            self.train_distill_tta_cb,
        ):
            kd_opts.addWidget(w)
        kd_opts.addStretch(1)
        v.addLayout(kd_opts)

        content.setVisible(False)
        box.toggled.connect(content.setVisible)
        outer.addWidget(content)
        self.train_transfer_content = content
        self.train_transfer_box = box
        return box

    # ------------------------------------------------------------------
    # Tab 2: Inference & Tracking
    # ------------------------------------------------------------------
    def _build_infer_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        model_box = QtWidgets.QGroupBox("FastPose Model Selection")
        mv = QtWidgets.QVBoxLayout(model_box)

        disc_row = QtWidgets.QHBoxLayout()
        disc_row.addWidget(QtWidgets.QLabel("Discovered Runs:"))
        self.infer_discovered_combo = QtWidgets.QComboBox()
        self.infer_discovered_combo.currentIndexChanged.connect(
            self._on_discovered_model_selected
        )
        self.infer_refresh_btn = QtWidgets.QPushButton("Refresh")
        self.infer_refresh_btn.clicked.connect(self.refresh_discovered_models)
        disc_row.addWidget(self.infer_discovered_combo, 1)
        disc_row.addWidget(self.infer_refresh_btn)
        mv.addLayout(disc_row)

        r_w, self.infer_weights_edit = self._build_path_row(
            "Weights (.pt/.onnx):",
            "Path to best.pt, best.onnx, or best_int8.onnx",
            allow_dir=False,
            file_filter="FastPose Models (*.pt *.onnx);;All Files (*)",
        )
        self.infer_weights_edit.textChanged.connect(self._update_infer_model_info)
        mv.addLayout(r_w)

        self.infer_model_info_label = QtWidgets.QLabel(
            "Select a trained .pt or .onnx FastPose checkpoint."
        )
        self.infer_model_info_label.setWordWrap(True)
        self.infer_model_info_label.setProperty("muted", True)
        mv.addWidget(self.infer_model_info_label)
        layout.addWidget(model_box)

        io_box = QtWidgets.QGroupBox("Input && Output Targets")
        iov = QtWidgets.QVBoxLayout(io_box)
        r_in, self.infer_input_edit = self._build_path_row(
            "Input Video / Folder:",
            "Video (.mp4/.avi/.mov), folder of images, or single image",
            file_filter="Videos & Images (*.mp4 *.avi *.mov *.mkv *.png *.jpg *.jpeg);;All Files (*)",
        )
        r_out, self.infer_out_edit = self._build_path_row(
            "Output Directory:",
            "Output directory for LabelMe JSONs, NDJSON, tracking CSV, and videos",
            allow_file=False,
            allow_dir=True,
        )
        r_gt, self.infer_gt_edit = self._build_path_row(
            "Optional GT for Eval:",
            "Optional Ground Truth pose path to auto-score predictions",
        )
        iov.addLayout(r_in)
        iov.addLayout(r_out)
        iov.addLayout(r_gt)
        layout.addWidget(io_box)

        rt_box = QtWidgets.QGroupBox("Runtime, Tracking && Downstream Outputs")
        rtv = QtWidgets.QVBoxLayout(rt_box)
        grid = QtWidgets.QGridLayout()

        grid.addWidget(QtWidgets.QLabel("Backend:"), 0, 0)
        self.infer_backend_combo = QtWidgets.QComboBox()
        for label, key in (
            ("Auto (recommended)", "auto"),
            ("ONNX Runtime", "onnx"),
            ("PyTorch Fused", "torch"),
        ):
            self.infer_backend_combo.addItem(label, key)
        grid.addWidget(self.infer_backend_combo, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Device:"), 0, 2)
        self.infer_device_combo = QtWidgets.QComboBox()
        for d in ("auto", "cpu", "mps", "cuda"):
            self.infer_device_combo.addItem(d, d)
        grid.addWidget(self.infer_device_combo, 0, 3)

        grid.addWidget(QtWidgets.QLabel("ONNX Provider:"), 1, 0)
        self.infer_provider_combo = QtWidgets.QComboBox()
        for label, key in (
            ("Auto", "auto"),
            ("CPU (P-core pinned)", "cpu"),
            ("Apple CoreML", "coreml"),
            ("CUDA", "cuda"),
        ):
            self.infer_provider_combo.addItem(label, key)
        grid.addWidget(self.infer_provider_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Batch Size / Max Frames:"), 1, 2)
        bm_row = QtWidgets.QHBoxLayout()
        self.infer_batch_spin = QtWidgets.QSpinBox()
        self.infer_batch_spin.setRange(1, 128)
        self.infer_batch_spin.setValue(8)
        self.infer_max_frames_spin = QtWidgets.QSpinBox()
        self.infer_max_frames_spin.setRange(0, 1000000)
        self.infer_max_frames_spin.setValue(0)
        self.infer_max_frames_spin.setSpecialValueText("All frames")
        bm_row.addWidget(self.infer_batch_spin)
        bm_row.addWidget(self.infer_max_frames_spin)
        grid.addLayout(bm_row, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Score Threshold:"), 2, 0)
        self.infer_score_spin = QtWidgets.QDoubleSpinBox()
        self.infer_score_spin.setRange(0.0, 1.0)
        self.infer_score_spin.setSingleStep(0.05)
        self.infer_score_spin.setValue(0.25)
        grid.addWidget(self.infer_score_spin, 2, 1)

        grid.addWidget(QtWidgets.QLabel("Center Threshold (Multi):"), 2, 2)
        self.infer_center_spin = QtWidgets.QDoubleSpinBox()
        self.infer_center_spin.setRange(0.0, 1.0)
        self.infer_center_spin.setSingleStep(0.05)
        self.infer_center_spin.setValue(0.35)
        grid.addWidget(self.infer_center_spin, 2, 3)

        grid.addWidget(QtWidgets.QLabel("Pose Rescore α (v4):"), 3, 0)
        self.infer_rescore_alpha_spin = QtWidgets.QDoubleSpinBox()
        self.infer_rescore_alpha_spin.setRange(0.0, 1.0)
        self.infer_rescore_alpha_spin.setSingleStep(0.05)
        self.infer_rescore_alpha_spin.setValue(0.25)
        self.infer_rescore_alpha_spin.setToolTip(
            "v4 pose-quality confidence rescoring exponent (+3.2–4.8 pp COCO OKS with zero retraining; 0 disables)."
        )
        grid.addWidget(self.infer_rescore_alpha_spin, 3, 1)

        grid.addWidget(QtWidgets.QLabel("ORT CPU Threads:"), 3, 2)
        self.infer_ort_threads_spin = QtWidgets.QSpinBox()
        self.infer_ort_threads_spin.setRange(0, 64)
        self.infer_ort_threads_spin.setValue(0)
        self.infer_ort_threads_spin.setSpecialValueText("Auto (P-cores)")
        self.infer_ort_threads_spin.setToolTip(
            "Pin ONNX Runtime CPU intra-op threads (0 = auto P-core count; avoids 8T hybrid-core jitter)."
        )
        grid.addWidget(self.infer_ort_threads_spin, 3, 3)
        rtv.addLayout(grid)

        c1 = QtWidgets.QHBoxLayout()
        self.infer_flip_tta_cb = QtWidgets.QCheckBox("Flip-TTA")
        self.infer_temporal_cb = QtWidgets.QCheckBox(
            "Hungarian Linking + One-Euro Smooth"
        )
        self.infer_temporal_cb.setChecked(True)
        self.infer_conf_weighted_cb = QtWidgets.QCheckBox("Confidence-Weighted OE")
        self.infer_conf_weighted_cb.setChecked(True)
        self.infer_viterbi_cb = QtWidgets.QCheckBox("Viterbi Heading (Solitary Only)")
        self.infer_viterbi_cb.setChecked(False)
        self.infer_viterbi_cb.setToolTip(
            "Global 2-state Viterbi heading smoothing helps solitary exploratory locomotion (OFT), "
            "but leave OFF for social interactions with backward retreats."
        )
        self.infer_reid_cb = QtWidgets.QCheckBox("Mask-Free Appearance Re-ID")
        self.infer_reid_cb.setChecked(False)
        self.infer_reid_cb.setToolTip(
            "Voronoi skeleton-corridor appearance Re-ID (<0.9 ms/frame CPU) with automatic Fisher "
            "between-vs-within SNR gating (safe fallback on visually identical animals)."
        )
        self.infer_max_animals_spin = QtWidgets.QSpinBox()
        self.infer_max_animals_spin.setRange(0, 64)
        self.infer_max_animals_spin.setValue(0)
        self.infer_max_animals_spin.setSpecialValueText("Auto animals")
        self.infer_max_animals_spin.setToolTip(
            "Optional expected animal count for Re-ID slot reuse (0 = automatic)."
        )
        for cb in (
            self.infer_flip_tta_cb,
            self.infer_temporal_cb,
            self.infer_conf_weighted_cb,
            self.infer_viterbi_cb,
        ):
            c1.addWidget(cb)
        c1.addStretch(1)
        rtv.addLayout(c1)

        c1b = QtWidgets.QHBoxLayout()
        c1b.addWidget(self.infer_reid_cb)
        c1b.addWidget(QtWidgets.QLabel("Max Animals:"))
        c1b.addWidget(self.infer_max_animals_spin)
        c1b.addStretch(1)
        rtv.addLayout(c1b)

        c2 = QtWidgets.QHBoxLayout()
        self.infer_ndjson_cb = QtWidgets.QCheckBox("Write Streaming NDJSON")
        self.infer_ndjson_cb.setChecked(True)
        self.infer_csv_cb = QtWidgets.QCheckBox("Write Tracking CSV")
        self.infer_csv_cb.setChecked(True)
        self.infer_render_vid_cb = QtWidgets.QCheckBox("Render Labeled Video (.mp4)")
        self.infer_render_vid_cb.setChecked(False)
        self.infer_kinematics_cb = QtWidgets.QCheckBox("Compute Kinematics Bundle")
        self.infer_kinematics_cb.setChecked(False)
        for cb in (
            self.infer_ndjson_cb,
            self.infer_csv_cb,
            self.infer_render_vid_cb,
            self.infer_kinematics_cb,
        ):
            c2.addWidget(cb)
        c2.addStretch(1)
        rtv.addLayout(c2)
        layout.addWidget(rt_box)

        act_row = QtWidgets.QHBoxLayout()
        self.infer_run_btn = QtWidgets.QPushButton("Run FastPose Inference")
        self.infer_run_btn.setStyleSheet(
            "background-color: #0d9488; color: white; font-weight: 700; padding: 6px 14px;"
        )
        self.infer_run_btn.clicked.connect(self._run_inference)
        self.infer_load_canvas_btn = QtWidgets.QPushButton("Load Predictions in Canvas")
        self.infer_load_canvas_btn.setEnabled(False)
        self.infer_load_canvas_btn.clicked.connect(self._open_last_infer_in_canvas)
        self.infer_open_report_btn = QtWidgets.QPushButton("Build Results Report →")
        self.infer_open_report_btn.setEnabled(False)
        self.infer_open_report_btn.clicked.connect(lambda: self.select_tab("report"))
        self.infer_open_dir_btn = QtWidgets.QPushButton("Open Output Folder")
        self.infer_open_dir_btn.setEnabled(False)
        self.infer_open_dir_btn.clicked.connect(
            lambda: self._open_local_path(
                self._last_infer_outcome.output_dir
                if self._last_infer_outcome is not None
                else ""
            )
        )
        act_row.addWidget(self.infer_run_btn)
        act_row.addWidget(self.infer_load_canvas_btn)
        act_row.addWidget(self.infer_open_report_btn)
        act_row.addWidget(self.infer_open_dir_btn)
        act_row.addStretch(1)
        layout.addLayout(act_row)

        self.infer_log = QtWidgets.QPlainTextEdit()
        self.infer_log.setReadOnly(True)
        self.infer_log.setMinimumHeight(140)
        self.infer_log.setPlaceholderText(
            "Inference throughput & output artifacts appear here…"
        )
        layout.addWidget(self.infer_log)
        return page

    # ------------------------------------------------------------------
    # Tab 3: Export, Process & Benchmark
    # ------------------------------------------------------------------
    def _build_process_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        # A. Export & Quantize
        exp_box = QtWidgets.QGroupBox("A. Export Fused ONNX FP32 && Static QDQ INT8")
        ev = QtWidgets.QVBoxLayout(exp_box)
        r_ec, self.exp_ckpt_edit = self._build_path_row(
            "Checkpoint (.pt/.onnx):",
            "Trained FastPose .pt or .onnx model",
            allow_dir=False,
            file_filter="FastPose Models (*.pt *.onnx);;All Files (*)",
        )
        r_cal, self.exp_calib_edit = self._build_path_row(
            "Calibration / QAT Data:",
            "Optional video/images for PTQ calibration, or labeled pose dataset dir for CLE + STE QAT",
        )
        ev.addLayout(r_ec)
        ev.addLayout(r_cal)

        exp_opts_row1 = QtWidgets.QHBoxLayout()
        self.exp_int8_cb = QtWidgets.QCheckBox("Quantize Static QDQ INT8")
        self.exp_int8_cb.setChecked(True)
        self.exp_quant_mode_combo = QtWidgets.QComboBox()
        self.exp_quant_mode_combo.addItem("Mode: A8W8 Static PTQ", "ptq_a8w8")
        self.exp_quant_mode_combo.addItem("Mode: A16W8 (Sensitive Ops)", "ptq_a16w8")
        self.exp_quant_mode_combo.addItem("Mode: Analytical CLE + PTQ A8W8", "cle_ptq")
        self.exp_quant_mode_combo.addItem(
            "Mode: CLE + STE QAT A8W8 (12 ep, Leaf-Head MV3 Rescue)", "cle_qat"
        )
        self.exp_quant_mode_combo.setToolTip(
            "Leaf-head-protected CLE + STE QAT rescues MobileNetV3-Small A8W8 to 0.57 MB @ 271–306 FPS CPU "
            "(73.6% MARS PCK; requires .pt checkpoint and a labeled dataset directory in Calibration/QAT Data)."
        )
        self.exp_qat_epochs_spin = QtWidgets.QSpinBox()
        self.exp_qat_epochs_spin.setRange(1, 50)
        self.exp_qat_epochs_spin.setValue(12)
        self.exp_qat_epochs_spin.setPrefix("QAT ep: ")
        self.exp_qat_epochs_spin.setToolTip(
            "CLE + STE QAT fine-tuning epochs (enabled when CLE + STE QAT mode is selected; paper default: 12)."
        )
        self.exp_calib_method_combo = QtWidgets.QComboBox()
        self.exp_calib_method_combo.addItem("Calib: MinMax", "minmax")
        self.exp_calib_method_combo.addItem("Calib: Percentile 99.9", "percentile")
        self.exp_calib_method_combo.addItem("Calib: Entropy", "entropy")
        for w in (
            self.exp_int8_cb,
            self.exp_quant_mode_combo,
            self.exp_qat_epochs_spin,
            self.exp_calib_method_combo,
        ):
            exp_opts_row1.addWidget(w)
        exp_opts_row1.addStretch(1)
        ev.addLayout(exp_opts_row1)

        exp_opts_row2 = QtWidgets.QHBoxLayout()
        self.exp_excl_cb = QtWidgets.QCheckBox("Exclude HardSwish / Head Ops")
        self.exp_excl_cb.setChecked(False)
        self.exp_speed_cb = QtWidgets.QCheckBox("Run CPU Speed Probe")
        self.exp_speed_cb.setChecked(True)
        self.exp_run_btn = QtWidgets.QPushButton("Export && Quantize")
        self.exp_run_btn.clicked.connect(self._run_export_quantize)
        exp_opts_row2.addWidget(self.exp_excl_cb)
        exp_opts_row2.addWidget(self.exp_speed_cb)
        exp_opts_row2.addStretch(1)
        exp_opts_row2.addWidget(self.exp_run_btn)
        ev.addLayout(exp_opts_row2)

        self.exp_quant_mode_combo.currentIndexChanged.connect(
            self._sync_export_quant_controls
        )
        self.exp_int8_cb.stateChanged.connect(
            lambda _s: self._sync_export_quant_controls()
        )
        self._sync_export_quant_controls()
        layout.addWidget(exp_box)

        # B. Post-Process Existing Pose Outputs
        proc_box = QtWidgets.QGroupBox(
            "B. Post-Process Pose Predictions (Track, Smooth, Clean && Render)"
        )
        pv = QtWidgets.QVBoxLayout(proc_box)
        r_ps, self.proc_src_edit = self._build_path_row(
            "Pose Source:", "LabelMe folder, SLEAP .slp/.h5, or DLC CSV/H5"
        )
        r_po, self.proc_out_edit = self._build_path_row(
            "Output Folder:",
            "Directory for cleaned/smoothed pose outputs",
            allow_file=False,
            allow_dir=True,
        )
        r_pv, self.proc_vid_edit = self._build_path_row(
            "Optional Video (Render):",
            "Source video for optional skeleton overlay rendering",
            allow_dir=False,
            file_filter="Video (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        pv.addLayout(r_ps)
        pv.addLayout(r_po)
        pv.addLayout(r_pv)

        pgrid = QtWidgets.QGridLayout()
        pgrid.addWidget(QtWidgets.QLabel("Pipeline Mode:"), 0, 0)
        self.proc_mode_combo = QtWidgets.QComboBox()
        self.proc_mode_combo.addItem(
            "Temporal Tracker + Confidence-Weighted One-Euro", "temporal"
        )
        self.proc_mode_combo.addItem(
            "Offline Filter (Savitzky-Golay / Median + Gap Interp)", "filter"
        )
        pgrid.addWidget(self.proc_mode_combo, 0, 1)

        pgrid.addWidget(QtWidgets.QLabel("Video FPS:"), 0, 2)
        self.proc_fps_spin = QtWidgets.QDoubleSpinBox()
        self.proc_fps_spin.setRange(1.0, 500.0)
        self.proc_fps_spin.setValue(30.0)
        pgrid.addWidget(self.proc_fps_spin, 0, 3)

        self.proc_conf_oe_cb = QtWidgets.QCheckBox("Confidence-Weighted OE")
        self.proc_conf_oe_cb.setChecked(True)
        self.proc_viterbi_cb = QtWidgets.QCheckBox("Viterbi Heading (Solitary Only)")
        self.proc_render_cb = QtWidgets.QCheckBox("Render Labeled Video")
        self.proc_kin_cb = QtWidgets.QCheckBox("Compute Kinematics")
        pgrid.addWidget(self.proc_conf_oe_cb, 1, 0)
        pgrid.addWidget(self.proc_viterbi_cb, 1, 1)
        pgrid.addWidget(self.proc_render_cb, 1, 2)
        pgrid.addWidget(self.proc_kin_cb, 1, 3)
        pv.addLayout(pgrid)

        pbtn_row = QtWidgets.QHBoxLayout()
        self.proc_run_btn = QtWidgets.QPushButton("Run Post-Processing")
        self.proc_run_btn.clicked.connect(self._run_postprocess)
        pbtn_row.addStretch(1)
        pbtn_row.addWidget(self.proc_run_btn)
        pv.addLayout(pbtn_row)
        layout.addWidget(proc_box)

        # C. Head-to-Head Model Benchmark
        bench_box = QtWidgets.QGroupBox(
            "C. Head-to-Head Model Benchmark (FastPose vs. SLEAP)"
        )
        bv = QtWidgets.QVBoxLayout(bench_box)
        bgrid = QtWidgets.QGridLayout()
        bgrid.addWidget(QtWidgets.QLabel("Benchmark Mode:"), 0, 0)
        self.bench_mode_combo = QtWidgets.QComboBox()
        self.bench_mode_combo.addItem(
            "Synthetic Benchmark (Fast Smoke/Suite)", "synthetic"
        )
        self.bench_mode_combo.addItem("Real Video Temporal Split Benchmark", "video")
        bgrid.addWidget(self.bench_mode_combo, 0, 1)

        bgrid.addWidget(QtWidgets.QLabel("Synthetic Preset:"), 0, 2)
        self.bench_preset_combo = QtWidgets.QComboBox()
        for p in ("single_mouse", "multi_mouse", "all"):
            self.bench_preset_combo.addItem(p, p)
        bgrid.addWidget(self.bench_preset_combo, 0, 3)

        bgrid.addWidget(QtWidgets.QLabel("Frames / Epochs:"), 1, 0)
        fe_row = QtWidgets.QHBoxLayout()
        self.bench_frames_spin = QtWidgets.QSpinBox()
        self.bench_frames_spin.setRange(12, 1000)
        self.bench_frames_spin.setValue(32)
        self.bench_epochs_spin = QtWidgets.QSpinBox()
        self.bench_epochs_spin.setRange(1, 200)
        self.bench_epochs_spin.setValue(5)
        fe_row.addWidget(self.bench_frames_spin)
        fe_row.addWidget(self.bench_epochs_spin)
        bgrid.addLayout(fe_row, 1, 1)

        bgrid.addWidget(QtWidgets.QLabel("Input Size / Device:"), 1, 2)
        sd_row = QtWidgets.QHBoxLayout()
        self.bench_size_edit = QtWidgets.QLineEdit("160x160")
        self.bench_device_combo = QtWidgets.QComboBox()
        for d in ("auto", "cpu", "mps", "cuda"):
            self.bench_device_combo.addItem(d, d)
        sd_row.addWidget(self.bench_size_edit)
        sd_row.addWidget(self.bench_device_combo)
        bgrid.addLayout(sd_row, 1, 3)
        bv.addLayout(bgrid)

        r_bv, self.bench_vid_edit = self._build_path_row(
            "Video (Real Mode):",
            "Annotated .mp4 video (used when mode = Real Video)",
            allow_dir=False,
            file_filter="Video (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        r_bo, self.bench_out_edit = self._build_path_row(
            "Benchmark Output Dir:",
            "Directory for benchmark_report.{json,csv,md}",
            allow_file=False,
            allow_dir=True,
        )
        bv.addLayout(r_bv)
        bv.addLayout(r_bo)

        bbtn_row = QtWidgets.QHBoxLayout()
        self.bench_run_btn = QtWidgets.QPushButton("Run Benchmark")
        self.bench_run_btn.clicked.connect(self._run_benchmark)
        bbtn_row.addStretch(1)
        bbtn_row.addWidget(self.bench_run_btn)
        bv.addLayout(bbtn_row)

        self.bench_table = QtWidgets.QTableWidget(0, 9)
        self.bench_table.setHorizontalHeaderLabels(
            [
                "Model",
                "Backend",
                "Params",
                "Size (MB)",
                "Train (s)",
                "FPS (b1/b8)",
                "RMSE",
                "OKS mAP",
                "AP50",
            ]
        )
        self.bench_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.bench_table.horizontalHeader().setStretchLastSection(True)
        self.bench_table.setMinimumHeight(130)
        bv.addWidget(self.bench_table)
        layout.addWidget(bench_box)

        self.process_log = QtWidgets.QPlainTextEdit()
        self.process_log.setReadOnly(True)
        self.process_log.setMaximumHeight(110)
        self.process_log.setPlaceholderText(
            "Export, quantization, processing, and benchmark logs…"
        )
        layout.addWidget(self.process_log)
        return page

    # ------------------------------------------------------------------
    # Tab 4: Results & Reports
    # ------------------------------------------------------------------
    def _build_report_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        in_box = QtWidgets.QGroupBox("Unified Results Report Inputs")
        iv = QtWidgets.QVBoxLayout(in_box)

        title_row = QtWidgets.QHBoxLayout()
        title_row.addWidget(QtWidgets.QLabel("Report Title:"))
        self.rep_title_edit = QtWidgets.QLineEdit("Annolid FastPose Results Report")
        title_row.addWidget(self.rep_title_edit, 1)
        iv.addLayout(title_row)

        r_run, self.rep_run_dir_edit = self._build_path_row(
            "Trained Run Dir:",
            "Optional run directory containing train_summary.json / val_evaluation.json",
            allow_file=False,
            allow_dir=True,
        )
        r_pred, self.rep_pred_edit = self._build_path_row(
            "Predictions Source:",
            "Optional predicted LabelMe folder, SLEAP, or DLC predictions",
        )
        r_gt, self.rep_gt_edit = self._build_path_row(
            "Ground Truth (Optional):",
            "Optional Ground Truth pose annotations for full accuracy + calibration metrics",
        )
        r_csv, self.rep_track_csv_edit = self._build_path_row(
            "Tracking CSV (Optional):",
            "Optional ground-truth tracking CSV for ID switch & centroid metrics",
            allow_dir=False,
            file_filter="CSV (*.csv);;All Files (*)",
        )
        r_bj, self.rep_bench_json_edit = self._build_path_row(
            "Benchmark JSON (Optional):",
            "Optional benchmark_report.json to include model comparisons",
            allow_dir=False,
            file_filter="JSON (*.json);;All Files (*)",
        )
        r_out, self.rep_out_dir_edit = self._build_path_row(
            "Report Output Dir:",
            "Directory for fastpose_report.html, .md, .json, and CSVs",
            allow_file=False,
            allow_dir=True,
        )
        for row in (r_run, r_pred, r_gt, r_csv, r_bj, r_out):
            iv.addLayout(row)

        opts = QtWidgets.QHBoxLayout()
        self.rep_kin_cb = QtWidgets.QCheckBox("Include Kinematics Bundle")
        self.rep_kin_cb.setChecked(True)
        opts.addWidget(self.rep_kin_cb)
        opts.addWidget(QtWidgets.QLabel("OKS sigma:"))
        self.rep_sigma_spin = QtWidgets.QDoubleSpinBox()
        self.rep_sigma_spin.setDecimals(3)
        self.rep_sigma_spin.setRange(0.01, 0.50)
        self.rep_sigma_spin.setSingleStep(0.01)
        self.rep_sigma_spin.setValue(0.05)
        opts.addWidget(self.rep_sigma_spin)
        opts.addStretch(1)

        self.rep_generate_btn = QtWidgets.QPushButton(
            "Generate HTML / MD / JSON / CSV Report"
        )
        self.rep_generate_btn.setStyleSheet(
            "background-color: #0d9488; color: white; font-weight: 700; padding: 6px 14px;"
        )
        self.rep_generate_btn.clicked.connect(self._run_generate_report)
        self.rep_open_html_btn = QtWidgets.QPushButton("Open HTML Report")
        self.rep_open_html_btn.setEnabled(False)
        self.rep_open_html_btn.clicked.connect(self._open_report_html)
        self.rep_open_dir_btn = QtWidgets.QPushButton("Open Folder")
        self.rep_open_dir_btn.setEnabled(False)
        self.rep_open_dir_btn.clicked.connect(
            lambda: self._open_local_path(
                self._last_report_outcome.output_dir
                if self._last_report_outcome is not None
                else ""
            )
        )
        opts.addWidget(self.rep_generate_btn)
        opts.addWidget(self.rep_open_html_btn)
        opts.addWidget(self.rep_open_dir_btn)
        iv.addLayout(opts)
        layout.addWidget(in_box)

        self.rep_kpi_label = QtWidgets.QLabel(
            "Generate a report to inspect KPIs, per-keypoint accuracy, convergence curves, and kinematics."
        )
        self.rep_kpi_label.setWordWrap(True)
        self.rep_kpi_label.setStyleSheet(
            "background: #f0fdfa; color: #0f172a; border: 1px solid #0d9488; "
            "border-radius: 6px; padding: 8px 10px; font-weight: 600;"
        )
        layout.addWidget(self.rep_kpi_label)

        self.rep_preview = QtWidgets.QTextBrowser()
        self.rep_preview.setMinimumHeight(240)
        self.rep_preview.setOpenExternalLinks(True)
        self.rep_preview.setPlaceholderText("Generated report summary preview…")
        layout.addWidget(self.rep_preview, 1)
        return page
