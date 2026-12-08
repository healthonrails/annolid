"""Non-modal FastPose Studio dialog for end-to-end training, inference, processing, benchmarking, and reporting.

Integrates directly with ``annolid.services.fastpose_studio`` and the main Annolid
window without eager ML imports so ``annolid[gui]`` and frozen desktop bundles
stay lean.

Tabs:
1. Train Model — video-direct or dataset training with hardware presets, live
   native Qt loss/RMSE curves, cooperative Cancel, validation eval, and ONNX/INT8 export.
2. Inference & Tracking — video/folder/image inference across PyTorch, ONNX CPU,
   and CoreML with Hungarian tracking, confidence-weighted One-Euro, opt-in Viterbi
   heading, NDJSON/CSV outputs, skeleton video rendering, and kinematics.
3. Optimize, Process & Benchmark — standalone ONNX FP32/INT8 export + CPU speed
   probe, temporal/Savitzky-Golay post-processing, and head-to-head FastPose vs.
   SLEAP benchmarking.
4. Results & Reports — unified HTML5/SVG + Markdown + JSON + CSV results report
   bundle with KPI summary cards, per-keypoint table, and live preview.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets.training_charts import (
    ChartSeries,
    TrainingCurvePlotWidget,
    series_color,
)
from annolid.services.fastpose_studio import (
    FASTPOSE_PRESETS,
    FastPoseModelInfo,
    FastPoseStudioBenchmarkRequest,
    FastPoseStudioInferRequest,
    FastPoseStudioProcessRequest,
    FastPoseStudioReportRequest,
    FastPoseStudioTrainRequest,
    detect_fastpose_hardware_summary,
    discover_fastpose_models,
    export_and_quantize_fastpose_model,
    generate_fastpose_demo_dataset,
    generate_fastpose_results_report,
    inspect_fastpose_checkpoint,
    inspect_fastpose_source,
    postprocess_fastpose_predictions,
    run_fastpose_studio_benchmark,
    run_fastpose_studio_inference,
    run_fastpose_studio_training,
)


class _FastPoseStudioWorker(QtCore.QThread):
    """Background worker for FastPose Studio tasks with cooperative progress & cancel."""

    progressUpdated = QtCore.Signal(str, int, int, object)
    finishedResult = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, float]], None], threading.Event], Any
        ],
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._task_name = str(task_name)
        self._fn = fn
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _emit_progress(
        self, current: int, total: int, metrics: Dict[str, float]
    ) -> None:
        self.progressUpdated.emit(
            self._task_name, int(current), int(total), dict(metrics or {})
        )

    def run(self) -> None:  # noqa: N802
        try:
            result = self._fn(self._emit_progress, self.cancel_event)
        except Exception as exc:
            self.failed.emit(self._task_name, str(exc))
            return
        self.finishedResult.emit(self._task_name, result)


def _scroll_wrap(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setWidget(widget)
    return area


class FastPoseStudioWidget(QtWidgets.QWidget):
    """Four-tab FastPose Studio widget embeddable in a dialog or dock."""

    openDirectoryRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)

    _TAB_KEYS = ("train", "infer", "process", "report")

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "train",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._active_worker: Optional[_FastPoseStudioWorker] = None
        self._active_task_name: str = ""
        self._train_history: List[Dict[str, float]] = []
        self._discovered_models: List[FastPoseModelInfo] = []
        self._last_train_outcome: Optional[Any] = None
        self._last_infer_outcome: Optional[Any] = None
        self._last_report_outcome: Optional[Any] = None
        self._last_benchmark_outcome: Optional[Any] = None

        self._build_ui()
        self.apply_owner_context()
        self.refresh_discovered_models()
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top Hardware & Schema Header
        header_box = QtWidgets.QGroupBox("Annolid FastPose v2.1 Studio")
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
            ("ResNet-18 (Peak Accuracy, 3.3M)", "resnet18"),
            ("ShuffleNetV2-x1.0 (Fastest CPU, 0.5M)", "shufflenet_v2"),
            ("MobileNetV3-Small (Compact CPU FP32, 0.3M)", "mobilenet_v3_small"),
            ("RepRes (Offline Scratch Dense 3x3, 1.8M)", "repres"),
        ):
            self.train_backbone_combo.addItem(label, key)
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
            ("Single-Animal (Local DSNT+SimCC)", "single"),
            ("Multi-Animal (CenterPose O(1))", "multi"),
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
        layout.addWidget(cfg_box)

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
            self.infer_reid_cb,
            self.infer_max_animals_spin,
        ):
            c1.addWidget(cb)
        c1.addStretch(1)
        rtv.addLayout(c1)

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

        exp_opts = QtWidgets.QHBoxLayout()
        self.exp_int8_cb = QtWidgets.QCheckBox("Quantize Static QDQ INT8")
        self.exp_int8_cb.setChecked(True)
        self.exp_quant_mode_combo = QtWidgets.QComboBox()
        self.exp_quant_mode_combo.addItem("Mode: A8W8 Static PTQ", "ptq_a8w8")
        self.exp_quant_mode_combo.addItem("Mode: A16W8 (Sensitive Ops)", "ptq_a16w8")
        self.exp_quant_mode_combo.addItem("Mode: Analytical CLE + PTQ A8W8", "cle_ptq")
        self.exp_quant_mode_combo.addItem(
            "Mode: CLE + STE QAT A8W8 (10 ep, MV3 Rescue)", "cle_qat"
        )
        self.exp_quant_mode_combo.setToolTip(
            "CLE + STE QAT rescues MobileNetV3-Small A8W8 to 0.79 MB @ ~90 FPS CPU "
            "(requires .pt checkpoint and a labeled dataset directory in Calibration/Dataset Source)."
        )
        self.exp_calib_method_combo = QtWidgets.QComboBox()
        self.exp_calib_method_combo.addItem("Calib: MinMax", "minmax")
        self.exp_calib_method_combo.addItem("Calib: Percentile 99.9", "percentile")
        self.exp_calib_method_combo.addItem("Calib: Entropy", "entropy")
        self.exp_excl_cb = QtWidgets.QCheckBox("Exclude HardSwish / Head Ops")
        self.exp_excl_cb.setChecked(False)
        self.exp_speed_cb = QtWidgets.QCheckBox("Run CPU Speed Probe")
        self.exp_speed_cb.setChecked(True)
        self.exp_run_btn = QtWidgets.QPushButton("Export && Quantize")
        self.exp_run_btn.clicked.connect(self._run_export_quantize)
        for w in (
            self.exp_int8_cb,
            self.exp_quant_mode_combo,
            self.exp_calib_method_combo,
            self.exp_excl_cb,
            self.exp_speed_cb,
        ):
            exp_opts.addWidget(w)
        exp_opts.addStretch(1)
        exp_opts.addWidget(self.exp_run_btn)
        ev.addLayout(exp_opts)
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

    # ------------------------------------------------------------------
    # Context & Discovery Helpers
    # ------------------------------------------------------------------
    def select_tab(self, tab_key: str) -> None:
        key = str(tab_key or "train").strip().lower()
        if key in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(key))

    def set_train_source(self, path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned:
            self.train_src_edit.setText(cleaned)

    def set_infer_weights(self, path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned:
            self.infer_weights_edit.setText(cleaned)

    def apply_owner_context(self) -> None:
        owner = self._owner_window
        if owner is None:
            return
        video_file = str(getattr(owner, "video_file", "") or "").strip()
        output_dir = str(getattr(owner, "output_dir", "") or "").strip()
        last_dir = str(getattr(owner, "lastOpenDir", "") or "").strip()
        base_dir = output_dir or last_dir

        if video_file:
            if not self.train_src_edit.text().strip():
                self.train_src_edit.setText(video_file)
            if not self.infer_input_edit.text().strip():
                self.infer_input_edit.setText(video_file)
            if not self.proc_vid_edit.text().strip():
                self.proc_vid_edit.setText(video_file)
            if not self.bench_vid_edit.text().strip():
                self.bench_vid_edit.setText(video_file)
        elif base_dir:
            if not self.train_src_edit.text().strip():
                self.train_src_edit.setText(base_dir)
            if not self.infer_input_edit.text().strip():
                self.infer_input_edit.setText(base_dir)

        ps_path = getattr(owner, "pose_schema_path", None)
        if not ps_path and base_dir:
            found = find_pose_schema_in_dir(base_dir, search_parent=True)
            if found is not None:
                ps_path = str(found)
        if ps_path and not self.pose_schema_edit.text().strip():
            self.pose_schema_edit.setText(str(ps_path))

    def refresh_discovered_models(self) -> None:
        extra: List[str] = []
        if self._owner_window is not None:
            for attr in ("output_dir", "lastOpenDir"):
                val = str(getattr(self._owner_window, attr, "") or "").strip()
                if val:
                    extra.append(val)
        if self._last_train_outcome is not None:
            extra.append(str(self._last_train_outcome.output_dir))
        try:
            models = discover_fastpose_models(extra_roots=extra, limit=24)
        except Exception:
            models = []
        self._discovered_models = models
        self.infer_discovered_combo.blockSignals(True)
        self.infer_discovered_combo.clear()
        self.infer_discovered_combo.addItem(
            f"— Select discovered FastPose model ({len(models)} found) —", ""
        )
        for m in models:
            self.infer_discovered_combo.addItem(m.display_name, m.path)
        self.infer_discovered_combo.blockSignals(False)

    def _on_discovered_model_selected(self) -> None:
        val = str(self.infer_discovered_combo.currentData() or "").strip()
        if val:
            self.infer_weights_edit.setText(val)
            if not self.exp_ckpt_edit.text().strip():
                self.exp_ckpt_edit.setText(val)

    def _update_infer_model_info(self) -> None:
        raw = self.infer_weights_edit.text().strip()
        if not raw or not Path(raw).is_file():
            return
        try:
            info = inspect_fastpose_checkpoint(raw)
        except Exception as exc:
            self.infer_model_info_label.setText(f"Could not read model info: {exc}")
            return
        rmse_txt = (
            f" · val RMSE={info.best_val_rmse_px:.2f} px"
            if info.best_val_rmse_px is not None
            else ""
        )
        self.infer_model_info_label.setText(
            f"Backbone: {info.backbone} · Mode: {info.mode} · "
            f"Input: {info.input_size[0]}x{info.input_size[1]} · "
            f"Size: {info.size_mb:.2f} MB · Keypoints: {len(info.keypoints)}{rmse_txt}"
        )
        if info.run_dir and not self.rep_run_dir_edit.text().strip():
            self.rep_run_dir_edit.setText(info.run_dir)

    def _apply_train_preset(self) -> None:
        key = str(self.train_preset_combo.currentData() or "").strip()
        if not key or key not in FASTPOSE_PRESETS:
            self.train_preset_note_label.setText("")
            return
        preset = FASTPOSE_PRESETS[key]
        idx_bb = self.train_backbone_combo.findData(preset["backbone"])
        if idx_bb >= 0:
            self.train_backbone_combo.setCurrentIndex(idx_bb)
        idx_v = self.train_variant_combo.findData(preset["variant"])
        if idx_v >= 0:
            self.train_variant_combo.setCurrentIndex(idx_v)
        idx_m = self.train_mode_combo.findData(preset["mode"])
        if idx_m >= 0:
            self.train_mode_combo.setCurrentIndex(idx_m)
        self.train_pretrained_cb.setChecked(bool(preset["pretrained"]))
        self.train_input_size_edit.setText(str(preset["input_size"]))
        self.train_epochs_spin.setValue(int(preset["epochs"]))
        self.train_batch_spin.setValue(int(preset["batch_size"]))
        self.train_lr_spin.setValue(float(preset["lr"]))
        self.train_export_onnx_cb.setChecked(bool(preset["export_onnx"]))
        self.train_quantize_int8_cb.setChecked(bool(preset["quantize_int8"]))
        self.train_preset_note_label.setText(str(preset.get("note") or ""))

    def _browse_file(self, edit: QtWidgets.QLineEdit, title: str, filt: str) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, edit.text().strip() or str(Path.home()), filt
        )
        if path:
            edit.setText(path)

    def _browse_dir(self, edit: QtWidgets.QLineEdit, title: str) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, edit.text().strip() or str(Path.home())
        )
        if path:
            edit.setText(path)

    def _pose_schema_arg(self) -> Optional[str]:
        raw = self.pose_schema_edit.text().strip()
        return raw if raw else None

    # ------------------------------------------------------------------
    # Worker Lifecycle
    # ------------------------------------------------------------------
    def _start_job(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, float]], None], threading.Event], Any
        ],
        *,
        cancellable: bool = False,
    ) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Task Running",
                f"FastPose Studio is still running '{self._active_task_name}'. Please wait or cancel it.",
            )
            return
        self._active_task_name = task_name
        self.status_label.setText(f"Running {task_name}…")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.cancel_btn.setVisible(bool(cancellable))
        self.cancel_btn.setEnabled(bool(cancellable))

        worker = _FastPoseStudioWorker(task_name, fn, parent=self)
        worker.progressUpdated.connect(self._on_worker_progress)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_cleanup)
        self._active_worker = worker
        worker.start()

    def _cancel_active_job(self) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText(
                f"Cancelling {self._active_task_name} (finishing current step cleanly)…"
            )

    def _on_worker_cleanup(self) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self._active_task_name = ""
        if self._active_worker is not None:
            self._active_worker.deleteLater()
            self._active_worker = None

    def _on_worker_failed(self, task_name: str, error_msg: str) -> None:
        self.status_label.setText(f"{task_name} failed: {error_msg}")
        QtWidgets.QMessageBox.warning(self, f"{task_name} Failed", error_msg)

    def _on_worker_progress(
        self, task_name: str, current: int, total: int, metrics: object
    ) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
        m = metrics if isinstance(metrics, dict) else {}
        if task_name == "train":
            self._train_history.append(dict(m))
            self._refresh_training_charts()
            loss_s = f"train_loss={m['train_loss']:.4f}" if "train_loss" in m else ""
            val_s = f", val_loss={m['val_loss']:.4f}" if "val_loss" in m else ""
            rmse_s = (
                f", val_rmse={m['val_rmse_px']:.2f} px" if "val_rmse_px" in m else ""
            )
            line = f"Epoch {current}/{total}: {loss_s}{val_s}{rmse_s}"
            self.train_log.appendPlainText(line)
            self.status_label.setText(line)
        elif task_name == "infer":
            fps = float(m.get("fps") or 0.0)
            tot_s = f"/{total}" if total > 0 else ""
            self.status_label.setText(
                f"Inference: {current}{tot_s} frames ({fps:.1f} FPS)"
            )

    def _refresh_training_charts(self) -> None:
        if not self._train_history:
            return
        tr_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if "train_loss" in r
        )
        tr_vals = tuple(
            float(r["train_loss"]) for r in self._train_history if "train_loss" in r
        )
        va_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if "val_loss" in r
        )
        va_vals = tuple(
            float(r["val_loss"]) for r in self._train_history if "val_loss" in r
        )
        loss_series: List[ChartSeries] = []
        if tr_steps:
            loss_series.append(
                ChartSeries("Train Loss", tr_steps, tr_vals, series_color(4))
            )
        if va_steps:
            loss_series.append(
                ChartSeries("Val Loss", va_steps, va_vals, series_color(1), dashed=True)
            )
        self.loss_chart.set_chart_data(series=loss_series, step_unit="epoch")

        rm_steps = tuple(
            int(round(r.get("epoch", i + 1)))
            for i, r in enumerate(self._train_history)
            if r.get("val_rmse_px") is not None
        )
        rm_vals = tuple(
            float(r["val_rmse_px"])
            for r in self._train_history
            if r.get("val_rmse_px") is not None
        )
        if rm_steps:
            self.rmse_chart.set_chart_data(
                series=[
                    ChartSeries("Val RMSE (px)", rm_steps, rm_vals, series_color(0))
                ],
                step_unit="epoch",
            )

    def _on_worker_finished(self, task_name: str, result: Any) -> None:
        if task_name == "demo_dataset":
            self._populate_demo_dataset(result)
        elif task_name == "inspect_source":
            self._populate_source_summary(result)
        elif task_name == "train":
            self._populate_train_outcome(result)
        elif task_name == "infer":
            self._populate_infer_outcome(result)
        elif task_name == "export_quantize":
            self._populate_export_outcome(result)
        elif task_name == "postprocess":
            self._populate_process_outcome(result)
        elif task_name == "benchmark":
            self._populate_benchmark_outcome(result)
        elif task_name == "report":
            self._populate_report_outcome(result)

    # ------------------------------------------------------------------
    # Job Launchers & Result Populators
    # ------------------------------------------------------------------
    def _open_local_path(self, path_str: str) -> None:
        raw = str(path_str or "").strip()
        if raw and Path(raw).exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(raw))

    def _run_generate_demo_dataset(self) -> None:
        choice, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Generate Synthetic Demo Dataset",
            "Choose a synthetic pose scenario:",
            [
                "Single Mouse (48 frames, 256x256 + demo_clip.mp4)",
                "Multi-Mouse (48 frames, 2 interacting mice + demo_clip.mp4)",
            ],
            0,
            False,
        )
        if not ok:
            return
        multi = choice.lower().startswith("multi")
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Folder for Generated Demo Dataset",
            self.train_src_edit.text().strip() or str(Path.home()),
        )
        if not out_dir:
            return
        target = Path(out_dir) / (
            "fastpose_demo_multi" if multi else "fastpose_demo_single"
        )

        def _job(_progress, _cancel):
            return generate_fastpose_demo_dataset(
                target, multi_animal=multi, num_frames=48, image_size=(256, 256)
            )

        self._start_job("demo_dataset", _job)

    def _populate_demo_dataset(self, info: Dict[str, Any]) -> None:
        ds_dir = str(info.get("dataset_dir") or "")
        vid_p = str(info.get("video_path") or "")
        ps_p = str(info.get("pose_schema_path") or "")
        if ds_dir:
            self.train_src_edit.setText(ds_dir)
            self.infer_gt_edit.setText(ds_dir)
            self.rep_gt_edit.setText(ds_dir)
        if vid_p:
            self.infer_input_edit.setText(vid_p)
            self.proc_vid_edit.setText(vid_p)
            self.exp_calib_edit.setText(vid_p)
        if ps_p:
            self.pose_schema_edit.setText(ps_p)
        mode_lbl = "multi-animal" if info.get("multi_animal") else "single-animal"
        self.train_source_info_label.setText(
            f"Generated {mode_lbl} demo dataset ({info.get('num_frames')} frames, "
            f"{info.get('num_negative_frames')} negative) at {ds_dir}"
        )
        self.status_label.setText(f"Demo dataset ready: {ds_dir}")

    def _run_inspect_source(self) -> None:
        src = self.train_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Source",
                "Select a dataset folder or annotated video first.",
            )
            return
        ps = self._pose_schema_arg()
        max_v = int(self.train_max_video_spin.value())

        def _job(_progress, _cancel):
            return inspect_fastpose_source(
                src, pose_schema=ps, max_video_samples=min(120, max_v)
            )

        self._start_job("inspect_source", _job)

    def _populate_source_summary(self, summary: Any) -> None:
        hw_txt = (
            f"{summary.native_hw[0]}x{summary.native_hw[1]}"
            if summary.native_hw
            else "unknown"
        )
        rec_hw = f"{summary.recommended_input_hw[0]}x{summary.recommended_input_hw[1]}"
        self.train_source_info_label.setText(
            f"[{summary.source_kind.upper()}] {summary.num_samples} samples "
            f"({summary.num_negative_frames} negative) · Mode: {summary.detected_mode} · "
            f"{len(summary.keypoints)} keypoints ({', '.join(summary.keypoints[:6])}"
            f"{'…' if len(summary.keypoints) > 6 else ''}) · Native: {hw_txt} -> Rec: {rec_hw} · "
            f"{summary.orientation_summary}"
        )
        if summary.pose_schema_path and not self.pose_schema_edit.text().strip():
            self.pose_schema_edit.setText(summary.pose_schema_path)
        self.train_input_size_edit.setText(rec_hw)
        idx_p = self.train_preset_combo.findData(summary.recommended_preset)
        if idx_p >= 0 and self.train_preset_combo.currentIndex() == 0:
            self.train_preset_combo.setCurrentIndex(idx_p)
            self.train_input_size_edit.setText(rec_hw)
        self.status_label.setText(
            f"Inspected {summary.num_samples} pose samples ({summary.detected_mode})."
        )

    def _run_training(self) -> None:
        src = self.train_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Data", "Specify a pose dataset folder or video path."
            )
            return
        self._train_history = []
        self.train_log.clear()
        self.loss_chart.set_chart_data(series=[], step_unit="epoch")
        self.rmse_chart.set_chart_data(series=[], step_unit="epoch")

        req = FastPoseStudioTrainRequest(
            data_source=src,
            output_dir=self.train_out_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
            backbone=str(self.train_backbone_combo.currentData() or "resnet18"),
            variant=str(self.train_variant_combo.currentData() or "small"),
            pretrained=bool(self.train_pretrained_cb.isChecked()),
            mode=str(self.train_mode_combo.currentData() or "auto"),
            input_size=self.train_input_size_edit.text().strip() or "auto",
            epochs=int(self.train_epochs_spin.value()),
            batch_size=int(self.train_batch_spin.value()),
            lr=float(self.train_lr_spin.value()),
            device=str(self.train_device_combo.currentData() or "auto"),
            seed=int(self.train_seed_spin.value()),
            val_fraction=float(self.train_val_frac_spin.value()),
            temporal_split=bool(self.train_temporal_split_cb.isChecked()),
            gap_fraction=float(self.train_gap_frac_spin.value()),
            max_video_samples=int(self.train_max_video_spin.value()),
            auto_orient_augment=bool(self.train_auto_orient_cb.isChecked()),
            use_sppf=bool(self.train_sppf_cb.isChecked()),
            export_onnx=bool(self.train_export_onnx_cb.isChecked()),
            quantize_int8=bool(self.train_quantize_int8_cb.isChecked()),
            run_val_eval=bool(self.train_val_eval_cb.isChecked()),
            preprocess_mode=str(
                self.train_preprocess_combo.currentData() or "standard"
            ),
            anisotropic_scale_jitter=(
                0.18 if self.train_curled_aug_cb.isChecked() else 0.0
            ),
            local_contrast_prob=(0.35 if self.train_curled_aug_cb.isChecked() else 0.0),
        )

        def _job(progress_cb, cancel_ev):
            return run_fastpose_studio_training(
                req, progress_callback=progress_cb, cancel_event=cancel_ev
            )

        self._start_job("train", _job, cancellable=True)

    def _populate_train_outcome(self, outcome: Any) -> None:
        self._last_train_outcome = outcome
        self._train_history = list(outcome.history)
        self._refresh_training_charts()

        tag = "CANCELLED (best weights saved)" if outcome.cancelled else "COMPLETE"
        self.train_log.appendPlainText(
            f"\n[{tag}] Run dir: {outcome.output_dir}\n"
            f"  Best checkpoint: {outcome.best_checkpoint} (epoch {outcome.best_epoch}/{outcome.epochs_trained}, "
            f"val_loss={outcome.best_val_loss:.4f}, train_time={outcome.train_seconds:.1f}s)\n"
            f"  ONNX FP32: {outcome.onnx_path or 'none'}"
            + (f" ({outcome.fp32_size_mb:.2f} MB)" if outcome.fp32_size_mb else "")
            + "\n"
            + f"  ONNX INT8: {outcome.int8_onnx_path or 'none'}"
            + (f" ({outcome.int8_size_mb:.2f} MB)" if outcome.int8_size_mb else "")
        )
        if outcome.val_eval:
            ev = outcome.val_eval
            self.train_log.appendPlainText(
                f"  Holdout Eval: RMSE={ev.get('rmse_px')} px | p50={ev.get('p50_px')} px | "
                f"p95={ev.get('p95_px')} px | OKS mAP={ev.get('oks_map')} | AP50={ev.get('oks_ap50')} | "
                f"FPS(b1/b8)={outcome.val_fps_b1}/{outcome.val_fps_b8}"
            )
        for w in outcome.warnings:
            self.train_log.appendPlainText(f"  [Warning] {w}")

        # Auto-wire downstream tabs!
        preferred_weights = (
            outcome.int8_onnx_path or outcome.onnx_path or outcome.best_checkpoint
        )
        self.infer_weights_edit.setText(preferred_weights)
        self.exp_ckpt_edit.setText(outcome.best_checkpoint)
        self.rep_run_dir_edit.setText(outcome.output_dir)
        if not self.rep_out_dir_edit.text().strip():
            self.rep_out_dir_edit.setText(str(Path(outcome.output_dir) / "report"))
        self.train_use_in_infer_btn.setEnabled(True)
        self.train_goto_report_btn.setEnabled(True)
        self.train_open_dir_btn.setEnabled(True)
        self.refresh_discovered_models()
        self.status_label.setText(
            f"Training {tag.lower()}: {outcome.backbone} ({outcome.mode}) saved to {outcome.output_dir}"
        )

    def _run_inference(self) -> None:
        weights = self.infer_weights_edit.text().strip()
        inp = self.infer_input_edit.text().strip()
        out = self.infer_out_edit.text().strip()
        if not weights or not inp:
            QtWidgets.QMessageBox.warning(
                self, "Missing Inputs", "Select both Weights and Input Video/Folder."
            )
            return
        if not out:
            in_p = Path(inp).expanduser().resolve()
            out = str(
                (in_p.parent if in_p.is_file() else in_p)
                / f"{in_p.stem}_fastpose_preds"
            )
            self.infer_out_edit.setText(out)

        max_f_raw = int(self.infer_max_frames_spin.value())
        max_a_raw = int(self.infer_max_animals_spin.value())
        req = FastPoseStudioInferRequest(
            weights_path=weights,
            input_path=inp,
            output_dir=out,
            backend=str(self.infer_backend_combo.currentData() or "auto"),
            device=str(self.infer_device_combo.currentData() or "auto"),
            ort_provider=str(self.infer_provider_combo.currentData() or "auto"),
            batch_size=int(self.infer_batch_spin.value()),
            score_threshold=float(self.infer_score_spin.value()),
            center_threshold=float(self.infer_center_spin.value()),
            flip_tta=bool(self.infer_flip_tta_cb.isChecked()),
            max_frames=max_f_raw if max_f_raw > 0 else None,
            temporal_smooth=bool(self.infer_temporal_cb.isChecked()),
            confidence_weighted=bool(self.infer_conf_weighted_cb.isChecked()),
            viterbi_heading=bool(self.infer_viterbi_cb.isChecked()),
            appearance_reid=bool(self.infer_reid_cb.isChecked()),
            max_animals=max_a_raw if max_a_raw > 0 else None,
            save_ndjson=bool(self.infer_ndjson_cb.isChecked()),
            save_tracking_csv=bool(self.infer_csv_cb.isChecked()),
            render_labeled_video=bool(self.infer_render_vid_cb.isChecked()),
            compute_kinematics=bool(self.infer_kinematics_cb.isChecked()),
            gt_eval_source=self.infer_gt_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
        )

        def _job(progress_cb, cancel_ev):
            return run_fastpose_studio_inference(
                req, progress_callback=progress_cb, cancel_event=cancel_ev
            )

        self._start_job("infer", _job, cancellable=True)

    def _populate_infer_outcome(self, outcome: Any) -> None:
        self._last_infer_outcome = outcome
        lines = [
            f"Inference finished ({'CANCELLED' if outcome.cancelled else 'OK'}): "
            f"{outcome.frames_processed} frames at {outcome.fps:.1f} FPS "
            f"({outcome.ms_per_frame:.2f} ms/frame, backend={outcome.backend})",
            f"  Output dir: {outcome.output_dir}",
        ]
        if outcome.ndjson_path:
            lines.append(f"  Streaming NDJSON: {outcome.ndjson_path}")
        if outcome.tracking_csv_path:
            lines.append(f"  Tracking CSV: {outcome.tracking_csv_path}")
        if outcome.labeled_video_path:
            lines.append(f"  Labeled video: {outcome.labeled_video_path}")
        if outcome.kinematics_dir:
            lines.append(f"  Kinematics bundle: {outcome.kinematics_dir}")
        if outcome.eval_summary:
            ev = outcome.eval_summary
            lines.append(
                f"  GT Eval: RMSE={ev.get('rmse_px')} px | OKS mAP={ev.get('oks_map')} | AP50={ev.get('oks_ap50')}"
            )
        for w in outcome.warnings:
            lines.append(f"  [Warning] {w}")
        self.infer_log.appendPlainText("\n".join(lines))

        # Auto-wire into Process & Report tabs
        self.proc_src_edit.setText(outcome.output_dir)
        self.rep_pred_edit.setText(outcome.output_dir)
        if not self.rep_out_dir_edit.text().strip():
            self.rep_out_dir_edit.setText(str(Path(outcome.output_dir) / "report"))
        self.infer_load_canvas_btn.setEnabled(True)
        self.infer_open_report_btn.setEnabled(True)
        self.infer_open_dir_btn.setEnabled(True)
        self.status_label.setText(
            f"Inference complete: {outcome.frames_processed} frames ({outcome.fps:.1f} FPS)."
        )

    def _open_last_infer_in_canvas(self) -> None:
        if self._last_infer_outcome is not None:
            self.openDirectoryRequested.emit(str(self._last_infer_outcome.output_dir))

    def _run_export_quantize(self) -> None:
        ckpt = self.exp_ckpt_edit.text().strip()
        if not ckpt:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing Checkpoint",
                "Select a trained FastPose .pt or .onnx model.",
            )
            return
        calib = self.exp_calib_edit.text().strip() or None
        do_i8 = bool(self.exp_int8_cb.isChecked())
        qmode = str(self.exp_quant_mode_combo.currentData() or "ptq_a8w8")
        cmethod = str(self.exp_calib_method_combo.currentData() or "minmax")
        excl_checked = bool(self.exp_excl_cb.isChecked())
        excl = excl_checked or (qmode == "ptq_a16w8")
        act_bits = 16 if qmode == "ptq_a16w8" else 8
        apply_cle = qmode == "cle_ptq"
        qat_ep = 10 if (do_i8 and qmode == "cle_qat") else 0
        excl_heads_only = excl_checked if qat_ep > 0 else False
        bench = bool(self.exp_speed_cb.isChecked())

        def _job(_progress, _cancel):
            return export_and_quantize_fastpose_model(
                ckpt,
                quantize_int8=do_i8,
                exclude_sensitive_ops=excl,
                exclude_heads_only=excl_heads_only,
                activation_bits=act_bits,
                calibration_method=cmethod,
                apply_cle=apply_cle,
                qat_epochs=qat_ep,
                qat_data_source=calib if qat_ep > 0 else None,
                calibration_source=calib,
                benchmark_speed=bench,
            )

        self._start_job("export_quantize", _job)

    def _populate_export_outcome(self, outcome: Any) -> None:
        msg = (
            f"Export complete:\n"
            f"  ONNX FP32: {outcome.onnx_path} ({outcome.fp32_size_mb:.2f} MB"
            + (f", {outcome.fp32_cpu_fps:.1f} FPS CPU" if outcome.fp32_cpu_fps else "")
            + ")"
        )
        if outcome.int8_onnx_path:
            msg += (
                f"\n  ONNX INT8: {outcome.int8_onnx_path} ({outcome.int8_size_mb:.2f} MB"
                + (
                    f", {outcome.int8_cpu_fps:.1f} FPS CPU"
                    if outcome.int8_cpu_fps
                    else ""
                )
                + ")"
            )
            self.infer_weights_edit.setText(outcome.int8_onnx_path)
        for w in outcome.warnings:
            msg += f"\n  [Warning] {w}"
        self.process_log.appendPlainText(msg)
        self.refresh_discovered_models()
        self.status_label.setText(f"Exported ONNX to {outcome.onnx_path}")

    def _run_postprocess(self) -> None:
        src = self.proc_src_edit.text().strip()
        if not src:
            QtWidgets.QMessageBox.warning(
                self, "Missing Pose Source", "Select a pose predictions folder or file."
            )
            return
        out = self.proc_out_edit.text().strip()
        if not out:
            sp = Path(src).expanduser().resolve()
            out = str(sp.parent / f"{sp.stem}_processed")
            self.proc_out_edit.setText(out)

        req = FastPoseStudioProcessRequest(
            pose_source=src,
            output_dir=out,
            pose_schema=self._pose_schema_arg(),
            video_path=self.proc_vid_edit.text().strip() or None,
            fps=float(self.proc_fps_spin.value()),
            mode=str(self.proc_mode_combo.currentData() or "temporal"),
            confidence_weighted=bool(self.proc_conf_oe_cb.isChecked()),
            viterbi_heading=bool(self.proc_viterbi_cb.isChecked()),
            render_labeled_video=bool(self.proc_render_cb.isChecked()),
            compute_kinematics=bool(self.proc_kin_cb.isChecked()),
        )

        def _job(_progress, _cancel):
            return postprocess_fastpose_predictions(req)

        self._start_job("postprocess", _job)

    def _populate_process_outcome(self, outcome: Any) -> None:
        self.process_log.appendPlainText(
            f"Post-process complete: {outcome.summary_text}\n  Output: {outcome.output_dir}"
        )
        if outcome.labeled_video_path:
            self.process_log.appendPlainText(
                f"  Labeled video: {outcome.labeled_video_path}"
            )
        if outcome.kinematics_dir:
            self.process_log.appendPlainText(f"  Kinematics: {outcome.kinematics_dir}")
        self.rep_pred_edit.setText(outcome.output_dir)
        self.status_label.setText(outcome.summary_text)

    def _run_benchmark(self) -> None:
        out = self.bench_out_edit.text().strip()
        if not out:
            from annolid.utils.runs import allocate_run_dir, shared_runs_root

            out = str(
                allocate_run_dir(
                    task="fast_pose",
                    model="benchmark",
                    runs_root=shared_runs_root(),
                )
            )
            self.bench_out_edit.setText(out)
        req = FastPoseStudioBenchmarkRequest(
            output_dir=out,
            mode=str(self.bench_mode_combo.currentData() or "synthetic"),
            preset=str(self.bench_preset_combo.currentData() or "single_mouse"),
            video_path=self.bench_vid_edit.text().strip() or None,
            num_frames=int(self.bench_frames_spin.value()),
            image_size=self.bench_size_edit.text().strip() or "160x160",
            epochs=int(self.bench_epochs_spin.value()),
            device=str(self.bench_device_combo.currentData() or "auto"),
        )

        def _job(_progress, _cancel):
            return run_fastpose_studio_benchmark(req)

        self._start_job("benchmark", _job)

    def _populate_benchmark_outcome(self, outcome: Any) -> None:
        self._last_benchmark_outcome = outcome
        self.bench_table.setRowCount(len(outcome.entries))
        for r_i, e in enumerate(outcome.entries):
            vals = [
                str(e.get("model_name") or ""),
                str(e.get("backend") or ""),
                f"{int(e.get('num_parameters') or 0):,}",
                f"{float(e.get('model_size_mb') or 0.0):.2f}",
                f"{float(e.get('train_seconds') or 0.0):.1f}",
                f"{float(e.get('fps_b1') or 0.0):.1f} / {float(e.get('fps_b8') or 0.0):.1f}",
                "n/a" if e.get("rmse_px") is None else f"{float(e['rmse_px']):.2f}",
                f"{float(e.get('oks_map') or 0.0):.3f}",
                f"{float(e.get('oks_ap50') or 0.0):.3f}",
            ]
            for c_i, txt in enumerate(vals):
                self.bench_table.setItem(r_i, c_i, QtWidgets.QTableWidgetItem(txt))
        self.bench_table.resizeColumnsToContents()
        self.rep_bench_json_edit.setText(outcome.report_json_path)
        self.process_log.appendPlainText(
            f"Benchmark complete ({len(outcome.entries)} entries) -> {outcome.report_md_path}"
        )
        self.status_label.setText(
            f"Benchmark complete: {len(outcome.entries)} model entries saved."
        )

    def _run_generate_report(self) -> None:
        out = self.rep_out_dir_edit.text().strip()
        if not out:
            from annolid.utils.runs import allocate_run_dir, shared_runs_root

            out = str(
                allocate_run_dir(
                    task="fast_pose",
                    model="report",
                    runs_root=shared_runs_root(),
                )
            )
            self.rep_out_dir_edit.setText(out)
        req = FastPoseStudioReportRequest(
            output_dir=out,
            title=self.rep_title_edit.text().strip()
            or "Annolid FastPose Results Report",
            run_dir=self.rep_run_dir_edit.text().strip() or None,
            predictions_source=self.rep_pred_edit.text().strip() or None,
            ground_truth_source=self.rep_gt_edit.text().strip() or None,
            tracking_csv_path=self.rep_track_csv_edit.text().strip() or None,
            benchmark_json_path=self.rep_bench_json_edit.text().strip() or None,
            pose_schema=self._pose_schema_arg(),
            oks_sigma=float(self.rep_sigma_spin.value()),
            include_kinematics=bool(self.rep_kin_cb.isChecked()),
        )

        def _job(_progress, _cancel):
            return generate_fastpose_results_report(req)

        self._start_job("report", _job)

    def _populate_report_outcome(self, outcome: Any) -> None:
        self._last_report_outcome = outcome
        k = outcome.kpis

        def _fmt(v: Any, digits: int = 2, suffix: str = "") -> str:
            if v is None:
                return "n/a"
            try:
                return f"{float(v):.{digits}f}{suffix}"
            except Exception:
                return str(v)

        self.rep_kpi_label.setText(
            f"Backbone: {k.get('backbone')} ({k.get('mode')})  |  "
            f"FPS: {_fmt(k.get('inference_fps'), 1)}  |  "
            f"RMSE: {_fmt(k.get('rmse_px'), 2, ' px')}  |  "
            f"p50/p95: {_fmt(k.get('p50_px'), 2)} / {_fmt(k.get('p95_px'), 2)} px  |  "
            f"OKS mAP: {_fmt(k.get('oks_map'), 3)}  |  "
            f"AP50: {_fmt(k.get('oks_ap50'), 3)}"
        )
        if hasattr(self.rep_preview, "setMarkdown"):
            self.rep_preview.setMarkdown(outcome.markdown_preview)
        else:
            self.rep_preview.setPlainText(outcome.markdown_preview)
        self.rep_open_html_btn.setEnabled(Path(outcome.html_path).is_file())
        self.rep_open_dir_btn.setEnabled(Path(outcome.output_dir).is_dir())
        self.status_label.setText(f"Report exported: {outcome.html_path}")

    def _open_report_html(self) -> None:
        if self._last_report_outcome is None:
            return
        url = QtCore.QUrl.fromLocalFile(str(self._last_report_outcome.html_path))
        QtGui.QDesktopServices.openUrl(url)

    def shutdown_workers(self, timeout_ms: int = 3000) -> None:
        worker = self._active_worker
        self._active_worker = None
        if worker is None:
            return
        for sig, slot in (
            (worker.progressUpdated, self._on_worker_progress),
            (worker.finishedResult, self._on_worker_finished),
            (worker.failed, self._on_worker_failed),
            (worker.finished, self._on_worker_cleanup),
        ):
            with contextlib.suppress(Exception):
                sig.disconnect(slot)
        if worker.isRunning():
            worker.request_cancel()
            if not worker.wait(timeout_ms):
                worker.setParent(None)
                _RETIRING_FASTPOSE_WORKERS.append(worker)

                def _drop(w: QtCore.QThread = worker) -> None:
                    with contextlib.suppress(ValueError):
                        _RETIRING_FASTPOSE_WORKERS.remove(w)
                    with contextlib.suppress(Exception):
                        w.deleteLater()

                with contextlib.suppress(Exception):
                    worker.finished.connect(_drop)


_RETIRING_FASTPOSE_WORKERS: List[QtCore.QThread] = []


class FastPoseStudioDialog(QtWidgets.QDialog):
    """Non-modal top-level dialog wrapping ``FastPoseStudioWidget``."""

    openDirectoryRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "train",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid FastPose Studio (Train, Infer, Process & Reports)")
        self.resize(1040, 780)
        self.setModal(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.studio = FastPoseStudioWidget(
            owner_window=owner_window,
            initial_tab=initial_tab,
            parent=self,
        )
        self.studio.openDirectoryRequested.connect(self.openDirectoryRequested.emit)
        self.studio.openPoseWorkbenchRequested.connect(
            self.openPoseWorkbenchRequested.emit
        )
        layout.addWidget(self.studio)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.studio.shutdown_workers()
        super().closeEvent(event)
