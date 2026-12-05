"""Non-modal Keypoint-MoSeq Studio dialog for unsupervised behavioral syllable discovery.

Provides a five-tab background-threaded workbench integrated with Annolid's main canvas
without eager ML/scientific/plotting imports so ``annolid[gui]`` stays lean:

1. Project & Data Setup — multi-recording pose ingestion, group manifest (``index.csv``),
   anatomy (``use_bodyparts``, ``anterior_bodyparts``, ``posterior_bodyparts``), demo cohort
   generator, and bidirectional official ``keypoint-moseq`` import/export.
2. PCA & Kappa Scan — interactive scree & skeleton eigenpose visualizer plus logarithmic
   ``kappa`` scan targeting desired median syllable duration (ms).
3. Model Fit & Apply — 2-stage Sticky AR-HMM + Student-t SLDS fitting with live convergence
   plot, cooperative cancellation, JSON checkpointing, and Apply-to-New inference.
4. Syllables, Trajectories & Grid — clickable ethogram ribbon, ranked usage bars, editable
   syllable names with NBO ontology suggestions, syllable merging, onset-aligned trajectory
   plot, live 3x3 exemplar grid preview, MP4 grid movies, and BORIS/Annolid Events CSV export.
5. Dendrogram, Transitions & Group Stats — interactive similarity dendrogram, circular
   Markov transition & ΔP group-difference graph, cohort hypothesis tests with BH-FDR,
   and self-contained HTML5/SVG report generation.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.behavior.keypoint_moseq import (
    KappaScanReport,
    KeypointMoSeqConfig,
    KeypointPCAModel,
    infer_anterior_posterior_bodyparts,
)
from annolid.behavior.keypoint_moseq_analysis import (
    MoSeqProjectResults,
    SyllableBout,
    SyllableLabelInfo,
    auto_suggest_syllable_names,
    extract_syllable_bouts,
    generate_syllable_grid_movies,
    merge_syllables_in_results,
    promote_syllables_to_events_csv,
    save_results_bundle,
)
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets.keypoint_moseq_charts import (
    KappaScanCanvas,
    PCAScreeAndModesCanvas,
    SyllableDendrogramCanvas,
    SyllableGridPreviewCanvas,
    SyllableTrajectoryCanvas,
    SyllableUsageTimelineCanvas,
    TransitionGraphCanvas,
)
from annolid.gui.widgets.training_charts import (
    ChartSeries,
    TrainingCurvePlotWidget,
    series_color,
)
from annolid.services.keypoint_moseq import (
    KeypointMoSeqAnalysisOutcome,
    KeypointMoSeqFitOutcome,
    KeypointMoSeqSessionBundle,
    NoiseCalibrationResult,
    RecordingSpec,
    apply_keypoint_moseq_to_new,
    calibrate_keypoint_moseq_noise,
    detect_keypoint_moseq_backend,
    export_to_external_kpms_project,
    generate_keypoint_moseq_demo_dataset,
    import_external_kpms_project,
    load_recordings_from_index_csv,
    realign_keypoint_moseq_bundle,
    run_keypoint_moseq_analysis,
    run_keypoint_moseq_fit,
    run_keypoint_moseq_kappa_scan,
    run_keypoint_moseq_pca,
    save_syllable_info_json,
    setup_keypoint_moseq_project,
)

logger = logging.getLogger(__name__)

__all__ = [
    "KeypointMoSeqStudioDialog",
    "KeypointMoSeqStudioWidget",
]


class _KeypointMoSeqWorker(QtCore.QThread):
    """Background worker for Keypoint-MoSeq tasks with live progress and cooperative cancel."""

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


class KeypointMoSeqStudioWidget(QtWidgets.QWidget):
    """Five-tab Keypoint-MoSeq Studio workbench embeddable in a dialog or dock."""

    jumpToFrameRequested = QtCore.Signal(int)
    replayBoutRequested = QtCore.Signal(int, int)
    openDirectoryRequested = QtCore.Signal(str)

    _TAB_KEYS = ("setup", "pca", "fit", "syllables", "analysis")

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "setup",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._active_worker: Optional[_KeypointMoSeqWorker] = None
        self._shutting_down: bool = False

        self._bundle: Optional[KeypointMoSeqSessionBundle] = None
        self._pca: Optional[KeypointPCAModel] = None
        self._kappa_report: Optional[KappaScanReport] = None
        self._fit_outcome: Optional[KeypointMoSeqFitOutcome] = None
        self._results: Optional[MoSeqProjectResults] = None
        self._analysis: Optional[KeypointMoSeqAnalysisOutcome] = None
        self._fit_curve_steps: List[int] = []
        self._fit_curve_ll: List[float] = []
        self._fit_curve_states: List[float] = []
        self._selected_syllable: Optional[int] = None
        self._updating_syl_table: bool = False
        self._current_bouts_for_syl: List[SyllableBout] = []
        self._last_html_report: Optional[str] = None
        self._error_slope: float = -0.5
        self._error_intercept: float = 1.0

        self._build_ui()
        self.apply_owner_context()
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header Bar
        header_box = QtWidgets.QGroupBox(
            "Keypoint-MoSeq Studio (Unsupervised Syllable Discovery)"
        )
        header_lay = QtWidgets.QVBoxLayout(header_box)
        header_lay.setSpacing(6)

        top_row = QtWidgets.QHBoxLayout()
        backend = detect_keypoint_moseq_backend()
        self.backend_badge = QtWidgets.QLabel(backend.badge_text())
        self.backend_badge.setStyleSheet("font-weight: 600; color: #0f766e;")
        top_row.addWidget(self.backend_badge, 1)

        self.demo_btn = QtWidgets.QPushButton("Generate Demo Cohort…")
        self.demo_btn.setToolTip(
            "Generate a 2-group (Control vs Treatment) 8-keypoint mouse demo dataset with realistic jitter"
        )
        self.demo_btn.clicked.connect(self._generate_demo_clicked)
        top_row.addWidget(self.demo_btn)

        self.import_kpms_btn = QtWidgets.QPushButton("Import External KPMS…")
        self.import_kpms_btn.setToolTip(
            "Import an official keypoint-moseq project folder, results.h5, or results/*.csv"
        )
        self.import_kpms_btn.clicked.connect(self._import_external_kpms_clicked)
        top_row.addWidget(self.import_kpms_btn)

        self.export_kpms_btn = QtWidgets.QPushButton("Export Official KPMS…")
        self.export_kpms_btn.setToolTip(
            "Export pose recordings as DLC CSVs + config.yml + runnable keypoint-moseq script"
        )
        self.export_kpms_btn.clicked.connect(self._export_official_kpms_clicked)
        top_row.addWidget(self.export_kpms_btn)
        header_lay.addLayout(top_row)

        proj_row = QtWidgets.QHBoxLayout()
        proj_row.addWidget(QtWidgets.QLabel("Project Folder:"))
        self.project_dir_edit = QtWidgets.QLineEdit()
        self.project_dir_edit.setPlaceholderText(
            "Folder for config.yml, index.csv, checkpoints, and reports"
        )
        self.project_browse_btn = QtWidgets.QPushButton("Folder…")
        self.project_browse_btn.clicked.connect(self._browse_project_dir)
        proj_row.addWidget(self.project_dir_edit, 1)
        proj_row.addWidget(self.project_browse_btn)
        header_lay.addLayout(proj_row)
        root.addWidget(header_box)

        # 5-Tab Workbench
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(_scroll_wrap(self._build_setup_tab()), "1. Project && Data")
        self.tabs.addTab(
            _scroll_wrap(self._build_pca_kappa_tab()), "2. PCA && Kappa Scan"
        )
        self.tabs.addTab(_scroll_wrap(self._build_fit_tab()), "3. Model Fit && Apply")
        self.tabs.addTab(self._build_syllables_tab(), "4. Syllables && Grid")
        self.tabs.addTab(self._build_analysis_tab(), "5. Dendrogram, Syntax && Stats")
        root.addWidget(self.tabs, 1)

        # Status & Busy Footer
        footer = QtWidgets.QHBoxLayout()
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(150)
        self.progress_bar.setVisible(False)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_active_task)
        self.status_label = QtWidgets.QLabel(
            "Ready. Add pose recordings (or click Generate Demo Cohort) and align to begin."
        )
        self.status_label.setWordWrap(True)
        footer.addWidget(self.progress_bar)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.status_label, 1)
        root.addLayout(footer)

    # ------------------------------------------------------------------
    # Tab 1: Project & Data Setup
    # ------------------------------------------------------------------
    def _build_setup_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(8)

        rec_box = QtWidgets.QGroupBox(
            "Pose Recordings && Experimental Groups (index.csv)"
        )
        rec_lay = QtWidgets.QVBoxLayout(rec_box)

        btn_row = QtWidgets.QHBoxLayout()
        self.add_files_btn = QtWidgets.QPushButton("Add Pose File(s)…")
        self.add_files_btn.clicked.connect(self._add_pose_files)
        self.add_folder_btn = QtWidgets.QPushButton("Add LabelMe Folder…")
        self.add_folder_btn.clicked.connect(self._add_pose_folder)
        self.use_session_btn = QtWidgets.QPushButton("Use Open Session")
        self.use_session_btn.clicked.connect(self._add_open_session_recording)
        self.load_index_btn = QtWidgets.QPushButton("Load index.csv…")
        self.load_index_btn.clicked.connect(self._load_index_csv_clicked)
        self.remove_rec_btn = QtWidgets.QPushButton("Remove Selected")
        self.remove_rec_btn.clicked.connect(self._remove_selected_recordings)
        for b in (
            self.add_files_btn,
            self.add_folder_btn,
            self.use_session_btn,
            self.load_index_btn,
            self.remove_rec_btn,
        ):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        rec_lay.addLayout(btn_row)

        self.recordings_table = QtWidgets.QTableWidget(0, 5)
        self.recordings_table.setHorizontalHeaderLabels(
            ["Recording Name", "Group", "Pose Source", "Paired Video (Optional)", "FPS"]
        )
        self.recordings_table.horizontalHeader().setStretchLastSection(False)
        self.recordings_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.Stretch
        )
        self.recordings_table.setMinimumHeight(150)
        rec_lay.addWidget(self.recordings_table)
        lay.addWidget(rec_box)

        # Anatomy & Outlier Setup
        anat_box = QtWidgets.QGroupBox(
            "Anatomy, Orientation Anchors && Outlier Thresholds"
        )
        anat_grid = QtWidgets.QGridLayout(anat_box)
        anat_grid.setHorizontalSpacing(8)
        anat_grid.setVerticalSpacing(6)

        anat_grid.addWidget(QtWidgets.QLabel("Default FPS:"), 0, 0)
        self.fps_spin = QtWidgets.QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 1000.0)
        self.fps_spin.setValue(30.0)
        anat_grid.addWidget(self.fps_spin, 0, 1)

        anat_grid.addWidget(QtWidgets.QLabel("Conf Threshold:"), 0, 2)
        self.conf_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.conf_threshold_spin.setRange(0.0, 1.0)
        self.conf_threshold_spin.setSingleStep(0.05)
        self.conf_threshold_spin.setValue(0.50)
        anat_grid.addWidget(self.conf_threshold_spin, 0, 3)

        anat_grid.addWidget(QtWidgets.QLabel("Outlier MAD Factor:"), 0, 4)
        self.outlier_mad_spin = QtWidgets.QDoubleSpinBox()
        self.outlier_mad_spin.setRange(0.0, 25.0)
        self.outlier_mad_spin.setSingleStep(0.5)
        self.outlier_mad_spin.setValue(6.0)
        anat_grid.addWidget(self.outlier_mad_spin, 0, 5)

        anat_grid.addWidget(QtWidgets.QLabel("Anterior Bodyparts:"), 1, 0)
        self.anterior_edit = QtWidgets.QLineEdit()
        self.anterior_edit.setPlaceholderText(
            "e.g. nose, left_ear, right_ear (auto-inferred)"
        )
        anat_grid.addWidget(self.anterior_edit, 1, 1, 1, 2)

        anat_grid.addWidget(QtWidgets.QLabel("Posterior Bodyparts:"), 1, 3)
        self.posterior_edit = QtWidgets.QLineEdit()
        self.posterior_edit.setPlaceholderText(
            "e.g. tail_base, left_hip, right_hip (auto-inferred)"
        )
        anat_grid.addWidget(self.posterior_edit, 1, 4, 1, 2)

        anat_grid.addWidget(
            QtWidgets.QLabel("Active Bodyparts (use_bodyparts):"), 2, 0, 1, 6
        )
        self.bodyparts_list = QtWidgets.QListWidget()
        self.bodyparts_list.setMaximumHeight(110)
        self.bodyparts_list.setFlow(QtWidgets.QListView.LeftToRight)
        self.bodyparts_list.setWrapping(True)
        anat_grid.addWidget(self.bodyparts_list, 3, 0, 1, 6)

        act_row = QtWidgets.QHBoxLayout()
        self.auto_orient_btn = QtWidgets.QPushButton("Auto-Detect Anterior/Posterior")
        self.auto_orient_btn.clicked.connect(self._auto_detect_orientation)
        self.calibrate_noise_btn = QtWidgets.QPushButton(
            "Calibrate Noise (GT vs Pred)…"
        )
        self.calibrate_noise_btn.setToolTip(
            "Estimate confidence-to-error slope/intercept and suggested confidence threshold "
            "from matched ground-truth and predicted pose files"
        )
        self.calibrate_noise_btn.clicked.connect(self._calibrate_noise_clicked)
        self.load_align_btn = QtWidgets.QPushButton("Load && Align Recordings")
        self.load_align_btn.setStyleSheet("font-weight: 600;")
        self.load_align_btn.clicked.connect(self._run_load_and_align)
        act_row.addWidget(self.auto_orient_btn)
        act_row.addWidget(self.calibrate_noise_btn)
        act_row.addStretch(1)
        act_row.addWidget(self.load_align_btn)
        anat_grid.addLayout(act_row, 4, 0, 1, 6)
        lay.addWidget(anat_box)

        self.setup_summary_label = QtWidgets.QLabel(
            "No recordings loaded yet. Load recordings to inspect common bodyparts and run egocentric alignment."
        )
        self.setup_summary_label.setWordWrap(True)
        lay.addWidget(self.setup_summary_label)
        lay.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Tab 2: PCA & Kappa Scan
    # ------------------------------------------------------------------
    def _build_pca_kappa_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(8)

        pca_box = QtWidgets.QGroupBox("Step 2A: Egocentric Posture PCA")
        pca_lay = QtWidgets.QVBoxLayout(pca_box)
        pca_ctrl = QtWidgets.QHBoxLayout()
        self.fit_pca_btn = QtWidgets.QPushButton("Fit PCA")
        self.fit_pca_btn.setStyleSheet("font-weight: 600;")
        self.fit_pca_btn.clicked.connect(self._run_pca)
        pca_ctrl.addWidget(self.fit_pca_btn)

        pca_ctrl.addWidget(QtWidgets.QLabel("Latent Dim:"))
        self.latent_dim_spin = QtWidgets.QSpinBox()
        self.latent_dim_spin.setRange(1, 30)
        self.latent_dim_spin.setValue(6)
        self.latent_dim_spin.valueChanged.connect(self._on_latent_dim_changed)
        pca_ctrl.addWidget(self.latent_dim_spin)

        pca_ctrl.addWidget(QtWidgets.QLabel("Inspect Eigenpose:"))
        self.pc_mode_combo = QtWidgets.QComboBox()
        for i in range(1, 11):
            self.pc_mode_combo.addItem(f"PC {i}", i - 1)
        self.pc_mode_combo.currentIndexChanged.connect(self._on_pc_mode_changed)
        pca_ctrl.addWidget(self.pc_mode_combo)
        pca_ctrl.addStretch(1)
        pca_lay.addLayout(pca_ctrl)

        self.pca_canvas = PCAScreeAndModesCanvas()
        self.pca_canvas.latentDimSelected.connect(self.latent_dim_spin.setValue)
        pca_lay.addWidget(self.pca_canvas)
        lay.addWidget(pca_box)

        kappa_box = QtWidgets.QGroupBox(
            "Step 2B: Kappa (κ) Scan — Syllable Timescale Calibration"
        )
        kappa_lay = QtWidgets.QVBoxLayout(kappa_box)
        k_ctrl = QtWidgets.QHBoxLayout()
        k_ctrl.addWidget(QtWidgets.QLabel("log10(κ) range:"))
        self.kappa_min_spin = QtWidgets.QDoubleSpinBox()
        self.kappa_min_spin.setRange(-2.0, 8.0)
        self.kappa_min_spin.setValue(1.0)
        k_ctrl.addWidget(self.kappa_min_spin)
        k_ctrl.addWidget(QtWidgets.QLabel("to"))
        self.kappa_max_spin = QtWidgets.QDoubleSpinBox()
        self.kappa_max_spin.setRange(0.0, 9.0)
        self.kappa_max_spin.setValue(6.0)
        k_ctrl.addWidget(self.kappa_max_spin)

        k_ctrl.addWidget(QtWidgets.QLabel("Steps:"))
        self.kappa_steps_spin = QtWidgets.QSpinBox()
        self.kappa_steps_spin.setRange(3, 12)
        self.kappa_steps_spin.setValue(6)
        k_ctrl.addWidget(self.kappa_steps_spin)

        k_ctrl.addWidget(QtWidgets.QLabel("Target Median (ms):"))
        self.target_dur_spin = QtWidgets.QDoubleSpinBox()
        self.target_dur_spin.setRange(50.0, 5000.0)
        self.target_dur_spin.setSingleStep(50.0)
        self.target_dur_spin.setValue(400.0)
        k_ctrl.addWidget(self.target_dur_spin)

        self.kappa_scan_btn = QtWidgets.QPushButton("Run Kappa Scan")
        self.kappa_scan_btn.clicked.connect(self._run_kappa_scan)
        k_ctrl.addWidget(self.kappa_scan_btn)
        k_ctrl.addStretch(1)
        kappa_lay.addLayout(k_ctrl)

        self.kappa_canvas = KappaScanCanvas()
        self.kappa_canvas.kappaSelected.connect(self._apply_scanned_kappa)
        kappa_lay.addWidget(self.kappa_canvas)
        lay.addWidget(kappa_box)
        return page

    # ------------------------------------------------------------------
    # Tab 3: Model Fit & Apply to New
    # ------------------------------------------------------------------
    def _build_fit_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(8)

        fit_box = QtWidgets.QGroupBox(
            "Stage 1 (AR-HMM) && Stage 2 (Full Student-t SLDS) Fitting"
        )
        grid = QtWidgets.QGridLayout(fit_box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(QtWidgets.QLabel("Engine:"), 0, 0)
        self.engine_combo = QtWidgets.QComboBox()
        self.engine_combo.addItem("Native Student-t SLDS (Pure NumPy)", "native")
        backend = detect_keypoint_moseq_backend()
        kpms_lbl = (
            "Official keypoint-moseq (JAX)"
            if backend.official_kpms_available
            else "Official keypoint-moseq (not installed)"
        )
        self.engine_combo.addItem(kpms_lbl, "kpms")
        grid.addWidget(self.engine_combo, 0, 1, 1, 2)

        grid.addWidget(QtWidgets.QLabel("Model Name:"), 0, 3)
        self.model_name_edit = QtWidgets.QLineEdit("model_1")
        grid.addWidget(self.model_name_edit, 0, 4, 1, 2)

        grid.addWidget(QtWidgets.QLabel("Max States (K):"), 1, 0)
        self.num_states_spin = QtWidgets.QSpinBox()
        self.num_states_spin.setRange(2, 100)
        self.num_states_spin.setValue(20)
        grid.addWidget(self.num_states_spin, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Sticky κ:"), 1, 2)
        self.kappa_spin = QtWidgets.QDoubleSpinBox()
        self.kappa_spin.setRange(0.0, 1e9)
        self.kappa_spin.setDecimals(1)
        self.kappa_spin.setValue(1000.0)
        grid.addWidget(self.kappa_spin, 1, 3)

        grid.addWidget(QtWidgets.QLabel("AR Lags:"), 1, 4)
        self.nlags_spin = QtWidgets.QSpinBox()
        self.nlags_spin.setRange(1, 6)
        self.nlags_spin.setValue(3)
        grid.addWidget(self.nlags_spin, 1, 5)

        grid.addWidget(QtWidgets.QLabel("AR-HMM Iters:"), 2, 0)
        self.ar_iters_spin = QtWidgets.QSpinBox()
        self.ar_iters_spin.setRange(5, 500)
        self.ar_iters_spin.setValue(25)
        grid.addWidget(self.ar_iters_spin, 2, 1)

        grid.addWidget(QtWidgets.QLabel("Full SLDS Iters:"), 2, 2)
        self.full_iters_spin = QtWidgets.QSpinBox()
        self.full_iters_spin.setRange(5, 1000)
        self.full_iters_spin.setValue(30)
        grid.addWidget(self.full_iters_spin, 2, 3)

        grid.addWidget(QtWidgets.QLabel("Student-t ν:"), 2, 4)
        self.student_nu_spin = QtWidgets.QDoubleSpinBox()
        self.student_nu_spin.setRange(1.0, 50.0)
        self.student_nu_spin.setValue(5.0)
        grid.addWidget(self.student_nu_spin, 2, 5)

        opts_row = QtWidgets.QHBoxLayout()
        self.fit_full_cb = QtWidgets.QCheckBox(
            "Run Stage-2 Full Student-t SLDS denoising"
        )
        self.fit_full_cb.setChecked(True)
        self.reindex_cb = QtWidgets.QCheckBox("Reindex syllables by usage")
        self.reindex_cb.setChecked(True)
        self.vel_channels_cb = QtWidgets.QCheckBox("Include velocity channels in AR")
        self.vel_channels_cb.setChecked(False)
        self.fit_model_btn = QtWidgets.QPushButton("Fit Keypoint-MoSeq Model")
        self.fit_model_btn.setStyleSheet("font-weight: 600;")
        self.fit_model_btn.clicked.connect(self._run_model_fit)
        opts_row.addWidget(self.fit_full_cb)
        opts_row.addWidget(self.reindex_cb)
        opts_row.addWidget(self.vel_channels_cb)
        opts_row.addStretch(1)
        opts_row.addWidget(self.fit_model_btn)
        grid.addLayout(opts_row, 3, 0, 1, 6)
        lay.addWidget(fit_box)

        self.fit_curve_plot = TrainingCurvePlotWidget(
            title="Keypoint-MoSeq Convergence (Log-Likelihood / frame)",
            empty_text="Click 'Fit Keypoint-MoSeq Model' to watch live AR-HMM and Student-t SLDS convergence.",
        )
        self.fit_curve_plot.setMinimumHeight(210)
        lay.addWidget(self.fit_curve_plot)

        # Apply to New Recordings
        apply_box = QtWidgets.QGroupBox(
            "Apply Saved Model Checkpoint to New Recordings"
        )
        a_grid = QtWidgets.QGridLayout(apply_box)
        a_grid.addWidget(QtWidgets.QLabel("Checkpoint JSON:"), 0, 0)
        self.apply_ckpt_edit = QtWidgets.QLineEdit()
        self.apply_ckpt_edit.setPlaceholderText(
            "Auto-filled after fitting, or browse checkpoint.json"
        )
        browse_ckpt_btn = QtWidgets.QPushButton("Browse…")
        browse_ckpt_btn.clicked.connect(self._browse_apply_checkpoint)
        a_grid.addWidget(self.apply_ckpt_edit, 0, 1)
        a_grid.addWidget(browse_ckpt_btn, 0, 2)

        a_grid.addWidget(QtWidgets.QLabel("New Pose Source:"), 1, 0)
        self.apply_source_edit = QtWidgets.QLineEdit()
        self.apply_source_edit.setPlaceholderText(
            "DLC CSV/H5, SLEAP .slp/.h5, LabelMe folder, or Tracking CSV"
        )
        browse_src_btn = QtWidgets.QPushButton("File…")
        browse_src_btn.clicked.connect(self._browse_apply_source)
        self.apply_run_btn = QtWidgets.QPushButton("Apply Model")
        self.apply_run_btn.clicked.connect(self._run_apply_model)
        a_grid.addWidget(self.apply_source_edit, 1, 1)
        a_grid.addWidget(browse_src_btn, 1, 2)
        a_grid.addWidget(self.apply_run_btn, 1, 3)
        lay.addWidget(apply_box)
        return page

    # ------------------------------------------------------------------
    # Tab 4: Syllables, Trajectories & 3x3 Grid Player
    # ------------------------------------------------------------------
    def _build_syllables_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Recording:"))
        self.rec_select_combo = QtWidgets.QComboBox()
        self.rec_select_combo.currentIndexChanged.connect(self._refresh_usage_ribbon)
        bar.addWidget(self.rec_select_combo)

        bar.addWidget(QtWidgets.QLabel("Min Freq:"))
        self.min_freq_spin = QtWidgets.QDoubleSpinBox()
        self.min_freq_spin.setRange(0.0, 0.5)
        self.min_freq_spin.setSingleStep(0.005)
        self.min_freq_spin.setDecimals(3)
        self.min_freq_spin.setValue(0.005)
        self.min_freq_spin.valueChanged.connect(self._recompute_analysis_sync)
        bar.addWidget(self.min_freq_spin)

        self.auto_name_btn = QtWidgets.QPushButton("Auto-Suggest NBO Names")
        self.auto_name_btn.clicked.connect(self._auto_name_syllables)
        self.merge_syl_btn = QtWidgets.QPushButton("Merge Selected")
        self.merge_syl_btn.setToolTip(
            "Merge 2+ selected syllables into the lowest selected syllable ID"
        )
        self.merge_syl_btn.clicked.connect(self._merge_selected_syllables)
        self.play_grid_btn = QtWidgets.QPushButton("Play / Pause Grid")
        self.play_grid_btn.clicked.connect(self._toggle_grid_playback)
        self.export_grid_btn = QtWidgets.QPushButton("Export Grid Movies…")
        self.export_grid_btn.clicked.connect(self._export_grid_movies_clicked)
        self.promote_events_btn = QtWidgets.QPushButton("Promote to Events CSV…")
        self.promote_events_btn.clicked.connect(self._promote_events_clicked)
        for b in (
            self.auto_name_btn,
            self.merge_syl_btn,
            self.play_grid_btn,
            self.export_grid_btn,
            self.promote_events_btn,
        ):
            bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)

        main_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # Left column: Syllable table + exemplar bouts table
        left_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.syllable_table = QtWidgets.QTableWidget(0, 7)
        self.syllable_table.setHorizontalHeaderLabels(
            ["ID", "Name (Editable)", "NBO ID", "Usage %", "Bouts", "Med ms", "Speed"]
        )
        self.syllable_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.syllable_table.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.syllable_table.horizontalHeader().setStretchLastSection(True)
        self.syllable_table.itemSelectionChanged.connect(
            self._on_syllable_table_selection
        )
        self.syllable_table.itemChanged.connect(self._on_syllable_name_edited)
        left_split.addWidget(self.syllable_table)

        self.bouts_table = QtWidgets.QTableWidget(0, 5)
        self.bouts_table.setHorizontalHeaderLabels(
            ["Recording", "Start", "End", "Dur (ms)", "Speed"]
        )
        self.bouts_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.bouts_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.bouts_table.horizontalHeader().setStretchLastSection(True)
        self.bouts_table.setToolTip(
            "Double-click a bout to jump & replay on the main Annolid canvas"
        )
        self.bouts_table.cellDoubleClicked.connect(self._on_bout_double_clicked)
        left_split.addWidget(self.bouts_table)
        main_split.addWidget(left_split)

        # Right column: Ethogram + Usage bars on top; Trajectory + 3x3 Grid on bottom
        right_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.usage_timeline_canvas = SyllableUsageTimelineCanvas()
        self.usage_timeline_canvas.syllableSelected.connect(self._select_syllable)
        self.usage_timeline_canvas.frameSelected.connect(self.jumpToFrameRequested.emit)
        right_split.addWidget(self.usage_timeline_canvas)

        viz_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.trajectory_canvas = SyllableTrajectoryCanvas()
        self.grid_preview_canvas = SyllableGridPreviewCanvas()
        self.grid_preview_canvas.boutClicked.connect(self._on_grid_bout_clicked)
        viz_split.addWidget(self.trajectory_canvas)
        viz_split.addWidget(self.grid_preview_canvas)
        right_split.addWidget(viz_split)
        main_split.addWidget(right_split)
        main_split.setSizes([420, 620])
        lay.addWidget(main_split, 1)
        return page

    # ------------------------------------------------------------------
    # Tab 5: Dendrogram, Transitions & Group Comparisons
    # ------------------------------------------------------------------
    def _build_analysis_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(6)

        ctrl = QtWidgets.QHBoxLayout()
        ctrl.addWidget(QtWidgets.QLabel("Dendrogram:"))
        self.dend_metric_combo = QtWidgets.QComboBox()
        for m in ("cosine", "euclidean", "correlation"):
            self.dend_metric_combo.addItem(m, m)
        self.dend_metric_combo.currentIndexChanged.connect(
            self._recompute_analysis_sync
        )
        self.dend_linkage_combo = QtWidgets.QComboBox()
        for lk in ("average", "complete", "ward", "single"):
            self.dend_linkage_combo.addItem(lk, lk)
        self.dend_linkage_combo.currentIndexChanged.connect(
            self._recompute_analysis_sync
        )
        ctrl.addWidget(self.dend_metric_combo)
        ctrl.addWidget(self.dend_linkage_combo)

        ctrl.addWidget(QtWidgets.QLabel("Cut:"))
        self.dend_cut_spin = QtWidgets.QDoubleSpinBox()
        self.dend_cut_spin.setRange(0.0, 10.0)
        self.dend_cut_spin.setSingleStep(0.05)
        self.dend_cut_spin.setDecimals(2)
        self.dend_cut_spin.setSpecialValueText("Off")
        self.dend_cut_spin.setValue(0.0)
        self.dend_cut_spin.setToolTip(
            "Dendrogram cut height for previewing and merging similar syllable clusters"
        )
        self.dend_cut_spin.valueChanged.connect(self._on_dendrogram_cut_changed)
        ctrl.addWidget(self.dend_cut_spin)

        self.merge_cut_btn = QtWidgets.QPushButton("Merge Below Cut")
        self.merge_cut_btn.setToolTip(
            "Merge syllables whose dendrogram merge height is at or below the cut threshold"
        )
        self.merge_cut_btn.clicked.connect(self._merge_below_dendrogram_cut)
        ctrl.addWidget(self.merge_cut_btn)

        ctrl.addWidget(QtWidgets.QLabel("Transition View:"))
        self.trans_mode_combo = QtWidgets.QComboBox()
        self.trans_mode_combo.addItem("All Pooled", "__all__")
        self.trans_mode_combo.currentIndexChanged.connect(self._update_transition_view)
        ctrl.addWidget(self.trans_mode_combo)

        ctrl.addWidget(QtWidgets.QLabel("Min P:"))
        self.trans_min_p_spin = QtWidgets.QDoubleSpinBox()
        self.trans_min_p_spin.setRange(0.0, 0.9)
        self.trans_min_p_spin.setSingleStep(0.02)
        self.trans_min_p_spin.setValue(0.08)
        self.trans_min_p_spin.valueChanged.connect(self._update_transition_view)
        ctrl.addWidget(self.trans_min_p_spin)

        ctrl.addWidget(QtWidgets.QLabel("Group Metric:"))
        self.comp_metric_combo = QtWidgets.QComboBox()
        self.comp_metric_combo.addItem("Usage Frequency", "frequency")
        self.comp_metric_combo.addItem("Median Duration (s)", "median_duration_s")
        self.comp_metric_combo.addItem("Mean Speed", "mean_velocity")
        self.comp_metric_combo.currentIndexChanged.connect(
            self._recompute_analysis_sync
        )
        ctrl.addWidget(self.comp_metric_combo)

        self.nonparam_cb = QtWidgets.QCheckBox("Nonparametric")
        self.nonparam_cb.setChecked(True)
        self.nonparam_cb.toggled.connect(self._recompute_analysis_sync)
        ctrl.addWidget(self.nonparam_cb)

        self.recompute_btn = QtWidgets.QPushButton("Recompute")
        self.recompute_btn.clicked.connect(self._recompute_analysis_sync)
        self.export_report_btn = QtWidgets.QPushButton("Export HTML5/CSV Bundle…")
        self.export_report_btn.clicked.connect(self._export_full_bundle_clicked)
        self.open_report_btn = QtWidgets.QPushButton("Open HTML Report")
        self.open_report_btn.setEnabled(False)
        self.open_report_btn.clicked.connect(self._open_html_report_clicked)
        ctrl.addWidget(self.recompute_btn)
        ctrl.addWidget(self.export_report_btn)
        ctrl.addWidget(self.open_report_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        v_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        h_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.dendrogram_canvas = SyllableDendrogramCanvas()
        self.dendrogram_canvas.syllableSelected.connect(self._select_syllable)
        self.transition_canvas = TransitionGraphCanvas()
        self.transition_canvas.syllableSelected.connect(self._select_syllable)
        h_split.addWidget(self.dendrogram_canvas)
        h_split.addWidget(self.transition_canvas)
        v_split.addWidget(h_split)

        self.group_stats_table = QtWidgets.QTableWidget(0, 11)
        self.group_stats_table.setHorizontalHeaderLabels(
            [
                "ID",
                "Label",
                "Comparison",
                "Mean A",
                "Mean B",
                "log2FC",
                "Cohen d",
                "Test",
                "p-value",
                "BH q-value",
                "Sig",
            ]
        )
        self.group_stats_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.group_stats_table.horizontalHeader().setStretchLastSection(True)
        v_split.addWidget(self.group_stats_table)
        lay.addWidget(v_split, 1)
        return page

    # ------------------------------------------------------------------
    # Context, Helpers & Worker Lifecycle
    # ------------------------------------------------------------------
    def select_tab(self, tab_key: str) -> None:
        key = str(tab_key or "setup").strip().lower()
        if key in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(key))

    def apply_owner_context(self) -> None:
        owner = self._owner_window
        if owner is None:
            return
        fps_val = getattr(owner, "fps", None)
        if fps_val:
            try:
                self.fps_spin.setValue(max(1.0, float(fps_val)))
            except (TypeError, ValueError):
                logger.debug("Ignoring non-numeric owner window fps: %r", fps_val)
        if not self.project_dir_edit.text().strip():
            vfile = getattr(owner, "video_file", None)
            ann_dir = getattr(owner, "annotation_dir", None)
            base_dir = (
                Path(str(vfile)).parent / "kpms_project"
                if vfile
                else (
                    Path(str(ann_dir)) / "kpms_project"
                    if ann_dir
                    else Path.home() / "kpms_project"
                )
            )
            self.project_dir_edit.setText(str(base_dir))

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.progress_bar.setVisible(busy)
        self.cancel_btn.setVisible(busy)
        for btn in (
            self.demo_btn,
            self.calibrate_noise_btn,
            self.load_align_btn,
            self.fit_pca_btn,
            self.kappa_scan_btn,
            self.fit_model_btn,
            self.apply_run_btn,
            self.import_kpms_btn,
            self.export_kpms_btn,
        ):
            btn.setEnabled(not busy)
        if message:
            self.status_label.setText(message)

    def _start_worker(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, float]], None], threading.Event], Any
        ],
        *,
        status_message: str,
    ) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Task Running",
                "Another Keypoint-MoSeq task is currently running. Please wait or click Cancel.",
            )
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_busy(True, status_message)
        worker = _KeypointMoSeqWorker(task_name, fn, parent=self)
        worker.progressUpdated.connect(self._on_worker_progress)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_thread_stopped)
        self._active_worker = worker
        worker.start()

    def _cancel_active_task(self) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self.status_label.setText("Cancelling current Keypoint-MoSeq task…")

    def shutdown(self) -> None:
        self._shutting_down = True
        self.grid_preview_canvas.stop()
        worker = self._active_worker
        if worker is not None:
            worker.request_cancel()
            if worker.isRunning():
                worker.wait(2000)
            self._active_worker = None

    @QtCore.Slot()
    def _on_worker_thread_stopped(self) -> None:
        worker = self.sender()
        if worker is self._active_worker:
            self._active_worker = None
        if not self._shutting_down:
            self._set_busy(False)

    @QtCore.Slot(str, int, int, object)
    def _on_worker_progress(
        self, task_name: str, current: int, total: int, metrics: object
    ) -> None:
        if self._shutting_down:
            return
        if total > 0:
            pct = max(0, min(100, int(round((current / float(total)) * 100.0))))
            self.progress_bar.setValue(pct)
        m_dict = metrics if isinstance(metrics, dict) else {}
        if task_name == "fit" and "log_likelihood" in m_dict:
            self._fit_curve_steps.append(int(current))
            self._fit_curve_ll.append(float(m_dict["log_likelihood"]))
            if "active_states" in m_dict:
                self._fit_curve_states.append(float(m_dict["active_states"]))
            self.fit_curve_plot.set_chart_data(
                title=f"Convergence (iter {current}/{total} | states={int(m_dict.get('active_states', 0))})",
                series=[
                    ChartSeries(
                        label="Log-Lik / frame",
                        steps=tuple(self._fit_curve_steps),
                        values=tuple(self._fit_curve_ll),
                        color=series_color(0),
                    )
                ],
                step_unit="iter",
            )
            self.status_label.setText(
                f"Fitting iter {current}/{total}: LL={m_dict['log_likelihood']:.2f}, "
                f"active states={int(m_dict.get('active_states', 0))}"
            )
        elif task_name == "kappa_scan" and "median_duration_ms" in m_dict:
            self.status_label.setText(
                f"Kappa scan {current}/{total}: log10(κ)={m_dict.get('log10_kappa', 0.0):.2f} -> "
                f"median={m_dict['median_duration_ms']:.0f} ms ({int(m_dict.get('active_states', 0))} states)"
            )

    @QtCore.Slot(str, str)
    def _on_worker_failed(self, task_name: str, error: str) -> None:
        if self._shutting_down:
            return
        self._set_busy(False, f"{task_name} failed: {error}")
        QtWidgets.QMessageBox.warning(
            self, "Keypoint-MoSeq Error", f"{task_name} failed:\n\n{error}"
        )

    @QtCore.Slot(str, object)
    def _on_worker_finished(self, task_name: str, result: object) -> None:
        if self._shutting_down:
            return
        self._set_busy(False)
        if task_name == "demo":
            demo = result
            self.project_dir_edit.setText(str(Path(demo.root_dir) / "kpms_run"))
            self._populate_recordings_table(demo.specs)
            self.status_label.setText(
                f"Generated {len(demo.specs)} demo recordings (Control vs Treatment). Aligning…"
            )
            self._run_load_and_align()
        elif task_name == "align":
            self._bundle = result
            self._clear_pca_and_kappa_state()
            self._populate_bodyparts_from_config(self._bundle.config)
            tot_f = sum(r.num_frames for r in self._bundle.recordings)
            self.setup_summary_label.setText(
                f"Loaded {len(self._bundle.recordings)} recording(s), {tot_f:,} total frames, "
                f"{len(self._bundle.config.resolved_use_bodyparts())} bodyparts. Ready for PCA."
            )
            self.status_label.setText("Recordings loaded and egocentrically aligned.")
        elif task_name == "calibrate_noise":
            cal: NoiseCalibrationResult = result
            self._apply_noise_calibration_result(cal)
        elif task_name == "pca":
            self._sync_pca_ui(result)
            self.status_label.setText(
                f"PCA fitted: recommended latent_dim={self._pca.recommended_latent_dim} "
                f"(90% cumulative variance)."
            )
        elif task_name == "kappa_scan":
            if isinstance(result, tuple) and len(result) == 2:
                report, used_pca = result
                if used_pca is not None:
                    self._sync_pca_ui(used_pca)
            else:
                report = result
            self._kappa_report = report
            self.kappa_canvas.set_report(self._kappa_report)
            self.kappa_spin.setValue(self._kappa_report.recommended_kappa)
            self.status_label.setText(
                f"Kappa scan complete: recommended κ={self._kappa_report.recommended_kappa:.3g} "
                f"for target {self._kappa_report.target_duration_ms:.0f} ms."
            )
        elif task_name in ("fit", "apply"):
            outcome: KeypointMoSeqFitOutcome = result
            self._fit_outcome = outcome
            self._results = outcome.results
            if task_name == "fit" and outcome.pca is not None:
                self._sync_pca_ui(outcome.pca)
            self.apply_ckpt_edit.setText(outcome.checkpoint_path)
            self._last_html_report = outcome.artifacts.get("html_report")
            self.open_report_btn.setEnabled(
                bool(self._last_html_report and Path(self._last_html_report).is_file())
            )
            self._refresh_recording_combo()
            self._recompute_analysis_sync()
            self.select_tab("syllables")
            self.status_label.setText(
                f"Model '{outcome.model_name}' ready: {len(outcome.results.all_syllables())} syllables "
                f"across {len(outcome.results.recordings)} recording(s)."
            )
        elif task_name == "import_kpms":
            res, cfg = result
            self._results = res
            if cfg is not None:
                self._populate_bodyparts_from_config(cfg)
            self._refresh_recording_combo()
            self._recompute_analysis_sync()
            self.select_tab("syllables")
            self.status_label.setText(
                f"Imported external Keypoint-MoSeq results: {len(res.recordings)} recording(s), "
                f"{len(res.all_syllables())} syllable(s)."
            )
        elif task_name == "export_kpms":
            exported = result
            self.status_label.setText(
                f"Exported official Keypoint-MoSeq project ({exported['exported_count']} CSVs) -> {exported['project_dir']}"
            )
            QtWidgets.QMessageBox.information(
                self,
                "Official KPMS Project Exported",
                f"Exported {exported['exported_count']} recording(s) to:\n{exported['project_dir']}\n\n"
                f"Runner script:\n{exported['runner_script']}",
            )
        elif task_name == "grid_movies":
            written = result
            self.status_label.setText(
                f"Exported {len(written)} syllable grid movie(s)."
            )
            QtWidgets.QMessageBox.information(
                self,
                "Grid Movies Exported",
                f"Generated {len(written)} syllable grid movie MP4 file(s).",
            )

    # ------------------------------------------------------------------
    # Tab 1 Actions
    # ------------------------------------------------------------------
    def _browse_project_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Keypoint-MoSeq Project Directory",
            self.project_dir_edit.text() or str(Path.home()),
        )
        if d:
            self.project_dir_edit.setText(d)

    def _append_recording_spec(self, spec: RecordingSpec) -> None:
        row = self.recordings_table.rowCount()
        self.recordings_table.insertRow(row)
        vals = (
            spec.name or Path(spec.source).stem,
            spec.group or "default",
            spec.source,
            spec.video_path,
            f"{float(spec.fps or self.fps_spin.value()):.2f}",
        )
        for col, text in enumerate(vals):
            self.recordings_table.setItem(
                row, col, QtWidgets.QTableWidgetItem(str(text))
            )

    def _populate_recordings_table(
        self, specs: Tuple[RecordingSpec, ...] | List[RecordingSpec]
    ) -> None:
        self.recordings_table.setRowCount(0)
        for spec in specs:
            self._append_recording_spec(spec)

    def _collect_recording_specs(self) -> List[RecordingSpec]:
        specs: List[RecordingSpec] = []
        for r in range(self.recordings_table.rowCount()):
            name_item = self.recordings_table.item(r, 0)
            grp_item = self.recordings_table.item(r, 1)
            src_item = self.recordings_table.item(r, 2)
            vid_item = self.recordings_table.item(r, 3)
            fps_item = self.recordings_table.item(r, 4)
            src_txt = src_item.text().strip() if src_item is not None else ""
            if not src_txt:
                continue
            try:
                fps_val = (
                    float(fps_item.text().strip())
                    if fps_item is not None
                    else self.fps_spin.value()
                )
            except ValueError:
                fps_val = self.fps_spin.value()
            specs.append(
                RecordingSpec(
                    source=src_txt,
                    name=name_item.text().strip() if name_item is not None else "",
                    group=grp_item.text().strip()
                    if grp_item is not None
                    else "default",
                    video_path=vid_item.text().strip() if vid_item is not None else "",
                    fps=fps_val,
                )
            )
        return specs

    def _add_pose_files(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Pose Tracking File(s)",
            str(Path.home()),
            "Pose Files (*.csv *.h5 *.slp *.json *.ndjson);;All Files (*)",
        )
        for p in paths:
            self._append_recording_spec(
                RecordingSpec(
                    source=p,
                    name=Path(p).stem,
                    group="default",
                    fps=self.fps_spin.value(),
                )
            )

    def _add_pose_folder(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select LabelMe Annotation Folder", str(Path.home())
        )
        if d:
            self._append_recording_spec(
                RecordingSpec(
                    source=d,
                    name=Path(d).name,
                    group="default",
                    fps=self.fps_spin.value(),
                )
            )

    def _add_open_session_recording(self) -> None:
        owner = self._owner_window
        if owner is None:
            return
        vfile = str(getattr(owner, "video_file", "") or "").strip()
        src = ""
        for attr in ("video_results_folder", "annotation_dir"):
            cand = str(getattr(owner, attr, "") or "").strip()
            if cand and Path(cand).exists():
                src = cand
                break
        if not src and vfile:
            vp = Path(vfile)
            for suf in ("_tracking.csv", "_annotations.ndjson"):
                cand = vp.parent / f"{vp.stem}{suf}"
                if cand.is_file():
                    src = str(cand)
                    break
        if not src:
            QtWidgets.QMessageBox.information(
                self,
                "No Pose Source Found",
                "Could not auto-detect an annotation folder or tracking CSV for the active window.",
            )
            return
        self._append_recording_spec(
            RecordingSpec(
                source=src,
                name=Path(src).stem,
                group="default",
                video_path=vfile,
                fps=self.fps_spin.value(),
            )
        )

    def _load_index_csv_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load index.csv Manifest",
            str(Path.home()),
            "CSV Files (*.csv);;All Files (*)",
        )
        if path:
            specs = load_recordings_from_index_csv(path)
            self._populate_recordings_table(specs)
            self.status_label.setText(
                f"Loaded {len(specs)} recording spec(s) from {Path(path).name}."
            )

    def _remove_selected_recordings(self) -> None:
        rows = sorted(
            {idx.row() for idx in self.recordings_table.selectedIndexes()}, reverse=True
        )
        for r in rows:
            self.recordings_table.removeRow(r)

    def _populate_bodyparts_from_config(self, cfg: KeypointMoSeqConfig) -> None:
        self.bodyparts_list.clear()
        use_set = set(cfg.resolved_use_bodyparts())
        for bp in cfg.bodyparts or cfg.resolved_use_bodyparts():
            item = QtWidgets.QListWidgetItem(bp)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(
                QtCore.Qt.Checked if bp in use_set else QtCore.Qt.Unchecked
            )
            self.bodyparts_list.addItem(item)
        self.anterior_edit.setText(", ".join(cfg.anterior_bodyparts))
        self.posterior_edit.setText(", ".join(cfg.posterior_bodyparts))
        self.fps_spin.setValue(max(1.0, float(cfg.fps or 30.0)))
        self.conf_threshold_spin.setValue(float(cfg.conf_threshold))
        self.outlier_mad_spin.setValue(float(cfg.outlier_scale_factor))
        self._error_slope = float(cfg.error_slope)
        self._error_intercept = float(cfg.error_intercept)

    def _clear_pca_and_kappa_state(self) -> None:
        self._pca = None
        self._kappa_report = None
        self.pca_canvas.set_pca_data(None)
        self.kappa_canvas.set_report(None)

    def _sync_pca_ui(self, pca: KeypointPCAModel) -> None:
        self._pca = pca
        self.latent_dim_spin.setValue(pca.recommended_latent_dim)
        skel = self._bundle.config.skeleton if self._bundle is not None else ()
        self.pca_canvas.set_pca_data(
            pca,
            skeleton=skel,
            selected_dim=pca.recommended_latent_dim,
            pc_index=int(self.pc_mode_combo.currentData() or 0),
        )

    @staticmethod
    def _alignment_signature(cfg: KeypointMoSeqConfig) -> Tuple[Any, ...]:
        return (
            cfg.resolved_use_bodyparts(),
            tuple(cfg.anterior_bodyparts),
            tuple(cfg.posterior_bodyparts),
            round(float(cfg.fps), 6),
            round(float(cfg.conf_threshold), 6),
            round(float(cfg.outlier_scale_factor), 6),
            round(float(cfg.error_slope), 6),
            round(float(cfg.error_intercept), 6),
        )

    def _apply_noise_calibration_result(self, cal: NoiseCalibrationResult) -> None:
        self._error_slope = float(cal.slope)
        self._error_intercept = float(cal.intercept)
        self.conf_threshold_spin.setValue(float(cal.suggested_conf_threshold))
        msg = (
            f"Noise calibrated ({cal.n_points:,} points): slope={cal.slope:.3f}, "
            f"intercept={cal.intercept:.3f}, R²={cal.r_squared:.3f}, "
            f"suggested conf_threshold={cal.suggested_conf_threshold:.2f}."
        )
        self.setup_summary_label.setText(msg)
        self.status_label.setText(msg)

    def _calibrate_noise_clicked(self) -> None:
        gt_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Ground-Truth Pose File (or Cancel for LabelMe Folder)",
            str(Path.home()),
            "Pose Files (*.csv *.h5 *.slp *.json *.ndjson);;All Files (*)",
        )
        if not gt_path:
            gt_path = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select Ground-Truth LabelMe Folder", str(Path.home())
            )
        if not gt_path:
            return
        pred_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Predicted Pose File",
            str(Path(gt_path).parent),
            "Pose Files (*.csv *.h5 *.slp *.json *.ndjson);;All Files (*)",
        )
        if not pred_path:
            return

        def _task(_cb, _cancel):
            return calibrate_keypoint_moseq_noise(gt_path, pred_path)

        self._start_worker(
            "calibrate_noise",
            _task,
            status_message="Calibrating pose noise prior (GT vs predictions)…",
        )

    def _checked_bodyparts(self) -> Tuple[str, ...]:
        bps: List[str] = []
        for i in range(self.bodyparts_list.count()):
            item = self.bodyparts_list.item(i)
            if item is not None and item.checkState() != QtCore.Qt.Unchecked:
                bps.append(item.text().strip())
        return tuple(bps)

    def _auto_detect_orientation(self) -> None:
        bps = self._checked_bodyparts()
        if not bps and self._bundle is not None:
            bps = self._bundle.config.bodyparts
        if len(bps) < 2:
            return
        ant, post = infer_anterior_posterior_bodyparts(bps)
        self.anterior_edit.setText(", ".join(ant))
        self.posterior_edit.setText(", ".join(post))

    def _build_config_from_ui(self) -> Optional[KeypointMoSeqConfig]:
        use_bps = self._checked_bodyparts()
        if len(use_bps) < 2:
            return None
        ant = tuple(
            t.strip() for t in self.anterior_edit.text().split(",") if t.strip()
        )
        post = tuple(
            t.strip() for t in self.posterior_edit.text().split(",") if t.strip()
        )
        all_bps = (
            self._bundle.config.bodyparts
            if self._bundle is not None and self._bundle.config.bodyparts
            else use_bps
        )
        skel = self._bundle.config.skeleton if self._bundle is not None else ()
        return KeypointMoSeqConfig(
            bodyparts=all_bps,
            use_bodyparts=use_bps,
            anterior_bodyparts=ant,
            posterior_bodyparts=post,
            skeleton=skel,
            fps=float(self.fps_spin.value()),
            conf_threshold=float(self.conf_threshold_spin.value()),
            error_slope=float(self._error_slope),
            error_intercept=float(self._error_intercept),
            outlier_scale_factor=float(self.outlier_mad_spin.value()),
            latent_dim=int(self.latent_dim_spin.value()),
            nlags=int(self.nlags_spin.value()),
            num_states=int(self.num_states_spin.value()),
            kappa=float(self.kappa_spin.value()),
            student_t_nu=float(self.student_nu_spin.value()),
            ar_iters=int(self.ar_iters_spin.value()),
            full_iters=int(self.full_iters_spin.value()),
            min_frequency=float(self.min_freq_spin.value()),
            include_velocity_channels=bool(self.vel_channels_cb.isChecked()),
        )

    def _resolve_project_dir(self) -> Path:
        raw = self.project_dir_edit.text().strip()
        if not raw:
            raw = str(Path.home() / "kpms_project")
            self.project_dir_edit.setText(raw)
        return Path(raw).expanduser().resolve()

    def _generate_demo_clicked(self) -> None:
        base = self._resolve_project_dir()
        demo_dir = base / "demo_cohort"

        def _task(_cb, _cancel):
            return generate_keypoint_moseq_demo_dataset(
                demo_dir,
                num_per_group=3,
                frames_per_recording=240,
                fps=30.0,
                render_videos=False,
            )

        self._start_worker(
            "demo", _task, status_message="Generating 2-group mouse pose demo cohort…"
        )

    def _run_load_and_align(self) -> None:
        specs = self._collect_recording_specs()
        if not specs:
            QtWidgets.QMessageBox.information(
                self,
                "No Recordings",
                "Add at least one pose recording (or click Generate Demo Cohort).",
            )
            return
        proj_dir = self._resolve_project_dir()
        cfg = self._build_config_from_ui()
        fps = float(self.fps_spin.value())

        def _task(_cb, _cancel):
            return setup_keypoint_moseq_project(
                proj_dir, specs, config=cfg, default_fps=fps
            )

        self._start_worker(
            "align",
            _task,
            status_message="Loading recordings and running egocentric alignment…",
        )

    # ------------------------------------------------------------------
    # Tab 2 Actions (PCA & Kappa Scan)
    # ------------------------------------------------------------------
    def _on_latent_dim_changed(self, value: int) -> None:
        self.pca_canvas.set_selected_dim(int(value))

    def _on_pc_mode_changed(self) -> None:
        idx = int(self.pc_mode_combo.currentData() or 0)
        self.pca_canvas.set_pc_index(idx)

    def _apply_scanned_kappa(self, kappa_val: float) -> None:
        self.kappa_spin.setValue(float(kappa_val))
        self.status_label.setText(
            f"Applied scanned κ = {kappa_val:.3g} to Model Fit tab."
        )

    def _run_pca(self) -> None:
        if self._bundle is None:
            QtWidgets.QMessageBox.information(
                self,
                "Load Recordings First",
                "Load & align recordings on Tab 1 before fitting PCA.",
            )
            return
        bundle = self._bundle
        ui_cfg = self._build_config_from_ui()
        needs_realign = ui_cfg is not None and (
            self._alignment_signature(ui_cfg)
            != self._alignment_signature(bundle.config)
        )

        def _task(_cb, _cancel):
            if needs_realign and ui_cfg is not None:
                realign_keypoint_moseq_bundle(bundle, ui_cfg)
            return run_keypoint_moseq_pca(bundle)

        self._start_worker(
            "pca", _task, status_message="Fitting egocentric posture PCA…"
        )

    def _run_kappa_scan(self) -> None:
        if self._bundle is None:
            QtWidgets.QMessageBox.information(
                self, "Load Recordings First", "Load & align recordings on Tab 1 first."
            )
            return
        bundle = self._bundle
        pca = self._pca
        cfg = self._build_config_from_ui()
        needs_realign = cfg is not None and (
            self._alignment_signature(cfg) != self._alignment_signature(bundle.config)
        )
        if cfg is not None and not needs_realign:
            bundle.config = cfg
        k_lo = float(self.kappa_min_spin.value())
        k_hi = max(k_lo + 0.5, float(self.kappa_max_spin.value()))
        steps = int(self.kappa_steps_spin.value())
        target_ms = float(self.target_dur_spin.value())

        def _task(cb, cancel):
            active_pca = pca
            if needs_realign and cfg is not None:
                realign_keypoint_moseq_bundle(bundle, cfg)
                active_pca = None
            if active_pca is None:
                active_pca = run_keypoint_moseq_pca(bundle)
            report = run_keypoint_moseq_kappa_scan(
                bundle,
                active_pca,
                min_log10_kappa=k_lo,
                max_log10_kappa=k_hi,
                num_steps=steps,
                target_duration_ms=target_ms,
                progress_callback=cb,
                cancel_event=cancel,
            )
            return report, active_pca

        self._start_worker(
            "kappa_scan", _task, status_message="Running logarithmic kappa scan…"
        )

    # ------------------------------------------------------------------
    # Tab 3 Actions (Model Fit & Apply)
    # ------------------------------------------------------------------
    def _run_model_fit(self) -> None:
        if self._bundle is None:
            QtWidgets.QMessageBox.information(
                self,
                "Load Recordings First",
                "Load & align recordings on Tab 1 before fitting.",
            )
            return
        bundle = self._bundle
        cfg = self._build_config_from_ui()
        needs_realign = cfg is not None and (
            self._alignment_signature(cfg) != self._alignment_signature(bundle.config)
        )
        if cfg is not None and not needs_realign:
            bundle.config = cfg
        elif cfg is None:
            bundle.config.latent_dim = int(self.latent_dim_spin.value())
            bundle.config.num_states = int(self.num_states_spin.value())
            bundle.config.kappa = float(self.kappa_spin.value())
            bundle.config.nlags = int(self.nlags_spin.value())
            bundle.config.ar_iters = int(self.ar_iters_spin.value())
            bundle.config.full_iters = int(self.full_iters_spin.value())
            bundle.config.student_t_nu = float(self.student_nu_spin.value())
            bundle.config.include_velocity_channels = bool(
                self.vel_channels_cb.isChecked()
            )

        pca = None if needs_realign else self._pca
        model_name = self.model_name_edit.text().strip() or "model_1"
        engine = str(self.engine_combo.currentData() or "native")
        fit_full = bool(self.fit_full_cb.isChecked())
        reindex = bool(self.reindex_cb.isChecked())

        self._fit_curve_steps = []
        self._fit_curve_ll = []
        self._fit_curve_states = []

        def _task(cb, cancel):
            if needs_realign and cfg is not None:
                realign_keypoint_moseq_bundle(bundle, cfg)
            return run_keypoint_moseq_fit(
                bundle,
                pca,
                model_name=model_name,
                engine=engine,
                fit_full=fit_full,
                reindex=reindex,
                progress_callback=cb,
                cancel_event=cancel,
            )

        self._start_worker(
            "fit", _task, status_message=f"Fitting Keypoint-MoSeq ({engine})…"
        )

    def _browse_apply_checkpoint(self) -> None:
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Keypoint-MoSeq Checkpoint",
            str(self._resolve_project_dir()),
            "JSON (*.json);;All Files (*)",
        )
        if p:
            self.apply_ckpt_edit.setText(p)

    def _browse_apply_source(self) -> None:
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select New Pose Recording",
            str(Path.home()),
            "Pose Files (*.csv *.h5 *.slp *.json);;All Files (*)",
        )
        if p:
            self.apply_source_edit.setText(p)

    def _run_apply_model(self) -> None:
        ckpt = self.apply_ckpt_edit.text().strip()
        src = self.apply_source_edit.text().strip()
        if not ckpt or not src:
            QtWidgets.QMessageBox.information(
                self,
                "Missing Inputs",
                "Select both a saved checkpoint.json and a new pose recording.",
            )
            return
        out_dir = self._resolve_project_dir() / "applied_results"
        fps = float(self.fps_spin.value())

        def _task(cb, cancel):
            return apply_keypoint_moseq_to_new(
                ckpt,
                [src],
                out_dir,
                default_fps=fps,
                progress_callback=cb,
                cancel_event=cancel,
            )

        self._start_worker(
            "apply",
            _task,
            status_message="Applying saved Keypoint-MoSeq model to new data…",
        )

    # ------------------------------------------------------------------
    # Tab 4 & 5 Actions (Syllables, Naming, Merging, Dendrogram, Stats)
    # ------------------------------------------------------------------
    def _refresh_recording_combo(self) -> None:
        self.rec_select_combo.blockSignals(True)
        self.rec_select_combo.clear()
        if self._results is not None:
            for name in self._results.recordings.keys():
                self.rec_select_combo.addItem(name, name)
        self.rec_select_combo.blockSignals(False)

    def _recompute_analysis_sync(self) -> None:
        if self._results is None:
            return
        min_freq = float(self.min_freq_spin.value())
        metric = str(self.dend_metric_combo.currentData() or "cosine")
        linkage = str(self.dend_linkage_combo.currentData() or "average")
        comp_metric = str(self.comp_metric_combo.currentData() or "frequency")
        nonparam = bool(self.nonparam_cb.isChecked())

        self._analysis = run_keypoint_moseq_analysis(
            self._results,
            min_frequency=min_freq,
            dendrogram_metric=metric,
            dendrogram_linkage=linkage,
            comparison_metric=comp_metric,
            nonparametric=nonparam,
        )
        self._populate_syllable_table()
        self._refresh_usage_ribbon()
        max_d = max(
            (mg.distance for mg in self._analysis.dendrogram.merges), default=2.0
        )
        self.dend_cut_spin.blockSignals(True)
        self.dend_cut_spin.setMaximum(max(2.0, round(max_d * 1.15, 2)))
        self.dend_cut_spin.blockSignals(False)
        cut_val = float(self.dend_cut_spin.value())
        self.dendrogram_canvas.set_dendrogram(
            self._analysis.dendrogram,
            cut_threshold=cut_val if cut_val > 0.0 else None,
        )

        # Populate transition mode selector
        prev_mode = str(self.trans_mode_combo.currentData() or "__all__")
        self.trans_mode_combo.blockSignals(True)
        self.trans_mode_combo.clear()
        self.trans_mode_combo.addItem("All Pooled", "__all__")
        for g in sorted(self._analysis.transitions.by_group_probs.keys()):
            self.trans_mode_combo.addItem(f"Group: {g}", g)
        for d_key in sorted(self._analysis.transitions.group_diff_probs.keys()):
            self.trans_mode_combo.addItem(f"Diff: {d_key}", d_key)
        idx = self.trans_mode_combo.findData(prev_mode)
        if idx >= 0:
            self.trans_mode_combo.setCurrentIndex(idx)
        self.trans_mode_combo.blockSignals(False)
        self._update_transition_view()
        self._populate_group_stats_table()

        # Select top syllable if none selected
        if self._analysis.stats_pooled:
            target = (
                self._selected_syllable
                if self._selected_syllable
                in {r.syllable for r in self._analysis.stats_pooled}
                else self._analysis.stats_pooled[0].syllable
            )
            self._select_syllable(target)

    def _populate_syllable_table(self) -> None:
        self._updating_syl_table = True
        try:
            self.syllable_table.setRowCount(0)
            if self._analysis is None or self._results is None:
                return
            for row_idx, r in enumerate(self._analysis.stats_pooled):
                self.syllable_table.insertRow(row_idx)
                info = self._results.syllable_labels.get(r.syllable)
                nbo_id = info.nbo_id if info is not None else ""
                cells = (
                    (str(r.syllable), False),
                    (r.label, True),
                    (nbo_id, False),
                    (f"{r.frequency * 100.0:.2f}%", False),
                    (str(r.bout_count), False),
                    (f"{r.median_duration_s * 1000.0:.0f}", False),
                    (f"{r.mean_velocity:.1f}", False),
                )
                for col, (txt, editable) in enumerate(cells):
                    item = QtWidgets.QTableWidgetItem(txt)
                    item.setData(QtCore.Qt.UserRole, int(r.syllable))
                    if not editable:
                        item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                    self.syllable_table.setItem(row_idx, col, item)
        finally:
            self._updating_syl_table = False

    def _refresh_usage_ribbon(self) -> None:
        if self._results is None or self._analysis is None:
            return
        rec_name = str(self.rec_select_combo.currentData() or "")
        rec = self._results.recordings.get(rec_name)
        if rec is None and self._results.recordings:
            rec = next(iter(self._results.recordings.values()))
        if rec is None:
            return
        self.usage_timeline_canvas.set_data(
            recording_name=rec.name,
            frames=rec.frames,
            syllable_seq=rec.syllable,
            stats_rows=self._analysis.stats_pooled,
            selected_syllable=self._selected_syllable,
        )

    def _select_syllable(self, syllable_id: int) -> None:
        self._selected_syllable = int(syllable_id)
        self.usage_timeline_canvas.set_selected_syllable(self._selected_syllable)
        if self._analysis is not None:
            self.trajectory_canvas.set_profile(
                self._analysis.trajectories.get(self._selected_syllable)
            )
        if self._results is not None:
            all_bouts = extract_syllable_bouts(self._results)
            syl_bouts = sorted(
                [b for b in all_bouts if b.syllable == self._selected_syllable],
                key=lambda b: -b.frame_count,
            )
            self._current_bouts_for_syl = syl_bouts
            self.grid_preview_canvas.set_syllable_bouts(self._results, syl_bouts[:9])
            self.bouts_table.setRowCount(0)
            for idx, b in enumerate(syl_bouts[:40]):
                self.bouts_table.insertRow(idx)
                vals = (
                    b.recording,
                    str(b.start_frame),
                    str(b.end_frame),
                    f"{b.duration_s * 1000.0:.0f}",
                    f"{b.mean_velocity:.1f}",
                )
                for col, txt in enumerate(vals):
                    item = QtWidgets.QTableWidgetItem(txt)
                    item.setData(QtCore.Qt.UserRole, (b.start_frame, b.end_frame))
                    self.bouts_table.setItem(idx, col, item)

    def _on_syllable_table_selection(self) -> None:
        rows = self.syllable_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.syllable_table.item(rows[0].row(), 0)
        if item is not None:
            syl = item.data(QtCore.Qt.UserRole)
            if syl is not None:
                self._select_syllable(int(syl))

    def _on_syllable_name_edited(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._updating_syl_table or self._results is None or item.column() != 1:
            return
        syl_data = item.data(QtCore.Qt.UserRole)
        if syl_data is None:
            return
        syl = int(syl_data)
        new_name = item.text().strip()
        existing = self._results.syllable_labels.get(syl) or SyllableLabelInfo(
            syllable=syl
        )
        existing.name = new_name
        self._results.syllable_labels[syl] = existing
        self._persist_syllable_info_if_model_dir()
        self._recompute_analysis_sync()

    def _persist_syllable_info_if_model_dir(self) -> None:
        if self._results is None or self._fit_outcome is None:
            return
        model_dir = Path(self._fit_outcome.model_dir)
        if model_dir.is_dir():
            try:
                save_syllable_info_json(self._results, model_dir / "syllable_info.json")
            except OSError as exc:
                logger.warning("Failed to persist syllable_info.json: %s", exc)

    def _on_bout_double_clicked(self, row: int, _col: int) -> None:
        item = self.bouts_table.item(row, 0)
        if item is None:
            return
        span = item.data(QtCore.Qt.UserRole)
        if isinstance(span, tuple) and len(span) == 2:
            self.jumpToFrameRequested.emit(int(span[0]))
            self.replayBoutRequested.emit(int(span[0]), int(span[1]))

    def _on_grid_bout_clicked(self, _rec: str, start_f: int, end_f: int) -> None:
        self.jumpToFrameRequested.emit(int(start_f))
        self.replayBoutRequested.emit(int(start_f), int(end_f))

    def _toggle_grid_playback(self) -> None:
        playing = self.grid_preview_canvas.toggle_play()
        self.play_grid_btn.setText("Pause Grid" if playing else "Play / Pause Grid")

    def _auto_name_syllables(self) -> None:
        if self._results is None:
            return
        self._results.syllable_labels = auto_suggest_syllable_names(
            self._results, min_frequency=float(self.min_freq_spin.value())
        )
        self._persist_syllable_info_if_model_dir()
        self._recompute_analysis_sync()
        self.status_label.setText(
            "Suggested kinematic + NBO ontology labels for discovered syllables."
        )

    def _merge_selected_syllables(self) -> None:
        if self._results is None:
            return
        sel_rows = sorted({idx.row() for idx in self.syllable_table.selectedIndexes()})
        syl_ids: List[int] = []
        for r in sel_rows:
            item = self.syllable_table.item(r, 0)
            if item is not None and item.data(QtCore.Qt.UserRole) is not None:
                syl_ids.append(int(item.data(QtCore.Qt.UserRole)))
        syl_ids = sorted(set(syl_ids))
        if len(syl_ids) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Select Multiple Syllables",
                "Select 2 or more syllable rows to merge them.",
            )
            return
        target = syl_ids[0]
        merge_map = {s: target for s in syl_ids[1:]}
        self._results = merge_syllables_in_results(self._results, merge_map)
        self._persist_syllable_info_if_model_dir()
        self._recompute_analysis_sync()
        self.status_label.setText(
            f"Merged syllables {syl_ids[1:]} into Syllable {target}."
        )

    def _on_dendrogram_cut_changed(self, value: float) -> None:
        self.dendrogram_canvas.set_cut_threshold(
            float(value) if float(value) > 0.0 else None
        )

    def _merge_below_dendrogram_cut(self) -> None:
        if self._results is None or self._analysis is None:
            return
        threshold = float(self.dend_cut_spin.value())
        if threshold <= 0.0:
            QtWidgets.QMessageBox.information(
                self,
                "Set Dendrogram Cut Height",
                "Set the Dendrogram Cut spinbox above 0.00 to choose which similar syllables to merge.",
            )
            return
        clusters = self._analysis.dendrogram.cut_clusters(threshold)
        by_cid: Dict[int, List[int]] = {}
        for syl, cid in clusters.items():
            by_cid.setdefault(int(cid), []).append(int(syl))
        merge_map: Dict[int, int] = {}
        merged_groups = 0
        for members in by_cid.values():
            if len(members) >= 2:
                members_sorted = sorted(members)
                target = members_sorted[0]
                for src_syl in members_sorted[1:]:
                    merge_map[src_syl] = target
                merged_groups += 1
        if not merge_map:
            self.status_label.setText(
                f"No syllables fall below dendrogram cut height {threshold:.2f}."
            )
            return
        self._results = merge_syllables_in_results(self._results, merge_map)
        self._persist_syllable_info_if_model_dir()
        self._recompute_analysis_sync()
        self.status_label.setText(
            f"Merged {len(merge_map)} syllable(s) across {merged_groups} cluster(s) below cut {threshold:.2f}."
        )

    def _open_html_report_clicked(self) -> None:
        if not self._last_html_report or not Path(self._last_html_report).is_file():
            QtWidgets.QMessageBox.information(
                self,
                "No HTML Report Yet",
                "Fit a model or click 'Export HTML5/CSV Bundle…' first to generate the HTML report.",
            )
            return
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(Path(self._last_html_report).resolve()))
        )

    def _export_grid_movies_clicked(self) -> None:
        if self._results is None:
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder for Grid Movies",
            str(self._resolve_project_dir()),
        )
        if not out_dir:
            return
        results = self._results

        def _task(_cb, _cancel):
            return generate_syllable_grid_movies(results, out_dir)

        self._start_worker(
            "grid_movies", _task, status_message="Rendering syllable grid movie MP4s…"
        )

    def _promote_events_clicked(self) -> None:
        if self._results is None:
            return
        out_csv, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Syllables to Annolid/BORIS Events CSV",
            str(self._resolve_project_dir() / "keypoint_moseq_events.csv"),
            "CSV Files (*.csv)",
        )
        if not out_csv:
            return
        saved = promote_syllables_to_events_csv(self._results, out_csv)
        self.status_label.setText(f"Exported syllable events CSV -> {saved}")

    def _update_transition_view(self) -> None:
        if self._analysis is None:
            return
        mode = str(self.trans_mode_combo.currentData() or "__all__")
        min_p = float(self.trans_min_p_spin.value())
        self.transition_canvas.set_transitions(
            self._analysis.transitions, mode_key=mode, min_prob=min_p
        )

    def _populate_group_stats_table(self) -> None:
        self.group_stats_table.setRowCount(0)
        if self._analysis is None:
            return
        for idx, c in enumerate(self._analysis.comparisons):
            self.group_stats_table.insertRow(idx)
            vals = (
                str(c.syllable),
                c.label,
                f"{c.group_a} vs {c.group_b}",
                f"{c.mean_a:.4f}",
                f"{c.mean_b:.4f}",
                f"{c.log2_fc:+.2f}",
                f"{c.cohens_d:+.2f}",
                c.test_name,
                f"{c.p_value:.4g}",
                f"{c.q_value_bh:.4g}",
                "*" if c.significant else "ns",
            )
            for col, txt in enumerate(vals):
                self.group_stats_table.setItem(
                    idx, col, QtWidgets.QTableWidgetItem(txt)
                )

    def _export_full_bundle_clicked(self) -> None:
        if self._results is None:
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder for HTML5/SVG Report & CSVs",
            str(self._resolve_project_dir()),
        )
        if not out_dir:
            return
        cfg = self._bundle.config if self._bundle is not None else None
        artifacts = save_results_bundle(
            self._results,
            out_dir,
            config=cfg,
            min_frequency=float(self.min_freq_spin.value()),
            write_h5=True,
        )
        self._last_html_report = artifacts.get("html_report")
        self.open_report_btn.setEnabled(
            bool(self._last_html_report and Path(self._last_html_report).is_file())
        )
        self.status_label.setText(f"Exported full Keypoint-MoSeq bundle -> {out_dir}")
        QtWidgets.QMessageBox.information(
            self,
            "Keypoint-MoSeq Report Exported",
            f"Saved CSVs, SVGs, and HTML5 report to:\n{out_dir}",
        )

    def _import_external_kpms_clicked(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Keypoint-MoSeq Model / Results Folder", str(Path.home())
        )
        if not path:
            return
        fps = float(self.fps_spin.value())

        def _task(_cb, _cancel):
            return import_external_kpms_project(path, fps=fps)

        self._start_worker(
            "import_kpms",
            _task,
            status_message="Importing external Keypoint-MoSeq results…",
        )

    def _export_official_kpms_clicked(self) -> None:
        specs = self._collect_recording_specs()
        if not specs:
            QtWidgets.QMessageBox.information(
                self, "No Recordings", "Add pose recordings on Tab 1 before exporting."
            )
            return
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder for Official Keypoint-MoSeq Project",
            str(self._resolve_project_dir()),
        )
        if not out_dir:
            return
        cfg = self._build_config_from_ui()
        fps = float(self.fps_spin.value())

        def _task(_cb, _cancel):
            return export_to_external_kpms_project(
                specs, out_dir, config=cfg, default_fps=fps
            )

        self._start_worker(
            "export_kpms",
            _task,
            status_message="Exporting official Keypoint-MoSeq project…",
        )


class KeypointMoSeqStudioDialog(QtWidgets.QDialog):
    """Non-modal dialog hosting ``KeypointMoSeqStudioWidget``."""

    jumpToFrameRequested = QtCore.Signal(int)
    replayBoutRequested = QtCore.Signal(int, int)
    openDirectoryRequested = QtCore.Signal(str)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "setup",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid — Keypoint-MoSeq Studio")
        self.setModal(False)
        self.resize(1120, 760)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.studio = KeypointMoSeqStudioWidget(
            owner_window=owner_window, initial_tab=initial_tab, parent=self
        )
        self.studio.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        self.studio.replayBoutRequested.connect(self.replayBoutRequested.emit)
        self.studio.openDirectoryRequested.connect(self.openDirectoryRequested.emit)
        lay.addWidget(self.studio)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.studio.shutdown()
        super().closeEvent(event)
