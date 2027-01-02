"""Unified Annolid Simulation Studio GUI dialog.

Provides a cohesive 4-tab non-modal studio for launching, inspecting, and comparing all
Annolid simulations:
  1. MuJoCo Mouse Studio (6 closed-loop neuroscience assays, 3 strains, Blender skin,
     split-screen video/contact sheet preview, live ethogram timeline, and native 3D viewer)
  2. Multi-Species & Interactive 3D Simulators (Three.js Mouse, Fly-Brain Mouse,
     Rat NCAP, FlyBody, Sim-to-Real Studio)
  3. Pose-to-Simulation Replay (Mouse MuJoCo, FlyBody, Rat NCAP, Identity + 1-click
     mapping template generator)
  4. Run History & Comparison (auto-discovered saved runs, metrics comparison, quick open)
"""

from __future__ import annotations

import html
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import (
    StudioTaskThread,
    retire_worker_thread,
    safe_single_shot,
)
from annolid.gui.widgets.simulation_studio_widgets import (
    EthogramTimelineWidget,
    SimulationPreviewWidget,
)
from annolid.services.digital_twin_assets import (
    ensure_digital_twin_pack,
    get_digital_twin_pack_status,
)
from annolid.services.simulation_studio import (
    FLYBODY_BEHAVIORS,
    MOUSE_CAMERA_PRESETS,
    MOUSE_CONTROLLER_DISPLAY_NAMES,
    MOUSE_STRAIN_DISPLAY_NAMES,
    MOUSE_TASK_DESCRIPTIONS,
    MOUSE_TASK_DISPLAY_NAMES,
    MOUSE_TASK_READOUT_HINTS,
    POSE_REPLAY_BACKENDS,
    SIMULATOR_CATALOG,
    SUPPORTED_MOUSE_CONTROLLERS,
    SUPPORTED_MOUSE_STRAINS,
    SUPPORTED_MOUSE_TASKS,
    MouseSimulationRunSummary,
    MouseSimulationStudioRequest,
    SimulationRuntimeStatus,
    build_blender_export_assets_command,
    build_live_mouse_mujoco_viewer_command,
    default_mouse_sim_output_dir,
    discover_default_blender_asset_dir,
    discover_simulation_runs,
    generate_mapping_template_file,
    inspect_blender_asset_dir,
    probe_simulation_runtimes,
    run_mouse_mujoco_studio_batch,
    summarize_key_assay_readout,
)
from annolid.simulation import (
    SimulationRunRequest,
    build_default_output_path,
    run_simulation_workflow,
)
from annolid.utils.coerce import safe_float, safe_int
from annolid.utils.logger import logger

_TAB_KEY_TO_INDEX: Dict[str, int] = {
    "mouse_mujoco": 0,
    "mouse": 0,
    "simulators": 1,
    "interactive": 1,
    "pose_replay": 2,
    "replay": 2,
    "history": 3,
    "compare": 3,
}


_SimulationTaskWorker = StudioTaskThread


def _badge_style(state: str) -> str:
    palette = {
        "ready": ("#14532d", "#dcfce7", "#22c55e"),
        "warn": ("#78350f", "#fef3c7", "#f59e0b"),
        "missing": ("#7f1d1d", "#fee2e2", "#ef4444"),
        "info": ("#1e3a5f", "#dbeafe", "#3b82f6"),
    }
    bg, fg, border = palette.get(state, palette["info"])
    return (
        f"QLabel {{ background-color: {bg}; color: {fg}; "
        f"border: 1px solid {border}; border-radius: 9px; "
        f"padding: 2px 9px; font-size: 11px; font-weight: 600; }}"
    )


def _format_metric_value(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, list):
        return ", ".join(_format_metric_value(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_format_metric_value(v)}" for k, v in value.items())
    if value is None:
        return "—"
    return str(value)


class SimulationStudioDialog(QtWidgets.QDialog):
    """Unified Simulation Studio for MuJoCo Mouse, Rat NCAP, FlyBody & 3D replay."""

    openSimulationInViewerRequested = QtCore.Signal(str)
    openVideoInAppRequested = QtCore.Signal(str)
    openThreejsExampleRequested = QtCore.Signal(str)
    runLiveFlybodyRequested = QtCore.Signal(str)
    openFlybodyStatusRequested = QtCore.Signal()
    installFlybodyRequested = QtCore.Signal()
    openRatNcapStatusRequested = QtCore.Signal()
    openSim2RealRequested = QtCore.Signal()

    def __init__(
        self,
        *,
        initial_tab: str = "mouse_mujoco",
        initial_output_dir: Optional[str | Path] = None,
        initial_mesh_dir: Optional[str | Path] = None,
        initial_pose_input: Optional[str | Path] = None,
        flybody_status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        run_mouse_batch_fn: Optional[
            Callable[..., List[MouseSimulationRunSummary]]
        ] = None,
        run_pose_workflow_fn: Optional[Callable[..., Any]] = None,
        ensure_pack_fn: Optional[Callable[..., Path]] = None,
        auto_probe_external: bool = True,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Annolid Simulation Studio"))
        self.resize(1220, 800)

        self._flybody_status_fn = flybody_status_fn
        self._run_mouse_batch_fn = run_mouse_batch_fn or run_mouse_mujoco_studio_batch
        self._run_pose_workflow_fn = run_pose_workflow_fn or run_simulation_workflow
        self._ensure_pack_fn = ensure_pack_fn or ensure_digital_twin_pack
        self._auto_probe_external = bool(auto_probe_external)

        self._worker: Optional[_SimulationTaskWorker] = None
        self._active_workers: List[_SimulationTaskWorker] = []
        self._viewer_processes: List[QtCore.QProcess] = []
        self._busy_buttons: List[QtWidgets.QAbstractButton] = []
        self._current_run: Optional[MouseSimulationRunSummary] = None
        self._history_runs: List[MouseSimulationRunSummary] = []
        self._runtime_status: SimulationRuntimeStatus = SimulationRuntimeStatus()
        self._external_probe_pending: bool = bool(self._auto_probe_external)
        self._probe_in_flight: bool = False

        self._build_ui()

        out_dir = (
            Path(initial_output_dir).expanduser()
            if initial_output_dir
            else default_mouse_sim_output_dir()
        )
        self.mouse_out_dir_edit.setText(str(out_dir))

        mesh_dir = (
            Path(initial_mesh_dir).expanduser()
            if initial_mesh_dir
            else discover_default_blender_asset_dir()
        )
        if mesh_dir is not None:
            self.mouse_mesh_dir_edit.blockSignals(True)
            self.mouse_mesh_dir_edit.setText(str(mesh_dir))
            self.mouse_mesh_dir_edit.blockSignals(False)

        if initial_pose_input:
            self.replay_input_edit.setText(str(initial_pose_input))

        self._on_task_selection_changed()
        if self._external_probe_pending:
            # Avoid blocking the UI thread with external subprocess probes during __init__.
            self.refresh_runtime_status(include_external=False)
        else:
            self.refresh_runtime_status(include_external=self._auto_probe_external)
        self.refresh_history(select_latest_if_empty=True)
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------ #
    # Public Helpers
    # ------------------------------------------------------------------ #

    def select_tab(self, tab_key: str) -> None:
        idx = _TAB_KEY_TO_INDEX.get(str(tab_key or "").strip().lower(), 0)
        if 0 <= idx < self.tabs.count():
            self.tabs.setCurrentIndex(idx)

    def set_pose_input(self, path: str | Path) -> None:
        if path:
            self.replay_input_edit.setText(str(path))

    def build_mouse_request_from_ui(self) -> MouseSimulationStudioRequest:
        """Build a typed MouseSimulationStudioRequest from current UI controls."""
        item = self.task_list.currentItem()
        task = str(item.data(QtCore.Qt.UserRole) if item is not None else "open_field")
        cam_idx = max(0, self.camera_combo.currentIndex())
        _cam_label, cam_name, split_overhead = MOUSE_CAMERA_PRESETS[
            min(cam_idx, len(MOUSE_CAMERA_PRESETS) - 1)
        ]
        ctrl_hz = max(10, int(self.control_fps_spin.value()))
        return MouseSimulationStudioRequest(
            task=task,
            strain=str(self.strain_combo.currentData() or "agouti"),
            partner_strain=str(self.partner_strain_combo.currentData() or "balbc"),
            duration_sec=float(self.duration_spin.value()),
            control_dt=1.0 / float(ctrl_hz),
            seed=int(self.seed_spin.value()),
            mesh_dir=self.mouse_mesh_dir_edit.text().strip() or None,
            out_dir=self.mouse_out_dir_edit.text().strip()
            or str(default_mouse_sim_output_dir()),
            render_video=bool(self.render_video_box.isChecked()),
            camera=cam_name,
            split_overhead=bool(split_overhead),
            video_fps=25,
            export_boris_csv=bool(self.export_boris_box.isChecked()),
            export_annolid_ndjson=bool(self.export_ndjson_box.isChecked()),
            export_mjcf_xml=bool(self.export_mjcf_box.isChecked()),
            auto_download_assets=bool(self.auto_download_assets_box.isChecked()),
            controller_mode=str(self.controller_combo.currentData() or "heuristic"),
        )

    # ------------------------------------------------------------------ #
    # Top-Level Layout
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        root.addLayout(self._build_header_bar())

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(
            self._build_mouse_studio_tab(), self.tr("1. MuJoCo Mouse Studio")
        )
        self.tabs.addTab(
            self._build_interactive_simulators_tab(),
            self.tr("2. Multi-Species && 3D Simulators"),
        )
        self.tabs.addTab(
            self._build_pose_replay_tab(),
            self.tr("3. Pose-to-Sim Replay"),
        )
        self.tabs.addTab(
            self._build_history_tab(),
            self.tr("4. Run History && Compare"),
        )
        root.addWidget(self.tabs, 1)

        root.addLayout(self._build_footer_bar())

    def _build_header_bar(self) -> QtWidgets.QHBoxLayout:
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(10)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        title = QtWidgets.QLabel(self.tr("Annolid Simulation Studio"), self)
        tf = title.font()
        tf.setPointSize(max(14, tf.pointSize() + 3))
        tf.setBold(True)
        title.setFont(tf)
        subtitle = QtWidgets.QLabel(
            self.tr(
                "Run physically simulated MuJoCo mouse assays, launch interactive 3D species "
                "simulators, replay tracked poses, and compare quantitative ethograms."
            ),
            self,
        )
        subtitle.setWordWrap(True)
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)

        badges_col = QtWidgets.QHBoxLayout()
        badges_col.setSpacing(6)
        self.mujoco_badge = QtWidgets.QLabel(self.tr("MuJoCo: checking…"), self)
        self.skin_badge = QtWidgets.QLabel(self.tr("Blender Skin: checking…"), self)
        self.rat_badge = QtWidgets.QLabel(self.tr("Rat NCAP: ready"), self)
        self.flybody_badge = QtWidgets.QLabel(self.tr("FlyBody: checking…"), self)
        for badge in (
            self.mujoco_badge,
            self.skin_badge,
            self.rat_badge,
            self.flybody_badge,
        ):
            badge.setStyleSheet(_badge_style("info"))
            badge.setSizePolicy(
                QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed
            )
            badge.setAlignment(QtCore.Qt.AlignCenter)
            badges_col.addWidget(badge, 0, QtCore.Qt.AlignVCenter)

        self.refresh_status_btn = QtWidgets.QPushButton(self.tr("Refresh"), self)
        self.refresh_status_btn.clicked.connect(
            lambda: self._probe_external_runtime_async(force_refresh=True)
        )
        badges_col.addWidget(self.refresh_status_btn, 0, QtCore.Qt.AlignVCenter)
        header.addLayout(badges_col)
        return header

    def _build_footer_bar(self) -> QtWidgets.QHBoxLayout:
        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(8)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.status_label = QtWidgets.QLabel(self.tr("Ready"), self)
        self.cancel_btn = QtWidgets.QPushButton(self.tr("Stop"), self)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        close_btn = QtWidgets.QPushButton(self.tr("Close"), self)
        close_btn.clicked.connect(self.close)
        footer.addWidget(self.progress_bar, 2)
        footer.addWidget(self.status_label, 3)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(close_btn)
        return footer

    # ------------------------------------------------------------------ #
    # Tab 1: MuJoCo Mouse Behavior Studio
    # ------------------------------------------------------------------ #

    def _build_mouse_studio_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        outer = QtWidgets.QHBoxLayout(page)
        outer.setContentsMargins(6, 6, 6, 6)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, page)
        splitter.addWidget(self._build_mouse_controls_pane(splitter))
        splitter.addWidget(self._build_mouse_results_pane(splitter))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([410, 770])
        outer.addWidget(splitter, 1)
        return page

    def _build_mouse_controls_pane(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget(parent)
        panel.setMinimumWidth(375)
        panel_lay = QtWidgets.QVBoxLayout(panel)
        panel_lay.setContentsMargins(0, 0, 0, 0)
        panel_lay.setSpacing(6)

        scroll = QtWidgets.QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        container = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 6, 2)
        layout.setSpacing(8)

        # Assay selector
        assay_group = QtWidgets.QGroupBox(self.tr("Behavior Assay"), container)
        assay_lay = QtWidgets.QVBoxLayout(assay_group)
        self.task_list = QtWidgets.QListWidget(assay_group)
        self.task_list.setMinimumHeight(148)
        self.task_list.setMaximumHeight(180)
        for task_id in SUPPORTED_MOUSE_TASKS:
            item = QtWidgets.QListWidgetItem(
                MOUSE_TASK_DISPLAY_NAMES.get(task_id, task_id)
            )
            item.setData(QtCore.Qt.UserRole, task_id)
            item.setToolTip(MOUSE_TASK_DESCRIPTIONS.get(task_id, ""))
            self.task_list.addItem(item)
        all_item = QtWidgets.QListWidgetItem(
            self.tr(
                f"All {len(SUPPORTED_MOUSE_TASKS)} Assays (Full Neuroscience Suite)"
            )
        )
        all_item.setData(QtCore.Qt.UserRole, "all")
        all_item.setToolTip(
            self.tr(
                f"Run all {len(SUPPORTED_MOUSE_TASKS)} closed-loop assays sequentially and write a suite summary."
            )
        )
        self.task_list.addItem(all_item)
        self.task_list.setCurrentRow(0)
        self.task_list.currentItemChanged.connect(
            lambda *_: self._on_task_selection_changed()
        )
        assay_lay.addWidget(self.task_list)

        self.task_desc_label = QtWidgets.QLabel("", assay_group)
        self.task_desc_label.setWordWrap(True)
        self.task_desc_label.setStyleSheet("color: #64748b; font-size: 11px;")
        assay_lay.addWidget(self.task_desc_label)
        layout.addWidget(assay_group)

        # Subject & physics parameters
        params_group = QtWidgets.QGroupBox(
            self.tr("Subject && Physics Parameters"), container
        )
        form = QtWidgets.QFormLayout(params_group)
        form.setSpacing(6)

        self.controller_combo = QtWidgets.QComboBox(params_group)
        for ctrl_id in SUPPORTED_MOUSE_CONTROLLERS:
            self.controller_combo.addItem(
                MOUSE_CONTROLLER_DISPLAY_NAMES.get(ctrl_id, ctrl_id), ctrl_id
            )

        self.strain_combo = QtWidgets.QComboBox(params_group)
        self.partner_strain_combo = QtWidgets.QComboBox(params_group)
        for strain in SUPPORTED_MOUSE_STRAINS:
            label = MOUSE_STRAIN_DISPLAY_NAMES.get(strain, strain)
            self.strain_combo.addItem(label, strain)
            self.partner_strain_combo.addItem(label, strain)
        balb_idx = self.partner_strain_combo.findData("balbc")
        if balb_idx >= 0:
            self.partner_strain_combo.setCurrentIndex(balb_idx)

        self.duration_spin = QtWidgets.QDoubleSpinBox(params_group)
        self.duration_spin.setRange(0.4, 120.0)
        self.duration_spin.setSingleStep(1.0)
        self.duration_spin.setDecimals(1)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.setValue(10.0)

        self.seed_spin = QtWidgets.QSpinBox(params_group)
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(7)

        self.control_fps_spin = QtWidgets.QSpinBox(params_group)
        self.control_fps_spin.setRange(20, 100)
        self.control_fps_spin.setSuffix(" Hz")
        self.control_fps_spin.setValue(50)

        self.camera_combo = QtWidgets.QComboBox(params_group)
        for cam_label, cam_id, _split in MOUSE_CAMERA_PRESETS:
            self.camera_combo.addItem(cam_label, cam_id)

        form.addRow(self.tr("Neural Controller"), self.controller_combo)
        form.addRow(self.tr("Mouse Strain"), self.strain_combo)
        form.addRow(self.tr("Partner Strain"), self.partner_strain_combo)
        form.addRow(self.tr("Duration"), self.duration_spin)
        form.addRow(self.tr("Random Seed"), self.seed_spin)
        form.addRow(self.tr("Control Rate"), self.control_fps_spin)
        form.addRow(self.tr("Render Camera"), self.camera_combo)
        layout.addWidget(params_group)

        # Blender deformable skin & verified Digital Twin release packs
        visual_group = QtWidgets.QGroupBox(
            self.tr("Visual Realism (Digital Twin Assets && Cache)"), container
        )
        visual_lay = QtWidgets.QVBoxLayout(visual_group)
        mesh_row = QtWidgets.QHBoxLayout()
        self.mouse_mesh_dir_edit = QtWidgets.QLineEdit(visual_group)
        self.mouse_mesh_dir_edit.setPlaceholderText(
            self.tr("Auto-discovered bundled/cached MuJoCo mouse skin assets")
        )
        self.mouse_mesh_dir_edit.editingFinished.connect(
            self._refresh_blender_asset_badge
        )
        mesh_browse_btn = QtWidgets.QPushButton(self.tr("Browse…"), visual_group)
        mesh_browse_btn.clicked.connect(self._on_browse_mesh_dir)
        mesh_row.addWidget(self.mouse_mesh_dir_edit, 1)
        mesh_row.addWidget(mesh_browse_btn)
        visual_lay.addLayout(mesh_row)

        skin_status_row = QtWidgets.QHBoxLayout()
        self.blender_asset_detail_label = QtWidgets.QLabel("", visual_group)
        self.blender_asset_detail_label.setWordWrap(True)
        self.blender_asset_detail_label.setStyleSheet("font-size: 11px;")
        self.export_blender_btn = QtWidgets.QPushButton(
            self.tr("Export from Blender…"), visual_group
        )
        self.export_blender_btn.clicked.connect(self._on_export_blender_assets_clicked)
        self._busy_buttons.append(self.export_blender_btn)
        skin_status_row.addWidget(self.blender_asset_detail_label, 1)
        skin_status_row.addWidget(self.export_blender_btn)
        visual_lay.addLayout(skin_status_row)

        self.auto_download_assets_box = QtWidgets.QCheckBox(
            self.tr("Auto-download && cache missing runtime assets (SHA-256 verified)"),
            visual_group,
        )
        self.auto_download_assets_box.setChecked(True)
        visual_lay.addWidget(self.auto_download_assets_box)

        packs_row = QtWidgets.QHBoxLayout()
        self.highres_pack_status_label = QtWidgets.QLabel("", visual_group)
        self.highres_pack_status_label.setWordWrap(True)
        self.highres_pack_status_label.setStyleSheet("color: #64748b; font-size: 11px;")
        visual_lay.addWidget(self.highres_pack_status_label)

        self.download_runtime_pack_btn = QtWidgets.QPushButton(
            self.tr("Download Skin Cache"), visual_group
        )
        self.download_runtime_pack_btn.setToolTip(
            self.tr(
                "Download and SHA-256 verify the standalone MuJoCo Mouse Runtime "
                "asset pack (1.8 MB) from GitHub Releases in the background."
            )
        )
        self.download_runtime_pack_btn.clicked.connect(
            lambda: self._on_download_digital_twin_pack_clicked("mouse_mujoco_runtime")
        )
        self._busy_buttons.append(self.download_runtime_pack_btn)

        self.download_highres_pack_btn = QtWidgets.QPushButton(
            self.tr("Download High-Res Blender/GLB…"), visual_group
        )
        self.download_highres_pack_btn.setToolTip(
            self.tr(
                "Download and SHA-256 verify the High-Res Blender & GLB Studio Pack "
                "(160.2 MB: 4 .blend twins, .glb, keypoint JSONs, macro plates) in the background."
            )
        )
        self.download_highres_pack_btn.clicked.connect(
            self._on_highres_pack_action_clicked
        )
        self._busy_buttons.append(self.download_highres_pack_btn)

        packs_row.addWidget(self.download_runtime_pack_btn)
        packs_row.addWidget(self.download_highres_pack_btn, 1)
        visual_lay.addLayout(packs_row)
        layout.addWidget(visual_group)

        # Outputs & destination folder
        out_group = QtWidgets.QGroupBox(self.tr("Outputs && Folder"), container)
        out_lay = QtWidgets.QVBoxLayout(out_group)
        self.render_video_box = QtWidgets.QCheckBox(
            self.tr("Render MP4 Video && 2×2 Contact Sheet"), out_group
        )
        self.render_video_box.setChecked(True)
        self.export_boris_box = QtWidgets.QCheckBox(
            self.tr("Export BORIS Ethogram CSV"), out_group
        )
        self.export_boris_box.setChecked(True)
        self.export_ndjson_box = QtWidgets.QCheckBox(
            self.tr("Export Annolid 14-Keypoint 3D NDJSON"), out_group
        )
        self.export_ndjson_box.setChecked(True)
        self.export_mjcf_box = QtWidgets.QCheckBox(
            self.tr("Save MuJoCo MJCF Scene (.xml)"), out_group
        )
        self.export_mjcf_box.setChecked(True)
        for box in (
            self.render_video_box,
            self.export_boris_box,
            self.export_ndjson_box,
            self.export_mjcf_box,
        ):
            out_lay.addWidget(box)

        out_dir_row = QtWidgets.QHBoxLayout()
        self.mouse_out_dir_edit = QtWidgets.QLineEdit(out_group)
        out_browse_btn = QtWidgets.QPushButton(self.tr("Browse…"), out_group)
        out_browse_btn.clicked.connect(self._on_browse_mouse_out_dir)
        out_dir_row.addWidget(self.mouse_out_dir_edit, 1)
        out_dir_row.addWidget(out_browse_btn)
        out_lay.addLayout(out_dir_row)
        layout.addWidget(out_group)
        layout.addStretch(1)

        scroll.setWidget(container)
        panel_lay.addWidget(scroll, 1)

        # Sticky primary launch bar pinned below scroll area so Run is always visible
        btn_col = QtWidgets.QVBoxLayout()
        btn_col.setContentsMargins(2, 4, 6, 2)
        btn_col.setSpacing(6)
        self.run_mouse_btn = QtWidgets.QPushButton(
            self.tr("Run MuJoCo Mouse Simulation"), panel
        )
        self.run_mouse_btn.setMinimumHeight(36)
        self.run_mouse_btn.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: #ffffff; "
            "font-weight: 600; border-radius: 6px; padding: 6px 12px; }"
            "QPushButton:hover { background-color: #1d4ed8; }"
            "QPushButton:disabled { background-color: #475569; color: #cbd5e1; }"
        )
        self.run_mouse_btn.clicked.connect(self._on_run_mouse_clicked)
        self._busy_buttons.append(self.run_mouse_btn)

        self.launch_live_viewer_btn = QtWidgets.QPushButton(
            self.tr("Launch Interactive MuJoCo 3D Window"), panel
        )
        self.launch_live_viewer_btn.setToolTip(
            self.tr(
                "Opens a real-time interactive MuJoCo 3D physics window in an isolated "
                "subprocess so you can orbit, zoom, and watch live behavior."
            )
        )
        self.launch_live_viewer_btn.clicked.connect(self._on_launch_live_viewer_clicked)
        btn_col.addWidget(self.run_mouse_btn)
        btn_col.addWidget(self.launch_live_viewer_btn)
        panel_lay.addLayout(btn_col)
        return panel

    def _build_mouse_results_pane(
        self, parent: QtWidgets.QWidget
    ) -> QtWidgets.QSplitter:
        vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical, parent)

        # Top: Visual Preview + Quick Open bar
        preview_box = QtWidgets.QGroupBox(self.tr("Simulation Preview"), vsplit)
        preview_lay = QtWidgets.QVBoxLayout(preview_box)
        preview_lay.setSpacing(6)

        top_bar = QtWidgets.QHBoxLayout()
        self.preview_run_label = QtWidgets.QLabel(self.tr("No run loaded"), preview_box)
        pf = self.preview_run_label.font()
        pf.setBold(True)
        self.preview_run_label.setFont(pf)
        self.preview_frame_combo = QtWidgets.QComboBox(preview_box)
        self.preview_frame_combo.setMinimumWidth(150)
        self.preview_frame_combo.currentIndexChanged.connect(
            lambda *_: self._on_preview_frame_changed()
        )
        top_bar.addWidget(self.preview_run_label, 1)
        top_bar.addWidget(QtWidgets.QLabel(self.tr("Frame:"), preview_box))
        top_bar.addWidget(self.preview_frame_combo)
        preview_lay.addLayout(top_bar)

        self.preview_widget = SimulationPreviewWidget(preview_box)
        preview_lay.addWidget(self.preview_widget, 1)

        quick_bar = QtWidgets.QHBoxLayout()
        self.open_3d_track_btn = QtWidgets.QPushButton(
            self.tr("Open Live 3D Twin in Viewer"), preview_box
        )
        self.open_3d_track_btn.setEnabled(False)
        self.open_3d_track_btn.clicked.connect(self._on_open_current_3d_track)

        self.open_video_btn = QtWidgets.QPushButton(
            self.tr("Open Rendered Video"), preview_box
        )
        self.open_video_btn.setEnabled(False)
        self.open_video_btn.clicked.connect(self._on_open_current_video)

        self.open_boris_btn = QtWidgets.QPushButton(
            self.tr("Open BORIS CSV"), preview_box
        )
        self.open_boris_btn.setEnabled(False)
        self.open_boris_btn.clicked.connect(self._on_open_current_boris)

        self.open_out_dir_btn = QtWidgets.QPushButton(
            self.tr("Open Output Folder"), preview_box
        )
        self.open_out_dir_btn.clicked.connect(
            lambda: self._open_local_path(self.mouse_out_dir_edit.text().strip())
        )
        for btn in (
            self.open_3d_track_btn,
            self.open_video_btn,
            self.open_boris_btn,
            self.open_out_dir_btn,
        ):
            quick_bar.addWidget(btn)
        preview_lay.addLayout(quick_bar)

        # Middle: Ethogram Timeline + Quantitative Assay Metrics
        analytics_box = QtWidgets.QGroupBox(
            self.tr("Ethogram Timeline && Quantitative Assay Metrics"), vsplit
        )
        analytics_lay = QtWidgets.QVBoxLayout(analytics_box)
        analytics_lay.setSpacing(6)
        self.ethogram_widget = EthogramTimelineWidget(analytics_box)
        analytics_lay.addWidget(self.ethogram_widget)

        self.metrics_table = QtWidgets.QTableWidget(0, 2, analytics_box)
        self.metrics_table.setHorizontalHeaderLabels(
            [self.tr("Assay Metric"), self.tr("Value")]
        )
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeToContents
        )
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.metrics_table.setAlternatingRowColors(True)
        self.metrics_table.setMinimumHeight(110)
        analytics_lay.addWidget(self.metrics_table, 1)

        # Bottom: Execution Log
        log_box = QtWidgets.QGroupBox(self.tr("Simulation Log"), vsplit)
        log_lay = QtWidgets.QVBoxLayout(log_box)
        self.log_text = QtWidgets.QPlainTextEdit(log_box)
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(600)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        mono.setPointSize(max(9, mono.pointSize() - 1))
        self.log_text.setFont(mono)
        self.log_text.setMinimumHeight(72)
        log_lay.addWidget(self.log_text)

        vsplit.addWidget(preview_box)
        vsplit.addWidget(analytics_box)
        vsplit.addWidget(log_box)
        vsplit.setSizes([350, 270, 100])
        return vsplit

    # ------------------------------------------------------------------ #
    # Tab 2: Multi-Species & Interactive 3D Simulators
    # ------------------------------------------------------------------ #

    def _build_interactive_simulators_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        container = QtWidgets.QWidget(scroll)
        grid = QtWidgets.QGridLayout(container)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(12)

        for idx, entry in enumerate(SIMULATOR_CATALOG):
            card = self._build_simulator_card(entry, container)
            grid.addWidget(card, idx // 2, idx % 2)

        grid.setRowStretch((len(SIMULATOR_CATALOG) + 1) // 2, 1)
        scroll.setWidget(container)
        return scroll

    def _build_simulator_card(
        self, entry: Dict[str, str], parent: QtWidgets.QWidget
    ) -> QtWidgets.QGroupBox:
        card = QtWidgets.QGroupBox(entry["title"], parent)
        lay = QtWidgets.QVBoxLayout(card)
        lay.setSpacing(6)

        meta_lbl = QtWidgets.QLabel(
            f"<b>Species:</b> {html.escape(str(entry['species']))} &nbsp;&bull;&nbsp; "
            f"<b>Engine:</b> {html.escape(str(entry['engine']))}",
            card,
        )
        meta_lbl.setWordWrap(True)
        desc_lbl = QtWidgets.QLabel(entry["summary"], card)
        desc_lbl.setWordWrap(True)
        lay.addWidget(meta_lbl)
        lay.addWidget(desc_lbl, 1)

        btn_row = QtWidgets.QHBoxLayout()
        kind = entry["action_kind"]
        sim_id = entry["id"]

        if kind == "mouse_mujoco":
            for label, preset in (
                (self.tr("Configure in Studio"), None),
                (self.tr("Quick Open Field"), "open_field"),
                (self.tr("Quick Social Dyad"), "social_dyad"),
            ):
                btn = QtWidgets.QPushButton(label, card)
                btn.clicked.connect(
                    lambda _checked=False, p=preset: self._jump_to_mouse_preset(p)
                )
                btn_row.addWidget(btn)
            watch_3d_btn = QtWidgets.QPushButton(self.tr("Watch 3D Example"), card)
            watch_3d_btn.clicked.connect(
                lambda: self.openThreejsExampleRequested.emit(
                    "mouse_mujoco_simulation_json"
                )
            )
            btn_row.addWidget(watch_3d_btn)
        elif kind == "threejs_example":
            open_btn = QtWidgets.QPushButton(
                self.tr("Launch Interactive 3D Simulation"), card
            )
            open_btn.clicked.connect(
                lambda _checked=False,
                eid=sim_id: self.openThreejsExampleRequested.emit(eid)
            )
            btn_row.addWidget(open_btn)
        elif kind == "rat_ncap":
            open_3d = QtWidgets.QPushButton(self.tr("Open 3D Rat Simulation"), card)
            open_3d.clicked.connect(
                lambda: self.openThreejsExampleRequested.emit("rat_ncap_html")
            )
            open_gait = QtWidgets.QPushButton(self.tr("Open Gait Rollout"), card)
            open_gait.clicked.connect(
                lambda: self.openThreejsExampleRequested.emit(
                    "rat_ncap_simulation_json"
                )
            )
            status_btn = QtWidgets.QPushButton(self.tr("Status…"), card)
            status_btn.clicked.connect(self.openRatNcapStatusRequested.emit)
            btn_row.addWidget(open_3d)
            btn_row.addWidget(open_gait)
            btn_row.addWidget(status_btn)
        elif kind == "flybody":
            self.flybody_behavior_combo = QtWidgets.QComboBox(card)
            for b_label, b_id in FLYBODY_BEHAVIORS:
                self.flybody_behavior_combo.addItem(b_label, b_id)
            run_fb = QtWidgets.QPushButton(self.tr("Run Live FlyBody"), card)
            run_fb.clicked.connect(
                lambda: self.runLiveFlybodyRequested.emit(
                    str(self.flybody_behavior_combo.currentData() or "walk_imitation")
                )
            )
            ex_fb = QtWidgets.QPushButton(self.tr("3D Example"), card)
            ex_fb.clicked.connect(
                lambda: self.openThreejsExampleRequested.emit("flybody_simulation_json")
            )
            setup_fb = QtWidgets.QPushButton(self.tr("Setup…"), card)
            setup_fb.clicked.connect(self.openFlybodyStatusRequested.emit)
            btn_row.addWidget(self.flybody_behavior_combo)
            btn_row.addWidget(run_fb)
            btn_row.addWidget(ex_fb)
            btn_row.addWidget(setup_fb)
        elif kind == "sim2real":
            s2r_btn = QtWidgets.QPushButton(self.tr("Open Sim-to-Real Studio…"), card)
            s2r_btn.clicked.connect(self.openSim2RealRequested.emit)
            btn_row.addWidget(s2r_btn)

        btn_row.addStretch(1)
        lay.addLayout(btn_row)
        return card

    # ------------------------------------------------------------------ #
    # Tab 3: Pose-to-Simulation Replay
    # ------------------------------------------------------------------ #

    def _build_pose_replay_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(10)

        intro = QtWidgets.QLabel(
            self.tr(
                "Drive any Annolid physics/biomechanical adapter (Mouse MuJoCo, FlyBody, "
                "Rat NCAP, or Identity) from tracked 2D/3D pose annotations and open the "
                "resulting 3D simulation directly in Annolid's Three.js viewer."
            ),
            page,
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        form_box = QtWidgets.QGroupBox(
            self.tr("Pose-to-Simulation Configuration"), page
        )
        form = QtWidgets.QFormLayout(form_box)
        form.setSpacing(8)

        self.replay_backend_combo = QtWidgets.QComboBox(form_box)
        for label, backend_id in POSE_REPLAY_BACKENDS:
            self.replay_backend_combo.addItem(label, backend_id)

        self.replay_input_edit = QtWidgets.QLineEdit(form_box)
        self.replay_input_edit.setPlaceholderText(
            self.tr("Select tracked pose JSON / NDJSON…")
        )
        self.replay_mapping_edit = QtWidgets.QLineEdit(form_box)
        self.replay_mapping_edit.setPlaceholderText(
            self.tr("Select mapping JSON/YAML or click 'Generate Template…'")
        )
        self.replay_depth_edit = QtWidgets.QLineEdit(form_box)
        self.replay_schema_edit = QtWidgets.QLineEdit(form_box)
        self.replay_video_name_edit = QtWidgets.QLineEdit(form_box)
        self.replay_output_edit = QtWidgets.QLineEdit(form_box)
        self.replay_output_edit.setPlaceholderText(
            self.tr("Optional (auto-named beside Pose Input if blank)")
        )

        self.replay_default_z_spin = QtWidgets.QDoubleSpinBox(form_box)
        self.replay_default_z_spin.setRange(-10000.0, 10000.0)
        self.replay_default_z_spin.setDecimals(4)
        self.replay_default_z_spin.setValue(0.0)

        self.replay_smooth_combo = QtWidgets.QComboBox(form_box)
        for mode in ("none", "ema", "one_euro", "kalman"):
            self.replay_smooth_combo.addItem(mode, mode)

        self.replay_fps_spin = QtWidgets.QDoubleSpinBox(form_box)
        self.replay_fps_spin.setRange(1.0, 1000.0)
        self.replay_fps_spin.setValue(30.0)

        self.replay_max_gap_spin = QtWidgets.QSpinBox(form_box)
        self.replay_max_gap_spin.setRange(0, 1000)

        self.replay_dry_run_box = QtWidgets.QCheckBox(
            self.tr("Dry run (kinematic site targets without external solver)"),
            form_box,
        )
        self.replay_dry_run_box.setChecked(True)

        self.replay_open_viewer_box = QtWidgets.QCheckBox(
            self.tr("Open result in Annolid 3D Viewer when complete"), form_box
        )
        self.replay_open_viewer_box.setChecked(True)

        in_btn = QtWidgets.QPushButton(self.tr("Browse…"), form_box)
        in_btn.clicked.connect(
            lambda: self._pick_open_file(
                self.replay_input_edit,
                self.tr("Select Pose Input"),
                self.tr("Pose Files (*.json *.ndjson);;All Files (*)"),
            )
        )
        map_btn = QtWidgets.QPushButton(self.tr("Browse…"), form_box)
        map_btn.clicked.connect(
            lambda: self._pick_open_file(
                self.replay_mapping_edit,
                self.tr("Select Simulation Mapping"),
                self.tr("Mapping Files (*.json *.yaml *.yml);;All Files (*)"),
            )
        )
        self.gen_template_btn = QtWidgets.QPushButton(
            self.tr("Generate Template…"), form_box
        )
        self.gen_template_btn.clicked.connect(self._on_generate_template_clicked)

        depth_btn = QtWidgets.QPushButton(self.tr("Browse…"), form_box)
        depth_btn.clicked.connect(
            lambda: self._pick_open_file(
                self.replay_depth_edit,
                self.tr("Select Depth NDJSON"),
                self.tr("Depth NDJSON (*.ndjson);;All Files (*)"),
            )
        )
        schema_btn = QtWidgets.QPushButton(self.tr("Browse…"), form_box)
        schema_btn.clicked.connect(
            lambda: self._pick_open_file(
                self.replay_schema_edit,
                self.tr("Select Pose Schema"),
                self.tr("Schema Files (*.json *.yaml *.yml);;All Files (*)"),
            )
        )
        out_btn = QtWidgets.QPushButton(self.tr("Save As…"), form_box)
        out_btn.clicked.connect(
            lambda: self._pick_save_file(
                self.replay_output_edit,
                self.tr("Save Simulation Output NDJSON"),
                self.tr("Simulation NDJSON (*.ndjson)"),
            )
        )

        form.addRow(self.tr("Simulation Backend"), self.replay_backend_combo)
        form.addRow(
            self.tr("Pose Input"),
            self._hstack(self.replay_input_edit, in_btn),
        )
        form.addRow(
            self.tr("Keypoint Mapping"),
            self._hstack(self.replay_mapping_edit, map_btn, self.gen_template_btn),
        )
        form.addRow(
            self.tr("Depth NDJSON (Optional)"),
            self._hstack(self.replay_depth_edit, depth_btn),
        )
        form.addRow(
            self.tr("Pose Schema (Optional)"),
            self._hstack(self.replay_schema_edit, schema_btn),
        )
        form.addRow(self.tr("Video Name (Optional)"), self.replay_video_name_edit)
        form.addRow(
            self.tr("Smoothing / FPS / Max Gap"),
            self._hstack(
                self.replay_smooth_combo,
                self.replay_fps_spin,
                self.replay_max_gap_spin,
            ),
        )
        form.addRow(self.tr("Default Z"), self.replay_default_z_spin)
        form.addRow(
            self.tr("Output NDJSON"),
            self._hstack(self.replay_output_edit, out_btn),
        )
        form.addRow("", self.replay_dry_run_box)
        form.addRow("", self.replay_open_viewer_box)
        outer.addWidget(form_box)

        action_row = QtWidgets.QHBoxLayout()
        self.run_replay_btn = QtWidgets.QPushButton(
            self.tr("Run Pose-to-Simulation Replay"), page
        )
        self.run_replay_btn.setMinimumHeight(34)
        self.run_replay_btn.clicked.connect(self._on_run_pose_replay_clicked)
        self._busy_buttons.append(self.run_replay_btn)
        action_row.addWidget(self.run_replay_btn)
        action_row.addStretch(1)
        outer.addLayout(action_row)
        outer.addStretch(1)
        return page

    # ------------------------------------------------------------------ #
    # Tab 4: Run History & Comparison
    # ------------------------------------------------------------------ #

    def _build_history_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        bar = QtWidgets.QHBoxLayout()
        self.history_dir_label = QtWidgets.QLabel("", page)
        refresh_btn = QtWidgets.QPushButton(self.tr("Refresh History"), page)
        refresh_btn.clicked.connect(
            lambda: self.refresh_history(select_latest_if_empty=False)
        )
        inspect_btn = QtWidgets.QPushButton(self.tr("Inspect in Studio"), page)
        inspect_btn.clicked.connect(self._on_inspect_selected_history_run)
        compare_btn = QtWidgets.QPushButton(self.tr("Compare Selected"), page)
        compare_btn.clicked.connect(self._on_compare_selected_history_runs)
        open_3d_btn = QtWidgets.QPushButton(self.tr("Open 3D Track"), page)
        open_3d_btn.clicked.connect(self._on_open_selected_history_3d)
        bar.addWidget(self.history_dir_label, 1)
        bar.addWidget(refresh_btn)
        bar.addWidget(inspect_btn)
        bar.addWidget(compare_btn)
        bar.addWidget(open_3d_btn)
        layout.addLayout(bar)

        self.history_table = QtWidgets.QTableWidget(0, 7, page)
        self.history_table.setHorizontalHeaderLabels(
            [
                self.tr("Assay"),
                self.tr("Strain"),
                self.tr("Duration (s)"),
                self.tr("Distance (m)"),
                self.tr("Peak Speed (m/s)"),
                self.tr("Bouts"),
                self.tr("Key Neuroscience Readout"),
            ]
        )
        self.history_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.history_table.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.history_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.history_table.setAlternatingRowColors(True)
        header = self.history_table.horizontalHeader()
        for col in range(6):
            header.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.itemDoubleClicked.connect(
            lambda *_: self._on_inspect_selected_history_run()
        )
        layout.addWidget(self.history_table, 2)

        comp_box = QtWidgets.QGroupBox(self.tr("Comparison && Report Summary"), page)
        comp_lay = QtWidgets.QVBoxLayout(comp_box)
        self.comparison_text = QtWidgets.QPlainTextEdit(comp_box)
        self.comparison_text.setReadOnly(True)
        comp_mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        comp_mono.setPointSize(max(9, comp_mono.pointSize() - 1))
        self.comparison_text.setFont(comp_mono)
        self.comparison_text.setPlaceholderText(
            self.tr(
                "Select 2 or more runs above and click 'Compare Selected' to compare "
                "assay metrics, locomotion speeds, and behavior budgets side by side."
            )
        )
        comp_lay.addWidget(self.comparison_text)
        layout.addWidget(comp_box, 1)
        return page

    # ------------------------------------------------------------------ #
    # UI Helpers & Runtime Probing
    # ------------------------------------------------------------------ #

    def _hstack(self, *widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
        row = QtWidgets.QWidget(self)
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        for idx, widget in enumerate(widgets):
            lay.addWidget(widget, 1 if idx == 0 else 0)
        return row

    def _pick_open_file(
        self, target: QtWidgets.QLineEdit, title: str, filters: str
    ) -> None:
        start = (
            str(Path(target.text().strip()).parent)
            if target.text().strip()
            else str(Path.home())
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, start, filters)
        if path:
            target.setText(path)

    def _pick_save_file(
        self, target: QtWidgets.QLineEdit, title: str, filters: str
    ) -> None:
        start = target.text().strip() or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, start, filters)
        if path:
            target.setText(path)

    def _append_log(self, line: str) -> None:
        self.log_text.appendPlainText(str(line))

    def _set_busy(self, busy: bool, status: str = "") -> None:
        for btn in self._busy_buttons:
            if btn is self.export_blender_btn:
                btn.setEnabled(
                    (not busy) and bool(self._runtime_status.blender_executable)
                )
            else:
                btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if status:
            self.status_label.setText(status)
        if not busy and self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if self._external_probe_pending:
            self._external_probe_pending = False
            safe_single_shot(self, 0, self._probe_external_runtime_async)

    def _probe_external_runtime_async(self, *, force_refresh: bool = False) -> None:
        if not self.isVisible() or self._probe_in_flight:
            return
        self._probe_in_flight = True
        self.refresh_status_btn.setEnabled(False)
        mesh_dir = self.mouse_mesh_dir_edit.text().strip() or None
        flybody_fn = self._flybody_status_fn

        def _probe_task(
            *,
            log_callback: Callable[[str], None],
            progress_callback: Callable[[int, str], None],
            cancel_event: threading.Event,
        ) -> SimulationRuntimeStatus:
            del log_callback, progress_callback, cancel_event
            return self._invoke_runtime_probe(
                mesh_dir=mesh_dir,
                include_external=True,
                force_refresh=force_refresh,
                flybody_status_fn=flybody_fn,
            )

        worker = _SimulationTaskWorker(_probe_task, parent=self)
        self._active_workers.append(worker)

        def _done(result: Any) -> None:
            if isinstance(result, SimulationRuntimeStatus):
                self._apply_runtime_status(result)

        def _failed(exc: Any) -> None:
            logger.debug("Async simulation runtime probe failed: %s", exc)

        def _cleanup() -> None:
            self._probe_in_flight = False
            self.refresh_status_btn.setEnabled(True)
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            worker.deleteLater()

        worker.succeeded.connect(_done)
        worker.failed.connect(_failed)
        worker.finished.connect(_cleanup)
        worker.start()

    @staticmethod
    def _invoke_runtime_probe(
        *,
        mesh_dir: Optional[str],
        include_external: bool,
        force_refresh: bool,
        flybody_status_fn: Optional[Callable[[], Dict[str, Any]]],
    ) -> SimulationRuntimeStatus:
        if include_external and force_refresh:
            try:
                from annolid.gui.flybody_support import clear_flybody_probe_cache

                clear_flybody_probe_cache()
            except (ImportError, OSError, RuntimeError) as exc:
                logger.debug("Could not clear FlyBody probe cache: %s", exc)
            try:
                return probe_simulation_runtimes(
                    mesh_dir=mesh_dir,
                    include_external_probes=include_external,
                    force_refresh=True,
                    flybody_status_fn=flybody_status_fn,
                )
            except TypeError:
                # Preserve compatibility with 3-kwarg test doubles/hooks that
                # predate the optional force_refresh parameter.
                pass
        return probe_simulation_runtimes(
            mesh_dir=mesh_dir,
            include_external_probes=include_external,
            flybody_status_fn=flybody_status_fn,
        )

    def refresh_runtime_status(
        self, *, include_external: bool = True, force_refresh: bool = False
    ) -> None:
        status = self._invoke_runtime_probe(
            mesh_dir=self.mouse_mesh_dir_edit.text().strip() or None,
            include_external=include_external,
            force_refresh=force_refresh,
            flybody_status_fn=self._flybody_status_fn,
        )
        self._apply_runtime_status(status)

    def _apply_runtime_status(self, status: SimulationRuntimeStatus) -> None:
        self._runtime_status = status

        if status.mujoco_ready:
            self.mujoco_badge.setText(f"MuJoCo {status.mujoco_version}")
            self.mujoco_badge.setStyleSheet(_badge_style("ready"))
        else:
            self.mujoco_badge.setText(self.tr("MuJoCo: not installed"))
            self.mujoco_badge.setStyleSheet(_badge_style("missing"))

        self.blender_asset_detail_label.setText(
            str(status.blender_assets.get("summary") or "")
        )
        if status.blender_assets.get("has_skin"):
            self.skin_badge.setText(self.tr("Blender Skin: Ready"))
            self.skin_badge.setStyleSheet(_badge_style("ready"))
        elif status.blender_assets.get("ready"):
            self.skin_badge.setText(self.tr("Blender Meshes: Ready"))
            self.skin_badge.setStyleSheet(_badge_style("ready"))
        else:
            self.skin_badge.setText(self.tr("Skin: Procedural"))
            self.skin_badge.setStyleSheet(_badge_style("warn"))

        if status.rat_ncap_ready:
            rat_txt = (
                self.tr("Rat NCAP: MuJoCo+3D")
                if status.rat_ncap_mujoco_ready
                else self.tr("Rat NCAP: Ready")
            )
            self.rat_badge.setText(rat_txt)
            self.rat_badge.setStyleSheet(_badge_style("ready"))
        else:
            self.rat_badge.setText(self.tr("Rat NCAP: Check"))
            self.rat_badge.setStyleSheet(_badge_style("warn"))

        if status.flybody_ready:
            self.flybody_badge.setText(self.tr("FlyBody: Ready"))
            self.flybody_badge.setStyleSheet(_badge_style("ready"))
        else:
            self.flybody_badge.setText(self.tr("FlyBody: Optional"))
            self.flybody_badge.setStyleSheet(_badge_style("warn"))

        self.export_blender_btn.setEnabled(
            bool(status.blender_executable) and self._worker is None
        )
        if not status.blender_executable:
            self.export_blender_btn.setToolTip(
                self.tr("Blender executable not detected on this system.")
            )
        else:
            self.export_blender_btn.setToolTip(
                self.tr("Export mouse skin & organ meshes via: ")
                + str(status.blender_executable)
            )
        self._refresh_digital_twin_pack_status(packs=status.digital_twin_packs)

    def _refresh_digital_twin_pack_status(
        self, *, packs: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> None:
        if packs and "mouse_blender_studio" in packs:
            hp = packs["mouse_blender_studio"]
            hp_ready = bool(hp.get("ready"))
            hp_local = hp.get("local_path")
            hp_detail = str(hp.get("detail") or "")
        else:
            highres = get_digital_twin_pack_status("mouse_blender_studio")
            hp_ready = bool(highres.ready)
            hp_local = highres.local_path
            hp_detail = str(highres.detail)

        self.highres_pack_status_label.setText(
            self.tr(f"High-Res Blender/GLB Pack: {hp_detail}")
        )
        if hp_ready and hp_local is not None:
            self.download_highres_pack_btn.setText(self.tr("Open High-Res Pack"))
        else:
            self.download_highres_pack_btn.setText(
                self.tr("Download High-Res Pack (160 MB)…")
            )

        if packs and "mouse_mujoco_runtime" in packs:
            rp = packs["mouse_mujoco_runtime"]
            rp_cached = rp.get("cached_path")
            rp_bundled = rp.get("bundled_path")
        else:
            runtime_pack = get_digital_twin_pack_status("mouse_mujoco_runtime")
            rp_cached = runtime_pack.cached_path
            rp_bundled = runtime_pack.bundled_path

        if rp_cached is not None:
            self.download_runtime_pack_btn.setText(self.tr("Use Cached Skin"))
        elif rp_bundled is not None:
            self.download_runtime_pack_btn.setText(self.tr("Cache Skin Copy"))
        else:
            self.download_runtime_pack_btn.setText(self.tr("Download Skin (1.8 MB)"))

    def _on_highres_pack_action_clicked(self) -> None:
        status = get_digital_twin_pack_status("mouse_blender_studio")
        if status.ready and status.local_path is not None:
            self._open_local_path(str(status.local_path))
            return
        self._on_download_digital_twin_pack_clicked("mouse_blender_studio")

    def _on_download_digital_twin_pack_clicked(
        self,
        pack_id: str,
        *,
        force_redownload: bool = False,
    ) -> None:
        status = get_digital_twin_pack_status(pack_id)
        if (
            pack_id == "mouse_mujoco_runtime"
            and status.cached_path is not None
            and not force_redownload
        ):
            self.mouse_mesh_dir_edit.setText(str(status.cached_path))
            self._append_log(
                f"Using verified cached runtime skin pack: {status.cached_path}"
            )
            self.status_label.setText(self.tr("Using cached MuJoCo mouse skin assets."))
            return

        prefer_bundled = False

        def _task(
            log_callback: Callable[[str], None],
            progress_callback: Callable[[int, str], None],
            cancel_event: threading.Event,
        ) -> str:
            path = self._ensure_pack_fn(
                pack_id,
                prefer_bundled=prefer_bundled,
                force_redownload=force_redownload,
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancel_event=cancel_event,
            )
            return str(path)

        def _done(installed_dir: str) -> None:
            self.progress_bar.setValue(100)
            if pack_id == "mouse_mujoco_runtime":
                self.mouse_mesh_dir_edit.setText(installed_dir)
            self._refresh_blender_asset_badge()
            self._refresh_digital_twin_pack_status()
            self.status_label.setText(
                self.tr(f"Digital twin pack verified & cached: {installed_dir}")
            )
            self._append_log(f"Ready: {installed_dir}")

        self._start_worker(
            _task,
            busy_label=self.tr(f"Downloading & verifying {status.title}…"),
            on_success=_done,
            indeterminate=False,
        )

    def _refresh_blender_asset_badge(self) -> None:
        info = inspect_blender_asset_dir(
            self.mouse_mesh_dir_edit.text().strip() or None
        )
        self.blender_asset_detail_label.setText(str(info.get("summary") or ""))
        if info.get("has_skin"):
            self.skin_badge.setText(self.tr("Blender Skin: Ready"))
            self.skin_badge.setStyleSheet(_badge_style("ready"))
        elif info.get("ready"):
            self.skin_badge.setText(self.tr("Blender Meshes: Ready"))
            self.skin_badge.setStyleSheet(_badge_style("ready"))
        else:
            self.skin_badge.setText(self.tr("Skin: Procedural"))
            self.skin_badge.setStyleSheet(_badge_style("warn"))

    def _on_task_selection_changed(self) -> None:
        item = self.task_list.currentItem()
        task_id = str(
            item.data(QtCore.Qt.UserRole) if item is not None else "open_field"
        )
        needs_partner = task_id in {
            "social_dyad",
            "fpct_competition",
            "tube_test",
            "all",
        }
        self.partner_strain_combo.setEnabled(needs_partner)

        if task_id == "all":
            self.task_desc_label.setText(
                self.tr(
                    "Runs all 8 assays (Open Field, Novel Object, Foraging, Elevated Plus Maze, "
                    "T-Maze, Social Dyad, FPCT Competition, and Dominance Tube Test) and generates a consolidated suite summary."
                )
            )
        else:
            desc = MOUSE_TASK_DESCRIPTIONS.get(task_id, "")
            hint = MOUSE_TASK_READOUT_HINTS.get(task_id, "")
            self.task_desc_label.setText(f"{desc}\nReadouts: {hint}")

    def _jump_to_mouse_preset(self, preset: Optional[str]) -> None:
        if preset:
            for row in range(self.task_list.count()):
                item = self.task_list.item(row)
                if item is not None and item.data(QtCore.Qt.UserRole) == preset:
                    self.task_list.setCurrentRow(row)
                    break
        self.select_tab("mouse_mujoco")

    # ------------------------------------------------------------------ #
    # Background Worker Execution
    # ------------------------------------------------------------------ #

    def _start_worker(
        self,
        fn: Callable[..., Any],
        *,
        busy_label: str,
        on_success: Callable[[Any], None],
        on_error: Optional[Callable[[Exception], None]] = None,
        indeterminate: bool = False,
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Simulation Studio"),
                self.tr(
                    "A simulation task is already running. Stop it first or wait for completion."
                ),
            )
            return

        if indeterminate:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        self._set_busy(True, busy_label)

        worker = _SimulationTaskWorker(fn, parent=self)
        self._worker = worker
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if self._worker is worker:
                self._worker = None
            self._set_busy(False)

        def _on_thread_finished() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            worker.deleteLater()

        def _on_ok(result: Any) -> None:
            try:
                on_success(result)
            finally:
                _cleanup()

        def _on_err(exc: Any) -> None:
            _cleanup()
            if isinstance(exc, InterruptedError):
                self.status_label.setText(self.tr("Simulation stopped by user."))
                self._append_log("Canceled by user.")
            elif on_error is not None and isinstance(exc, Exception):
                on_error(exc)
            else:
                self.status_label.setText(self.tr("Simulation failed."))
                self._append_log(f"ERROR: {exc}")
                QtWidgets.QMessageBox.warning(
                    self,
                    self.tr("Simulation Studio"),
                    str(exc),
                )

        worker.logLine.connect(self._append_log)
        worker.progressChanged.connect(self._on_worker_progress)
        worker.succeeded.connect(_on_ok)
        worker.failed.connect(_on_err)
        worker.finished.connect(_on_thread_finished)
        worker.start()

    def _on_worker_progress(self, pct: int, message: str) -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(100, int(pct))))
        if message:
            self.status_label.setText(str(message))

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.status_label.setText(self.tr("Stopping simulation…"))
            self.cancel_btn.setEnabled(False)

    # ------------------------------------------------------------------ #
    # Tab 1 Actions: Run, Live Viewer, Blender Export, Display Run
    # ------------------------------------------------------------------ #

    def _on_browse_mesh_dir(self) -> None:
        start = self.mouse_mesh_dir_edit.text().strip() or str(Path.cwd())
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select Blender MuJoCo Visual Assets Folder"), start
        )
        if chosen:
            self.mouse_mesh_dir_edit.setText(chosen)
            self._refresh_blender_asset_badge()

    def _on_browse_mouse_out_dir(self) -> None:
        start = self.mouse_out_dir_edit.text().strip() or str(Path.cwd())
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select Simulation Output Folder"), start
        )
        if chosen:
            self.mouse_out_dir_edit.setText(chosen)
            self.refresh_history(select_latest_if_empty=False)

    def _on_run_mouse_clicked(self) -> None:
        req = self.build_mouse_request_from_ui()

        def _task(
            log_callback: Callable[[str], None],
            progress_callback: Callable[[int, str], None],
            cancel_event: threading.Event,
        ) -> List[MouseSimulationRunSummary]:
            return self._run_mouse_batch_fn(
                req,
                log_callback=log_callback,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        def _done(summaries: List[MouseSimulationRunSummary]) -> None:
            self.progress_bar.setValue(100)
            self.status_label.setText(
                self.tr(f"Completed {len(summaries)} MuJoCo simulation run(s).")
            )
            if summaries:
                self.display_run_summary(summaries[-1])
            self.refresh_history(select_latest_if_empty=False)

        self._start_worker(
            _task,
            busy_label=self.tr("Running MuJoCo Mouse simulation…"),
            on_success=_done,
            indeterminate=bool(req.render_video),
        )

    def _on_launch_live_viewer_clicked(self) -> None:
        req = self.build_mouse_request_from_ui()
        cmd = build_live_mouse_mujoco_viewer_command(req)
        if len(cmd) > 1 and not Path(cmd[1]).is_file():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Interactive MuJoCo 3D Window"),
                self.tr("Live viewer script not found:\n%1").replace("%1", cmd[1]),
            )
            return
        proc = QtCore.QProcess(self)
        proc.setWorkingDirectory(str(Path.cwd()))
        proc.setProgram(cmd[0])
        proc.setArguments(cmd[1:])
        self._viewer_processes.append(proc)

        def _cleanup_proc(*_args: Any) -> None:
            if proc in self._viewer_processes:
                self._viewer_processes.remove(proc)
            proc.deleteLater()

        def _on_error(proc_error: Any) -> None:
            self._append_log(
                f"Interactive MuJoCo 3D viewer failed to start (error={proc_error})."
            )
            self.status_label.setText(
                self.tr("Failed to start interactive MuJoCo 3D viewer.")
            )
            if proc.state() == QtCore.QProcess.NotRunning:
                _cleanup_proc()

        proc.finished.connect(_cleanup_proc)
        err_sig = getattr(proc, "errorOccurred", None)
        if err_sig is not None:
            err_sig.connect(_on_error)
        proc.start()
        self._append_log(f"Launched interactive MuJoCo 3D window: {' '.join(cmd)}")
        self.status_label.setText(
            self.tr("Interactive MuJoCo 3D viewer launched in separate window.")
        )

    def _on_export_blender_assets_clicked(self) -> None:
        target_dir = self.mouse_mesh_dir_edit.text().strip() or str(
            Path.cwd() / "output" / "blender_mouse_digital_twin" / "mujoco_assets"
        )
        try:
            cmd = build_blender_export_assets_command(
                target_dir,
                blender_executable=self._runtime_status.blender_executable,
            )
        except FileNotFoundError as exc:
            QtWidgets.QMessageBox.warning(self, self.tr("Blender Export"), str(exc))
            return

        def _task(
            log_callback: Callable[[str], None],
            progress_callback: Callable[[int, str], None],
            cancel_event: threading.Event,
        ) -> str:
            log_callback(f"Running Blender asset export: {' '.join(cmd)}")
            progress_callback(15, "Exporting deformable mouse skin in Blender…")
            timeout_sec = 300.0
            deadline = time.monotonic() + timeout_sec
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                try:
                    while proc.poll() is None:
                        if cancel_event.is_set():
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=2.0)
                            raise InterruptedError("Blender export canceled.")
                        if time.monotonic() >= deadline:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=2.0)
                            raise RuntimeError(
                                f"Blender export timed out after {int(timeout_sec)}s."
                            )
                        time.sleep(0.1)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=2.0)
                if proc.returncode != 0:
                    log_file.seek(0)
                    tail = log_file.read()[-1600:].strip()
                    raise RuntimeError(
                        f"Blender export failed (exit {proc.returncode}):\n{tail}"
                    )
            progress_callback(100, "Blender skin assets exported.")
            return target_dir

        def _done(exported_dir: str) -> None:
            self.mouse_mesh_dir_edit.setText(exported_dir)
            self._refresh_blender_asset_badge()
            self.refresh_runtime_status(include_external=False)
            self.status_label.setText(self.tr("Blender deformable skin assets ready."))

        self._start_worker(
            _task,
            busy_label=self.tr("Exporting Blender skin assets…"),
            on_success=_done,
            indeterminate=True,
        )

    def display_run_summary(self, run: MouseSimulationRunSummary) -> None:
        """Populate Preview, Ethogram Timeline, Metrics Table & action buttons for a run."""
        self._current_run = run
        task_label = MOUSE_TASK_DISPLAY_NAMES.get(run.task, run.task)
        strain_label = (
            f"{run.strain} + {run.partner_strain}" if run.partner_strain else run.strain
        )
        self.preview_run_label.setText(
            f"{task_label}  ({strain_label}, {run.duration_sec:.1f}s)"
        )

        # Populate frame picker (Contact Sheet + Keyframes)
        self.preview_frame_combo.blockSignals(True)
        self.preview_frame_combo.clear()
        if run.contact_sheet_path and run.contact_sheet_path.is_file():
            self.preview_frame_combo.addItem(
                self.tr("2×2 Contact Sheet"), str(run.contact_sheet_path)
            )
        for idx, kf in enumerate(run.keyframe_paths):
            if kf.is_file():
                self.preview_frame_combo.addItem(f"Keyframe {idx + 1}", str(kf))
        self.preview_frame_combo.blockSignals(False)

        if self.preview_frame_combo.count() > 0:
            self.preview_frame_combo.setCurrentIndex(0)
            self._on_preview_frame_changed()
        else:
            self.preview_widget.clear_preview(
                self.tr(
                    "Physics completed without video rendering.\n"
                    "Enable 'Render MP4 Video & 2×2 Contact Sheet' to generate visual previews."
                )
            )

        # Populate Ethogram Timeline
        self.ethogram_widget.set_ethogram(
            run.ethogram_bouts,
            duration_sec=run.duration_sec,
            behavior_fractions=run.metrics.get("behavior_fractions")
            if isinstance(run.metrics.get("behavior_fractions"), dict)
            else None,
        )

        # Populate Metrics Table
        rows = [
            (k.replace("_", " ").title(), _format_metric_value(v))
            for k, v in run.metrics.items()
            if k not in {"task"}
        ]
        self.metrics_table.setRowCount(len(rows))
        for r_idx, (k_text, v_text) in enumerate(rows):
            self.metrics_table.setItem(r_idx, 0, QtWidgets.QTableWidgetItem(k_text))
            self.metrics_table.setItem(r_idx, 1, QtWidgets.QTableWidgetItem(v_text))

        self.open_3d_track_btn.setEnabled(
            bool(run.annolid_ndjson_path and run.annolid_ndjson_path.is_file())
        )
        self.open_video_btn.setEnabled(
            bool(run.video_path and run.video_path.is_file())
        )
        self.open_boris_btn.setEnabled(
            bool(run.boris_csv_path and run.boris_csv_path.is_file())
        )

    def _on_preview_frame_changed(self) -> None:
        img_path = self.preview_frame_combo.currentData()
        if img_path:
            self.preview_widget.set_image(str(img_path))

    def _on_open_current_3d_track(self) -> None:
        if self._current_run and self._current_run.annolid_ndjson_path:
            self.openSimulationInViewerRequested.emit(
                str(self._current_run.annolid_ndjson_path)
            )

    def _on_open_current_video(self) -> None:
        if self._current_run and self._current_run.video_path:
            self.openVideoInAppRequested.emit(str(self._current_run.video_path))

    def _on_open_current_boris(self) -> None:
        if self._current_run and self._current_run.boris_csv_path:
            self._open_local_path(str(self._current_run.boris_csv_path))

    def _open_local_path(self, path_str: str) -> None:
        if not path_str:
            return
        target = Path(path_str).expanduser()
        if target.exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(target.resolve()))
            )

    # ------------------------------------------------------------------ #
    # Tab 3 Actions: Pose-to-Simulation Replay
    # ------------------------------------------------------------------ #

    def _on_generate_template_clicked(self) -> None:
        backend = str(self.replay_backend_combo.currentData() or "mouse_mujoco")
        default_dir = (
            Path(self.replay_input_edit.text().strip()).parent
            if self.replay_input_edit.text().strip()
            else Path(self.mouse_out_dir_edit.text().strip() or str(Path.home()))
        )
        default_file = default_dir / f"{backend}_mapping_template.json"
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Save Simulation Mapping Template"),
            str(default_file),
            self.tr("JSON Mapping (*.json)"),
        )
        if not out_path:
            return
        saved = generate_mapping_template_file(backend, out_path)
        self.replay_mapping_edit.setText(str(saved))
        self._append_log(f"Generated {backend} mapping template: {saved}")
        self.status_label.setText(self.tr(f"Saved mapping template: {saved.name}"))

    def _on_run_pose_replay_clicked(self) -> None:
        input_path = self.replay_input_edit.text().strip()
        mapping_path = self.replay_mapping_edit.text().strip()
        if not input_path or not mapping_path:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Pose-to-Simulation Replay"),
                self.tr("Both Pose Input and Keypoint Mapping files are required."),
            )
            return

        backend = str(self.replay_backend_combo.currentData() or "mouse_mujoco")
        out_path = self.replay_output_edit.text().strip() or str(
            build_default_output_path(input_path, backend=backend)
        )
        req = SimulationRunRequest(
            backend=backend,
            input_path=input_path,
            mapping_path=mapping_path,
            out_ndjson=out_path,
            pose_schema=self.replay_schema_edit.text().strip() or None,
            depth_ndjson=self.replay_depth_edit.text().strip() or None,
            video_name=self.replay_video_name_edit.text().strip() or None,
            default_z=float(self.replay_default_z_spin.value()),
            dry_run=bool(self.replay_dry_run_box.isChecked()),
            smooth_mode=str(self.replay_smooth_combo.currentData() or "none"),
            fps=float(self.replay_fps_spin.value()),
            max_gap_frames=int(self.replay_max_gap_spin.value()),
        )
        open_viewer = bool(self.replay_open_viewer_box.isChecked())

        def _task(
            log_callback: Callable[[str], None],
            progress_callback: Callable[[int, str], None],
            cancel_event: threading.Event,
        ) -> str:
            _ = cancel_event
            log_callback(f"Running pose-to-sim workflow ({backend}) on {input_path}…")
            progress_callback(20, f"Running {backend} pose replay…")
            result_path = str(self._run_pose_workflow_fn(req))
            progress_callback(100, "Pose-to-simulation replay complete.")
            log_callback(f"Wrote simulation NDJSON: {result_path}")
            return result_path

        def _done(result_path: str) -> None:
            self.replay_output_edit.setText(result_path)
            self.status_label.setText(self.tr("Pose-to-simulation replay ready."))
            if open_viewer:
                self.openSimulationInViewerRequested.emit(result_path)

        self._start_worker(
            _task,
            busy_label=self.tr("Running pose-to-simulation replay…"),
            on_success=_done,
            indeterminate=True,
        )

    # ------------------------------------------------------------------ #
    # Tab 4 Actions: Run History & Comparison
    # ------------------------------------------------------------------ #

    def refresh_history(self, *, select_latest_if_empty: bool = False) -> None:
        out_dir = self.mouse_out_dir_edit.text().strip() or str(
            default_mouse_sim_output_dir()
        )
        self.history_dir_label.setText(f"Output Folder: {out_dir}")
        self._history_runs = discover_simulation_runs(out_dir)
        self.history_table.setRowCount(len(self._history_runs))

        for row_idx, run in enumerate(self._history_runs):
            strain_txt = (
                f"{run.strain} + {run.partner_strain}"
                if run.partner_strain
                else run.strain
            )
            cells = [
                MOUSE_TASK_DISPLAY_NAMES.get(run.task, run.task),
                strain_txt,
                f"{safe_float(run.duration_sec, 0.0):.1f}",
                f"{safe_float(run.metrics.get('total_distance_m'), 0.0):.3f}",
                f"{safe_float(run.metrics.get('peak_speed_mps'), 0.0):.3f}",
                str(
                    safe_int(
                        run.metrics.get("n_ethogram_bouts"), len(run.ethogram_bouts)
                    )
                ),
                summarize_key_assay_readout(run.metrics),
            ]
            for col_idx, text in enumerate(cells):
                self.history_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(text)
                )

        if select_latest_if_empty and self._current_run is None and self._history_runs:
            self.display_run_summary(self._history_runs[0])

    def _selected_history_runs(self) -> List[MouseSimulationRunSummary]:
        rows = sorted(
            {idx.row() for idx in self.history_table.selectionModel().selectedRows()}
        )
        return [self._history_runs[r] for r in rows if 0 <= r < len(self._history_runs)]

    def _on_inspect_selected_history_run(self) -> None:
        selected = self._selected_history_runs()
        if not selected:
            return
        self.display_run_summary(selected[0])
        self.select_tab("mouse_mujoco")

    def _on_open_selected_history_3d(self) -> None:
        selected = self._selected_history_runs()
        if selected and selected[0].annolid_ndjson_path:
            self.openSimulationInViewerRequested.emit(
                str(selected[0].annolid_ndjson_path)
            )

    def _on_compare_selected_history_runs(self) -> None:
        selected = self._selected_history_runs()
        if not selected:
            self.comparison_text.setPlainText(
                self.tr(
                    "Select one or more runs in the table above to inspect or compare."
                )
            )
            return
        lines: List[str] = []
        header = (
            f"{'Assay':<28} {'Strain':<16} {'Dist(m)':>8} "
            f"{'Peak(m/s)':>10} {'Bouts':>6}  Key Readout"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for run in selected:
            strain_txt = (
                f"{run.strain}+{run.partner_strain}"
                if run.partner_strain
                else run.strain
            )
            lines.append(
                f"{MOUSE_TASK_DISPLAY_NAMES.get(run.task, run.task):<28} "
                f"{strain_txt:<16} "
                f"{safe_float(run.metrics.get('total_distance_m'), 0.0):>8.3f} "
                f"{safe_float(run.metrics.get('peak_speed_mps'), 0.0):>10.3f} "
                f"{safe_int(run.metrics.get('n_ethogram_bouts'), len(run.ethogram_bouts)):>6d}  "
                f"{summarize_key_assay_readout(run.metrics)}"
            )
        self.comparison_text.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ #
    # Lifecycle Cleanup
    # ------------------------------------------------------------------ #

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        for worker in list(self._active_workers):
            retire_worker_thread(
                worker,
                wait_ms=1500,
                disconnect_signals=(
                    "logLine",
                    "progressChanged",
                    "succeeded",
                    "failed",
                    "finished",
                ),
            )
        self._active_workers.clear()
        self._worker = None
        for proc in list(self._viewer_processes):
            try:
                if proc.state() != QtCore.QProcess.NotRunning:
                    proc.terminate()
                    wait_fn = getattr(proc, "waitForFinished", None)
                    if callable(wait_fn) and not wait_fn(1500):
                        proc.kill()
                        wait_fn(500)
                proc.deleteLater()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Ignoring MuJoCo viewer process cleanup error", exc_info=True
                )
        self._viewer_processes.clear()
        super().closeEvent(event)


__all__ = ["SimulationStudioDialog"]
