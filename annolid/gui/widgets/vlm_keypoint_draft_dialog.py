"""Non-modal VLM Keypoint Draft Studio dialog (Kawakita 2026, arXiv:2612.13460v1).

Implements the interactive zero-shot VLM keypoint annotation, confidence-guided
selective human review, multi-model consensus flagging, and downstream pose
export/training workflow directly integrated with Annolid's main canvas:

1. Define & Prompt — pick a PoseSchema preset (MARS, Mirror-mouse, AP-10K,
   Mouse, Rat, Fly, Fish, Human COCO) or custom schema, edit plain-language
   keypoint descriptions, configure target animal(s) / auto-crop from shapes,
   occlusion policy, coordinate scale, primary VLM + optional secondary
   verifiers, and inspect the live zero-shot prompt.
2. Draft & Batch — run a single-frame pilot directly on the active canvas
   frame (with instant Undo-safe apply), sample frames from a video or pick an
   image folder, run resumable batch drafting with cooperative Cancel, strict
   manual-edit preservation, and live token/USD cost tracking.
3. Selective Review Queue — prioritize lowest-confidence and highest-disagreement
   keypoints (default confidence threshold 0.70), double-click to jump the main
   canvas straight to the frame & keypoint, mark verified (clearing draft
   confidence), or re-draft flagged keypoints after refining prompt wording.
4. Export & Train — export to DeepLabCut (project/CSV/H5), SLEAP (.slp), or
   COCO Keypoints, or hand off directly to Annolid FastPose Studio or Pose
   Estimation Workbench.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import (
    PoseSchema,
    default_keypoint_descriptions,
    find_pose_schema_in_dir,
    get_pose_schema_preset,
    list_pose_schema_presets,
)
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.widgets._qc_ui_helpers import (
    SortableTableWidgetItem,
    apply_status_label_style,
)
from annolid.services.vlm_keypoint_draft import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CROP_PADDING_RATIO,
    DEFAULT_DISAGREEMENT_CUTOFF,
    FrameKeypointDraft,
    KeypointDefinition,
    KeypointDraftConfig,
    KeypointDraftSession,
    ReviewQueueItem,
    SESSION_FILENAME,
    TargetAnimalSpec,
    VLMModelSpec,
    build_keypoint_draft_prompt,
    build_pose_schema_from_draft_config,
    draft_keypoints_for_image,
    export_keypoint_draft_dataset,
    mark_session_keypoint_verified,
    merge_vlm_draft_into_labelme_payload,
    resolve_coord_scale,
    run_vlm_keypoint_draft_batch,
    sync_session_with_labelme_dir,
)
from annolid.utils.llm_settings import (
    list_providers,
    load_llm_settings,
    provider_label,
    resolve_llm_config,
)


class _VLMKeypointDraftWorker(QtCore.QThread):
    """Background worker for VLM keypoint drafting & export off the GUI thread."""

    progressUpdated = QtCore.Signal(str, int, int, object)
    finishedResult = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)

    def __init__(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, Any]], None], threading.Event], Any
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

    def _emit_progress(self, current: int, total: int, info: Dict[str, Any]) -> None:
        self.progressUpdated.emit(
            self._task_name, int(current), int(total), dict(info or {})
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


class VLMKeypointDraftWidget(QtWidgets.QWidget):
    """Four-tab VLM Keypoint Draft Studio embeddable in a dialog or dock."""

    jumpToFrameRequested = QtCore.Signal(int)
    openImageRequested = QtCore.Signal(str)
    openDirectoryRequested = QtCore.Signal(str)
    openFastPoseStudioRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)
    applyFrameDraftRequested = QtCore.Signal(object, object)

    _TAB_KEYS = ("define", "draft", "review", "export")

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "define",
        vlm_callable: Optional[Callable[..., Any]] = None,
        parent: Optional[QtCore.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._vlm_callable = vlm_callable
        self._active_worker: Optional[_VLMKeypointDraftWorker] = None
        self._session: Optional[KeypointDraftSession] = None
        self._last_single_draft: Optional[FrameKeypointDraft] = None
        self._review_items: List[ReviewQueueItem] = []
        self._loaded_schema: Optional[PoseSchema] = None

        self._build_ui()
        self._load_provider_defaults()
        self._load_preset_into_table("Mouse CalMS21 / MARS (7 keypoints)")
        self.apply_owner_context()
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header banner with quick navigation & live cost badge
        header_box = QtWidgets.QGroupBox(
            "VLM Keypoint Draft Studio (Zero-Shot Pose Prelabeling)"
        )
        header_v = QtWidgets.QVBoxLayout(header_box)
        header_v.setSpacing(4)
        top_row = QtWidgets.QHBoxLayout()
        subtitle = QtWidgets.QLabel(
            "Describe keypoints in plain language, draft labels with calibrated PCK@10% confidence "
            "or multi-model consensus, review flagged points on the canvas, and export to DeepLabCut, "
            "SLEAP, or FastPose Studio."
        )
        subtitle.setWordWrap(True)
        top_row.addWidget(subtitle, 1)

        self.cost_badge_label = QtWidgets.QLabel("Cost: $0.0000 ($0.00 / 100 frames)")
        self.cost_badge_label.setStyleSheet(
            "font-weight: 600; color: #0f766e; padding: 2px 8px; "
            "border: 1px solid #99f6e4; border-radius: 4px; background: #f0fdfa;"
        )
        top_row.addWidget(self.cost_badge_label)
        header_v.addLayout(top_row)
        root.addWidget(header_box)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(_scroll_wrap(self._build_define_tab()), "1. Define && Prompt")
        self.tabs.addTab(_scroll_wrap(self._build_draft_tab()), "2. Draft && Batch")
        self.tabs.addTab(self._build_review_tab(), "3. Selective Review Queue")
        self.tabs.addTab(_scroll_wrap(self._build_export_tab()), "4. Export && Train")
        root.addWidget(self.tabs, 1)

        # Bottom status & cooperative cancel bar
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
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.progress_bar)
        status_row.addWidget(self.cancel_btn)
        root.addLayout(status_row)

    def _build_define_tab(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(8)

        # Schema & presets
        schema_box = QtWidgets.QGroupBox(
            "Anatomical Keypoints & Plain-Language Definitions"
        )
        sv = QtWidgets.QVBoxLayout(schema_box)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Preset:"))
        self.preset_combo = QtWidgets.QComboBox()
        for preset_name in list_pose_schema_presets():
            self.preset_combo.addItem(preset_name)
        preset_row.addWidget(self.preset_combo, 1)

        load_preset_btn = QtWidgets.QPushButton("Load Preset")
        load_preset_btn.clicked.connect(
            lambda: self._load_preset_into_table(self.preset_combo.currentText())
        )
        preset_row.addWidget(load_preset_btn)

        load_schema_btn = QtWidgets.QPushButton("Load pose_schema…")
        load_schema_btn.clicked.connect(self._on_load_schema_file)
        preset_row.addWidget(load_schema_btn)

        save_schema_btn = QtWidgets.QPushButton("Save pose_schema…")
        save_schema_btn.clicked.connect(self._on_save_schema_file)
        preset_row.addWidget(save_schema_btn)
        sv.addLayout(preset_row)

        self.kp_table = QtWidgets.QTableWidget(0, 2)
        self.kp_table.setHorizontalHeaderLabels(
            ["Keypoint Name", "Plain-Language Definition (for VLM prompt)"]
        )
        self.kp_table.horizontalHeader().setStretchLastSection(True)
        self.kp_table.setColumnWidth(0, 175)
        self.kp_table.setMinimumHeight(190)
        self.kp_table.itemChanged.connect(self._refresh_prompt_preview)
        sv.addWidget(self.kp_table)

        kp_btn_row = QtWidgets.QHBoxLayout()
        add_kp_btn = QtWidgets.QPushButton("+ Add Keypoint")
        add_kp_btn.clicked.connect(self._on_add_keypoint_row)
        del_kp_btn = QtWidgets.QPushButton("Remove Selected")
        del_kp_btn.clicked.connect(self._on_remove_keypoint_rows)
        fill_desc_btn = QtWidgets.QPushButton("Auto-fill Descriptions")
        fill_desc_btn.clicked.connect(self._on_autofill_descriptions)
        kp_btn_row.addWidget(add_kp_btn)
        kp_btn_row.addWidget(del_kp_btn)
        kp_btn_row.addWidget(fill_desc_btn)
        kp_btn_row.addStretch(1)
        sv.addLayout(kp_btn_row)
        layout.addWidget(schema_box)

        # Target animal & prompting protocol
        target_box = QtWidgets.QGroupBox("Target Animal, Occlusion & Prompt Protocol")
        tf = QtWidgets.QFormLayout(target_box)

        self.target_instance_edit = QtWidgets.QLineEdit("mouse")
        self.target_instance_edit.setPlaceholderText(
            "Instance label(s), comma-separated (e.g. black_mouse, white_mouse)"
        )
        self.target_instance_edit.textChanged.connect(self._refresh_prompt_preview)
        tf.addRow("Target instance(s):", self.target_instance_edit)

        self.target_desc_edit = QtWidgets.QLineEdit()
        self.target_desc_edit.setPlaceholderText(
            "Optional plain-language target description (e.g. black-coated mouse; separate multiple with ';')"
        )
        self.target_desc_edit.textChanged.connect(self._refresh_prompt_preview)
        tf.addRow("Target description(s):", self.target_desc_edit)

        self.view_context_edit = QtWidgets.QLineEdit()
        self.view_context_edit.setPlaceholderText(
            "Optional camera/view context (e.g. overhead view of open-field arena; side + mirror underside)"
        )
        self.view_context_edit.textChanged.connect(self._refresh_prompt_preview)
        tf.addRow("Camera / view context:", self.view_context_edit)

        proto_row = QtWidgets.QHBoxLayout()
        self.occlusion_combo = QtWidgets.QComboBox()
        self.occlusion_combo.addItem(
            "Estimate occluded parts (MARS style)", "estimate_occluded"
        )
        self.occlusion_combo.addItem(
            "Visible / occluded / out-of-frame (Mirror-mouse style)",
            "visible_or_out_of_frame",
        )
        self.occlusion_combo.addItem(
            "Visible / inferred-occluded / unknown (AP-10K style)",
            "visible_occluded_unknown",
        )
        self.occlusion_combo.currentIndexChanged.connect(self._refresh_prompt_preview)
        proto_row.addWidget(self.occlusion_combo, 1)

        proto_row.addWidget(QtWidgets.QLabel("Coords:"))
        self.coord_scale_combo = QtWidgets.QComboBox()
        self.coord_scale_combo.addItem("Auto (paper protocol)", "auto")
        self.coord_scale_combo.addItem("0-1000 normalized", "norm_1000")
        self.coord_scale_combo.addItem("Image pixels", "pixels")
        self.coord_scale_combo.currentIndexChanged.connect(self._refresh_prompt_preview)
        proto_row.addWidget(self.coord_scale_combo)
        tf.addRow("Protocol:", proto_row)

        crop_row = QtWidgets.QHBoxLayout()
        self.crop_from_shapes_cb = QtWidgets.QCheckBox(
            "Auto-crop around existing polygon/box animal shapes (AP-10K style)"
        )
        self.crop_from_shapes_cb.setToolTip(
            "When frames already contain SAM/Cutie/YOLO animal polygons or rectangles, crop each target animal with padding before prompting the VLM and project keypoints back to full-frame pixels."
        )
        self.crop_from_shapes_cb.toggled.connect(self._refresh_prompt_preview)
        crop_row.addWidget(self.crop_from_shapes_cb)

        self.request_conf_cb = QtWidgets.QCheckBox(
            "Request calibrated PCK@10% confidence"
        )
        self.request_conf_cb.setChecked(True)
        self.request_conf_cb.toggled.connect(self._refresh_prompt_preview)
        crop_row.addWidget(self.request_conf_cb)
        crop_row.addStretch(1)
        tf.addRow("Options:", crop_row)
        layout.addWidget(target_box)

        # VLM model & optional multi-model consensus verifiers
        model_box = QtWidgets.QGroupBox("Vision-Language Model & Multi-Model Consensus")
        mf = QtWidgets.QFormLayout(model_box)

        prim_row = QtWidgets.QHBoxLayout()
        self.provider_combo = QtWidgets.QComboBox()
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        prim_row.addWidget(self.provider_combo)

        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.editTextChanged.connect(self._refresh_prompt_preview)
        prim_row.addWidget(self.model_combo, 1)

        self.effort_combo = QtWidgets.QComboBox()
        for eff in ("", "low", "medium", "high", "xhigh"):
            self.effort_combo.addItem(eff or "Effort: auto", eff)
        prim_row.addWidget(self.effort_combo)
        mf.addRow("Primary VLM:", prim_row)

        self.verifiers_edit = QtWidgets.QLineEdit()
        self.verifiers_edit.setPlaceholderText(
            "Optional 1-2 secondary verifier VLMs, comma-separated (e.g. gemini:gemini-4-carbon, openai:gpt-4o)"
        )
        mf.addRow("Consensus verifier(s):", self.verifiers_edit)

        cons_row = QtWidgets.QHBoxLayout()
        self.consensus_mode_combo = QtWidgets.QComboBox()
        self.consensus_mode_combo.addItem(
            "Primary coords + flag disagreement (paper rule)", "primary"
        )
        self.consensus_mode_combo.addItem(
            "Coordinate-wise median across agreeing models", "median"
        )
        cons_row.addWidget(self.consensus_mode_combo, 1)

        cons_row.addWidget(QtWidgets.QLabel("Disagreement cutoff (d/diag):"))
        self.disagreement_spin = QtWidgets.QDoubleSpinBox()
        self.disagreement_spin.setRange(0.005, 0.50)
        self.disagreement_spin.setSingleStep(0.005)
        self.disagreement_spin.setDecimals(3)
        self.disagreement_spin.setValue(DEFAULT_DISAGREEMENT_CUTOFF)
        cons_row.addWidget(self.disagreement_spin)
        mf.addRow("Consensus policy:", cons_row)
        layout.addWidget(model_box)

        # Prompt preview
        preview_box = QtWidgets.QGroupBox("Live Zero-Shot Prompt Preview")
        pv = QtWidgets.QVBoxLayout(preview_box)
        self.prompt_preview = QtWidgets.QPlainTextEdit()
        self.prompt_preview.setReadOnly(True)
        self.prompt_preview.setMinimumHeight(130)
        self.prompt_preview.setMaximumHeight(200)
        pv.addWidget(self.prompt_preview)
        layout.addWidget(preview_box)

        return panel

    def _build_draft_tab(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(8)

        # Single-frame pilot section
        pilot_box = QtWidgets.QGroupBox(
            "Single-Frame Pilot (Inspect & Refine Prompt Early)"
        )
        pv = QtWidgets.QVBoxLayout(pilot_box)
        pilot_hint = QtWidgets.QLabel(
            "Tip from Kawakita (2026): Draft 1-5 representative frames first. If the VLM shows a systematic "
            "offset on an ambiguous landmark (e.g. tail midpoint), refine its plain-language definition in Tab 1 "
            "before scaling to a full training batch."
        )
        pilot_hint.setWordWrap(True)
        pv.addWidget(pilot_hint)

        pilot_row = QtWidgets.QHBoxLayout()
        self.draft_current_btn = QtWidgets.QPushButton("Draft Current Canvas Frame")
        self.draft_current_btn.setStyleSheet("font-weight: 600;")
        self.draft_current_btn.clicked.connect(self._on_draft_current_frame_clicked)
        pilot_row.addWidget(self.draft_current_btn)

        self.apply_canvas_cb = QtWidgets.QCheckBox("Apply directly to active canvas")
        self.apply_canvas_cb.setChecked(True)
        pilot_row.addWidget(self.apply_canvas_cb)
        pilot_row.addStretch(1)
        pv.addLayout(pilot_row)
        layout.addWidget(pilot_box)

        # Batch annotation section
        batch_box = QtWidgets.QGroupBox(
            "Resumable Batch Drafting (Image Folder or Video)"
        )
        bf = QtWidgets.QFormLayout(batch_box)

        src_row = QtWidgets.QHBoxLayout()
        self.source_edit = QtWidgets.QLineEdit()
        self.source_edit.setPlaceholderText(
            "Path to image folder, single image, or video file (.mp4/.avi/.mov)"
        )
        src_dir_btn = QtWidgets.QPushButton("Folder…")
        src_dir_btn.clicked.connect(
            lambda: self._browse_dir(self.source_edit, "Select Image Folder")
        )
        src_file_btn = QtWidgets.QPushButton("Video/Image…")
        src_file_btn.clicked.connect(
            lambda: self._browse_file(
                self.source_edit,
                "Select Video or Image",
                "Media (*.mp4 *.avi *.mov *.mkv *.png *.jpg *.jpeg *.tif *.tiff);;All Files (*)",
            )
        )
        src_row.addWidget(self.source_edit, 1)
        src_row.addWidget(src_dir_btn)
        src_row.addWidget(src_file_btn)
        bf.addRow("Input source:", src_row)

        out_row = QtWidgets.QHBoxLayout()
        self.output_dir_edit = QtWidgets.QLineEdit()
        self.output_dir_edit.setPlaceholderText(
            "Output directory for LabelMe JSONs, pose_schema.json & session manifest (defaults beside source)"
        )
        out_btn = QtWidgets.QPushButton("Browse…")
        out_btn.clicked.connect(
            lambda: self._browse_dir(self.output_dir_edit, "Select Output Directory")
        )
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(out_btn)
        bf.addRow("Output dir:", out_row)

        sample_row = QtWidgets.QHBoxLayout()
        sample_row.addWidget(QtWidgets.QLabel("Sample video frames:"))
        self.sample_frames_spin = QtWidgets.QSpinBox()
        self.sample_frames_spin.setRange(1, 5000)
        self.sample_frames_spin.setValue(25)
        sample_row.addWidget(self.sample_frames_spin)

        sample_row.addWidget(QtWidgets.QLabel("Min gap:"))
        self.min_gap_spin = QtWidgets.QSpinBox()
        self.min_gap_spin.setRange(1, 10000)
        self.min_gap_spin.setValue(10)
        self.min_gap_spin.setSuffix(" f")
        sample_row.addWidget(self.min_gap_spin)

        sample_row.addWidget(QtWidgets.QLabel("Pilot cap (0=all):"))
        self.pilot_limit_spin = QtWidgets.QSpinBox()
        self.pilot_limit_spin.setRange(0, 5000)
        self.pilot_limit_spin.setValue(0)
        sample_row.addWidget(self.pilot_limit_spin)
        sample_row.addStretch(1)
        bf.addRow("Sampling:", sample_row)

        flags_row = QtWidgets.QHBoxLayout()
        self.resume_cb = QtWidgets.QCheckBox("Resume interrupted batch")
        self.resume_cb.setChecked(True)
        flags_row.addWidget(self.resume_cb)

        self.preserve_manual_cb = QtWidgets.QCheckBox("Preserve manual edits on re-run")
        self.preserve_manual_cb.setChecked(True)
        flags_row.addWidget(self.preserve_manual_cb)

        self.redraft_flagged_cb = QtWidgets.QCheckBox("Re-draft flagged keypoints only")
        self.redraft_flagged_cb.setChecked(False)
        flags_row.addWidget(self.redraft_flagged_cb)
        flags_row.addStretch(1)
        bf.addRow("Batch safety:", flags_row)

        run_row = QtWidgets.QHBoxLayout()
        self.run_batch_btn = QtWidgets.QPushButton("Run Batch Keypoint Draft")
        self.run_batch_btn.setStyleSheet("font-weight: 600;")
        self.run_batch_btn.clicked.connect(self._on_run_batch_clicked)
        run_row.addWidget(self.run_batch_btn)

        self.load_session_btn = QtWidgets.QPushButton("Load Existing Session…")
        self.load_session_btn.clicked.connect(self._on_load_session_clicked)
        run_row.addWidget(self.load_session_btn)

        self.open_out_dir_btn = QtWidgets.QPushButton("Open Output Folder in Annolid")
        self.open_out_dir_btn.clicked.connect(self._on_open_output_in_annolid)
        run_row.addWidget(self.open_out_dir_btn)
        run_row.addStretch(1)
        bf.addRow("", run_row)
        layout.addWidget(batch_box)

        # Log output
        log_box = QtWidgets.QGroupBox("Run Log & Cost Breakdown")
        lv = QtWidgets.QVBoxLayout(log_box)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(170)
        lv.addWidget(self.log_view)
        layout.addWidget(log_box, 1)

        return panel

    def _build_review_tab(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(8)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.addWidget(QtWidgets.QLabel("Confidence threshold:"))
        self.conf_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.conf_threshold_spin.setRange(0.0, 1.0)
        self.conf_threshold_spin.setSingleStep(0.05)
        self.conf_threshold_spin.setDecimals(2)
        self.conf_threshold_spin.setValue(DEFAULT_CONFIDENCE_THRESHOLD)
        self.conf_threshold_spin.valueChanged.connect(self._refresh_review_table)
        ctrl_row.addWidget(self.conf_threshold_spin)

        self.only_flagged_cb = QtWidgets.QCheckBox("Flagged only")
        self.only_flagged_cb.setChecked(True)
        self.only_flagged_cb.toggled.connect(self._refresh_review_table)
        ctrl_row.addWidget(self.only_flagged_cb)

        self.include_verified_cb = QtWidgets.QCheckBox("Include verified")
        self.include_verified_cb.setChecked(False)
        self.include_verified_cb.toggled.connect(self._refresh_review_table)
        ctrl_row.addWidget(self.include_verified_cb)

        sync_btn = QtWidgets.QPushButton("Sync Canvas Edits")
        sync_btn.setToolTip(
            "Re-read LabelMe JSON files to reflect manual canvas adjustments & verified status"
        )
        sync_btn.clicked.connect(self._on_sync_session_clicked)
        ctrl_row.addWidget(sync_btn)

        verify_btn = QtWidgets.QPushButton("Mark Selected Verified")
        verify_btn.clicked.connect(self._on_mark_selected_verified)
        ctrl_row.addWidget(verify_btn)

        redraft_btn = QtWidgets.QPushButton("Re-draft Flagged Only")
        redraft_btn.clicked.connect(self._on_redraft_flagged_only)
        ctrl_row.addWidget(redraft_btn)
        ctrl_row.addStretch(1)
        layout.addLayout(ctrl_row)

        self.review_summary_label = QtWidgets.QLabel(
            "No VLM draft session loaded yet. Draft a frame or batch in Tab 2."
        )
        self.review_summary_label.setWordWrap(True)
        layout.addWidget(self.review_summary_label)

        self.review_table = QtWidgets.QTableWidget(0, 8)
        self.review_table.setHorizontalHeaderLabels(
            [
                "Frame",
                "Image",
                "Instance",
                "Keypoint",
                "Confidence",
                "Disagreement",
                "Reason(s)",
                "Status",
            ]
        )
        self.review_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.review_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.review_table.setSortingEnabled(True)
        self.review_table.horizontalHeader().setStretchLastSection(True)
        self.review_table.itemDoubleClicked.connect(self._on_review_item_activated)
        layout.addWidget(self.review_table, 1)

        hint = QtWidgets.QLabel(
            "Double-click any row to jump the main Annolid canvas to that frame and highlight the keypoint. "
            "Dragging a flagged point on the canvas automatically clears its draft confidence and locks your edit."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #475569; font-size: 11px;")
        layout.addWidget(hint)
        return panel

    def _build_export_tab(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(10)

        exp_box = QtWidgets.QGroupBox(
            "Export Drafted & Verified Labels (DeepLabCut / SLEAP / COCO)"
        )
        ef = QtWidgets.QFormLayout(exp_box)

        src_row = QtWidgets.QHBoxLayout()
        self.export_source_edit = QtWidgets.QLineEdit()
        self.export_source_edit.setPlaceholderText(
            "Directory containing drafted LabelMe JSONs"
        )
        exp_src_btn = QtWidgets.QPushButton("Browse…")
        exp_src_btn.clicked.connect(
            lambda: self._browse_dir(
                self.export_source_edit, "Select Drafted LabelMe Directory"
            )
        )
        src_row.addWidget(self.export_source_edit, 1)
        src_row.addWidget(exp_src_btn)
        ef.addRow("Draft directory:", src_row)

        self.export_format_combo = QtWidgets.QComboBox()
        self.export_format_combo.addItem(
            "DeepLabCut Training Project (CSV + H5 + config.yaml)", "deeplabcut_project"
        )
        self.export_format_combo.addItem("DeepLabCut Analysis CSV", "deeplabcut_csv")
        self.export_format_combo.addItem("DeepLabCut Analysis H5", "deeplabcut_h5")
        self.export_format_combo.addItem("SLEAP Labels (.slp)", "sleap_slp")
        self.export_format_combo.addItem("COCO Keypoints JSON", "coco_json")
        ef.addRow("Export format:", self.export_format_combo)

        dst_row = QtWidgets.QHBoxLayout()
        self.export_out_edit = QtWidgets.QLineEdit()
        self.export_out_edit.setPlaceholderText("Destination folder or file path")
        exp_dst_btn = QtWidgets.QPushButton("Browse…")
        exp_dst_btn.clicked.connect(
            lambda: self._browse_dir(self.export_out_edit, "Select Export Destination")
        )
        dst_row.addWidget(self.export_out_edit, 1)
        dst_row.addWidget(exp_dst_btn)
        ef.addRow("Output path:", dst_row)

        opts_row = QtWidgets.QHBoxLayout()
        self.export_exclude_flagged_cb = QtWidgets.QCheckBox(
            "Exclude unverified flagged keypoints"
        )
        self.export_exclude_flagged_cb.setChecked(False)
        opts_row.addWidget(self.export_exclude_flagged_cb)

        self.export_include_occluded_cb = QtWidgets.QCheckBox(
            "Include occluded keypoints"
        )
        self.export_include_occluded_cb.setChecked(True)
        opts_row.addWidget(self.export_include_occluded_cb)
        opts_row.addStretch(1)
        ef.addRow("Filter:", opts_row)

        self.export_btn = QtWidgets.QPushButton("Export Pose Training Labels")
        self.export_btn.setStyleSheet("font-weight: 600;")
        self.export_btn.clicked.connect(self._on_export_clicked)
        ef.addRow("", self.export_btn)
        layout.addWidget(exp_box)

        handoff_box = QtWidgets.QGroupBox(
            "Downstream Training & Quality Control in Annolid"
        )
        hv = QtWidgets.QHBoxLayout(handoff_box)
        self.open_fastpose_btn = QtWidgets.QPushButton("Train in FastPose Studio…")
        self.open_fastpose_btn.clicked.connect(self._on_open_fastpose_clicked)
        hv.addWidget(self.open_fastpose_btn)

        self.open_workbench_btn = QtWidgets.QPushButton(
            "Inspect in Pose Workbench (QC / Eval)…"
        )
        self.open_workbench_btn.clicked.connect(
            lambda: self.openPoseWorkbenchRequested.emit("qc")
        )
        hv.addWidget(self.open_workbench_btn)
        hv.addStretch(1)
        layout.addWidget(handoff_box)

        layout.addStretch(1)
        return panel

    # ------------------------------------------------------------------
    # Context, provider & schema helpers
    # ------------------------------------------------------------------
    def select_tab(self, key: str) -> None:
        raw = str(key or "define").strip().lower()
        if raw in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(raw))

    def _load_provider_defaults(self) -> None:
        try:
            settings = load_llm_settings()
        except Exception:
            settings = {}
        providers = (
            list_providers(settings)
            if settings
            else [
                "gemini",
                "openai",
                "anthropic",
                "openrouter",
                "ollama",
                "antigravity_cli",
            ]
        )
        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for p in providers:
            self.provider_combo.addItem(provider_label(settings, p), p)
        default_prov = str(settings.get("provider") or "gemini").strip().lower()
        # Prefer Gemini or Antigravity CLI when configured with Gemini 4 Neon, else active provider.
        idx = self.provider_combo.findData(default_prov)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        self.provider_combo.blockSignals(False)
        self._populate_models_for_provider(settings)

    def _populate_models_for_provider(
        self, settings: Optional[Dict[str, Any]] = None
    ) -> None:
        if settings is None:
            try:
                settings = load_llm_settings()
            except Exception:
                settings = {}
        prov = str(self.provider_combo.currentData() or "gemini").strip().lower()
        resolved = resolve_llm_config(provider=prov, persist=False)
        models: List[str] = []
        if resolved.model:
            models.append(resolved.model)
        for m in resolved.preferred_models:
            if m and m not in models:
                models.append(m)
        if prov == "gemini" and "gemini-4-neon" not in models:
            models.insert(0, "gemini-4-neon")
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in models:
            self.model_combo.addItem(m)
        if models:
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)
        self._refresh_prompt_preview()

    def _on_provider_changed(self) -> None:
        self._populate_models_for_provider()

    def apply_owner_context(self) -> None:
        win = self._owner_window
        if win is None:
            return
        # Auto-discover active directory / video / pose schema from MainWindow.
        last_dir = str(getattr(win, "lastOpenDir", "") or "").strip()
        filename = str(getattr(win, "filename", "") or "").strip()
        video_path = str(getattr(win, "video_path", "") or "").strip()

        candidate_source = ""
        if last_dir and Path(last_dir).is_dir():
            candidate_source = last_dir
        elif video_path and Path(video_path).is_file():
            candidate_source = video_path
        elif filename and Path(filename).is_file():
            candidate_source = str(Path(filename).parent)

        if candidate_source and not self.source_edit.text().strip():
            self.source_edit.setText(candidate_source)
        if candidate_source and Path(candidate_source).is_dir():
            if not self.output_dir_edit.text().strip():
                self.output_dir_edit.setText(candidate_source)
            if not self.export_source_edit.text().strip():
                self.export_source_edit.setText(candidate_source)
            schema_path = find_pose_schema_in_dir(candidate_source)
            if schema_path is not None:
                with contextlib.suppress(Exception):
                    self._load_schema_into_table(PoseSchema.load(schema_path))
            sess_path = Path(candidate_source) / SESSION_FILENAME
            if sess_path.is_file() and self._session is None:
                with contextlib.suppress(Exception):
                    self._set_session(KeypointDraftSession.load(sess_path))

    def _load_preset_into_table(self, preset_name: str) -> None:
        if not str(preset_name or "").strip():
            return
        try:
            schema = get_pose_schema_preset(preset_name)
        except Exception:
            return
        self._load_schema_into_table(schema)

    def _load_schema_into_table(self, schema: PoseSchema) -> None:
        self._loaded_schema = schema
        descs = schema.resolved_keypoint_descriptions()
        self.kp_table.blockSignals(True)
        self.kp_table.setRowCount(0)
        for kp in schema.keypoints:
            row = self.kp_table.rowCount()
            self.kp_table.insertRow(row)
            self.kp_table.setItem(row, 0, QtWidgets.QTableWidgetItem(str(kp)))
            self.kp_table.setItem(row, 1, QtWidgets.QTableWidgetItem(descs.get(kp, "")))
        self.kp_table.blockSignals(False)
        if schema.instances:
            self.target_instance_edit.setText(", ".join(schema.instances))
        self._refresh_prompt_preview()

    def _on_add_keypoint_row(self) -> None:
        row = self.kp_table.rowCount()
        self.kp_table.insertRow(row)
        self.kp_table.setItem(row, 0, QtWidgets.QTableWidgetItem(f"keypoint_{row + 1}"))
        self.kp_table.setItem(
            row, 1, QtWidgets.QTableWidgetItem("Describe where to place this landmark.")
        )
        self._refresh_prompt_preview()

    def _on_remove_keypoint_rows(self) -> None:
        rows = sorted(
            {idx.row() for idx in self.kp_table.selectedIndexes()}, reverse=True
        )
        for r in rows:
            self.kp_table.removeRow(r)
        self._refresh_prompt_preview()

    def _on_autofill_descriptions(self) -> None:
        names: List[str] = []
        existing: Dict[str, str] = {}
        for row in range(self.kp_table.rowCount()):
            n_item = self.kp_table.item(row, 0)
            d_item = self.kp_table.item(row, 1)
            name = n_item.text().strip() if n_item is not None else ""
            desc = d_item.text().strip() if d_item is not None else ""
            if name:
                names.append(name)
                if desc:
                    existing[name] = desc
        filled = default_keypoint_descriptions(names, existing=existing)
        self.kp_table.blockSignals(True)
        for row in range(self.kp_table.rowCount()):
            n_item = self.kp_table.item(row, 0)
            if n_item is None:
                continue
            name = n_item.text().strip()
            if name in filled:
                self.kp_table.setItem(row, 1, QtWidgets.QTableWidgetItem(filled[name]))
        self.kp_table.blockSignals(False)
        self._refresh_prompt_preview()

    def _on_load_schema_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Pose Schema",
            self.source_edit.text().strip() or str(Path.cwd()),
            "Pose Schema (*.json *.yaml *.yml);;All Files (*)",
        )
        if not path:
            return
        try:
            schema = PoseSchema.load(path)
            self._load_schema_into_table(schema)
            self._set_status(f"Loaded pose schema from {path}")
        except Exception as exc:
            self._set_status(f"Failed to load pose schema: {exc}", level="error")

    def _on_save_schema_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Pose Schema with Keypoint Descriptions",
            str(
                Path(self.output_dir_edit.text().strip() or Path.cwd())
                / "pose_schema.json"
            ),
            "Pose Schema JSON (*.json);;Pose Schema YAML (*.yaml *.yml)",
        )
        if not path:
            return
        try:
            cfg = self.build_config()
            schema = build_pose_schema_from_draft_config(
                cfg, base_schema=self._loaded_schema
            )
            saved = schema.save(path)
            self._loaded_schema = schema
            self._set_status(f"Saved pose schema to {saved}")
        except Exception as exc:
            self._set_status(f"Failed saving pose schema: {exc}", level="error")

    def collect_keypoint_definitions(self) -> List[KeypointDefinition]:
        defs: List[KeypointDefinition] = []
        seen: set[str] = set()
        for row in range(self.kp_table.rowCount()):
            n_item = self.kp_table.item(row, 0)
            d_item = self.kp_table.item(row, 1)
            name = n_item.text().strip() if n_item is not None else ""
            desc = d_item.text().strip() if d_item is not None else ""
            if not name or name in seen:
                continue
            seen.add(name)
            defs.append(KeypointDefinition(name=name, description=desc))
        return defs

    def build_config(self) -> KeypointDraftConfig:
        kps = self.collect_keypoint_definitions()
        if not kps:
            raise ValueError("Please define at least one keypoint in Tab 1.")

        prov = str(self.provider_combo.currentData() or "gemini").strip().lower()
        mod = str(self.model_combo.currentText() or "").strip() or "gemini-4-neon"
        effort = str(self.effort_combo.currentData() or "").strip().lower()
        coord_scale = (
            str(self.coord_scale_combo.currentData() or "auto").strip().lower()
        )
        primary = VLMModelSpec(
            provider=prov,
            model=mod,
            reasoning_effort=effort,
            coord_scale=coord_scale,
        )

        verifiers: List[VLMModelSpec] = []
        raw_verifiers = self.verifiers_edit.text().strip()
        if raw_verifiers:
            for token in raw_verifiers.split(","):
                tok = token.strip()
                if tok:
                    verifiers.append(VLMModelSpec.parse(tok, default_provider=prov))

        inst_names = [
            s.strip() for s in self.target_instance_edit.text().split(",") if s.strip()
        ]
        inst_descs = [
            s.strip() for s in self.target_desc_edit.text().split(";") if s.strip()
        ]
        targets: List[TargetAnimalSpec] = []
        if inst_names:
            for idx, inst in enumerate(inst_names):
                desc = (
                    inst_descs[idx]
                    if idx < len(inst_descs)
                    else (inst_descs[0] if len(inst_names) == 1 and inst_descs else "")
                )
                targets.append(
                    TargetAnimalSpec(
                        instance_label=inst,
                        description=desc,
                        group_id=idx if len(inst_names) > 1 else None,
                    )
                )
        elif inst_descs:
            targets.append(
                TargetAnimalSpec(instance_label="animal", description=inst_descs[0])
            )

        return KeypointDraftConfig(
            keypoints=kps,
            primary_model=primary,
            verifiers=verifiers,
            targets=targets,
            view_context=self.view_context_edit.text().strip(),
            occlusion_policy=str(
                self.occlusion_combo.currentData() or "estimate_occluded"
            ),
            coord_scale=coord_scale,
            request_confidence=self.request_conf_cb.isChecked(),
            confidence_threshold=float(self.conf_threshold_spin.value()),
            disagreement_cutoff=float(self.disagreement_spin.value()),
            consensus_mode=str(self.consensus_mode_combo.currentData() or "primary"),
            crop_from_shapes=self.crop_from_shapes_cb.isChecked(),
            crop_padding_ratio=DEFAULT_CROP_PADDING_RATIO,
            preserve_manual_edits=self.preserve_manual_cb.isChecked(),
            redraft_flagged_only=self.redraft_flagged_cb.isChecked(),
            prefix_labels_with_instance=(len(targets) > 1),
        )

    def _refresh_prompt_preview(self) -> None:
        kps = self.collect_keypoint_definitions()
        if not kps:
            self.prompt_preview.setPlainText(
                "Add at least one keypoint above to preview the prompt."
            )
            return
        try:
            cfg = self.build_config()
            scale = resolve_coord_scale(
                cfg.primary_model,
                requested_scale=cfg.coord_scale,
                request_confidence=cfg.request_confidence,
            )
            text = build_keypoint_draft_prompt(
                keypoints=cfg.keypoints,
                image_width=640,
                image_height=480,
                coord_scale=scale,
                occlusion_policy=cfg.occlusion_policy,
                request_confidence=cfg.request_confidence,
                target_animal=cfg.resolved_targets()[0],
                view_context=cfg.view_context,
                is_cropped=cfg.crop_from_shapes,
            )
            self.prompt_preview.setPlainText(text)
        except Exception as exc:
            self.prompt_preview.setPlainText(f"Prompt preview unavailable: {exc}")

    # ------------------------------------------------------------------
    # Worker execution & task handlers
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool) -> None:
        for btn in (
            self.draft_current_btn,
            self.run_batch_btn,
            self.export_btn,
        ):
            btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        self.progress_bar.setVisible(busy)

    def _set_status(self, message: str, *, level: str = "info") -> None:
        self.status_label.setText(str(message))
        with contextlib.suppress(Exception):
            apply_status_label_style(self.status_label, level)

    def _append_log(self, text: str) -> None:
        self.log_view.appendPlainText(str(text))

    def _start_worker(
        self,
        task_name: str,
        fn: Callable[
            [Callable[[int, int, Dict[str, Any]], None], threading.Event], Any
        ],
    ) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._set_status(
                "Another VLM Keypoint Draft task is already running.", level="warn"
            )
            return
        worker = _VLMKeypointDraftWorker(task_name, fn, parent=self)
        worker.progressUpdated.connect(self._on_worker_progress)
        worker.finishedResult.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda: self._on_worker_cleanup(worker))
        self._active_worker = worker
        self._set_busy(True)
        self.progress_bar.setRange(0, 0)
        worker.start()

    def _on_cancel_clicked(self) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.request_cancel()
            self._set_status("Cancelling… saving resumable checkpoint.", level="warn")

    def _on_worker_cleanup(self, worker: _VLMKeypointDraftWorker) -> None:
        if self._active_worker is worker:
            self._active_worker = None
        self._set_busy(False)
        worker.deleteLater()

    def _on_worker_progress(
        self, task_name: str, current: int, total: int, info: Dict[str, Any]
    ) -> None:
        _ = task_name
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
        img_name = str(info.get("image") or "")
        cost_usd = float(info.get("cost_usd") or 0.0)
        flagged = info.get("flagged")
        suffix = f" · flagged={flagged}" if flagged is not None else ""
        self._set_status(
            f"Drafting {current}/{total}: {img_name}{suffix} · running cost ${cost_usd:.4f}"
        )
        self._append_log(
            f"[{current}/{total}] {img_name} ({info.get('status', 'ok')}{suffix})"
        )

    def _on_worker_failed(self, task_name: str, error: str) -> None:
        self._set_status(f"{task_name} stopped: {error}", level="error")
        self._append_log(f"ERROR ({task_name}): {error}")

    def _on_worker_finished(self, task_name: str, result: Any) -> None:
        if task_name == "single_frame":
            draft, schema_obj, cfg = result
            self._last_single_draft = draft
            self._update_cost_badge_from_frames([draft])
            self._append_log(
                f"Single-frame pilot finished: valid={draft.valid_count}, "
                f"flagged={draft.flagged_count}, cost=${draft.estimated_cost_usd:.5f}"
            )
            # Build a lightweight single-frame session so Tab 3 review queue works immediately.
            sess = KeypointDraftSession(
                output_dir=str(Path(draft.image_path).parent),
                source_path=draft.image_path,
                config=cfg,
                frames={Path(draft.image_path).name: draft},
            )
            self._set_session(sess)
            if self.apply_canvas_cb.isChecked():
                self.applyFrameDraftRequested.emit(draft, schema_obj)
            self._set_status(
                f"Pilot drafted {draft.valid_count} keypoint(s) ({draft.flagged_count} flagged for review).",
                level="ok",
            )
            if draft.flagged_count > 0:
                self.select_tab("review")
        elif task_name == "batch_draft":
            session: KeypointDraftSession = result
            self._set_session(session)
            stats = session.summary_stats()
            self._append_log(
                f"Batch completed: {stats['frames_completed']}/{stats['frames_total']} frames, "
                f"valid={stats['keypoints_valid']}/{stats['keypoints_total']}, "
                f"flagged={stats['keypoints_flagged']}, preserved_manual={stats['preserved_manual_keypoints']}, "
                f"est=${stats['cost']['total_cost_usd']:.4f} (${stats['cost']['cost_per_100_frames_usd']:.2f}/100 frames)."
            )
            self._set_status(
                f"Batch done: {stats['frames_completed']} frames, {stats['keypoints_flagged']} keypoints flagged for selective review.",
                level="ok",
            )
            self.export_source_edit.setText(session.output_dir)
            self.select_tab("review")
        elif task_name == "export":
            summary: Dict[str, Any] = result
            out_p = (
                summary.get("output_path")
                or summary.get("project_dir")
                or self.export_out_edit.text()
            )
            self._append_log(
                f"Exported pose labels -> {out_p} ({summary.get('target_format')})"
            )
            self._set_status(f"Exported pose labels to {out_p}", level="ok")

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------
    def _resolve_active_canvas_image_and_payload(
        self,
    ) -> tuple[str, int, Optional[Dict[str, Any]]]:
        win = self._owner_window
        img_path = ""
        frame_idx = 0
        existing_payload: Optional[Dict[str, Any]] = None
        if win is not None:
            img_path = str(getattr(win, "filename", "") or "").strip()
            raw_frame_idx = getattr(
                win,
                "frame_number",
                getattr(win, "current_frame_index", 0),
            )
            frame_idx = int(raw_frame_idx or 0)
            canvas = getattr(win, "canvas", None)
            if canvas is not None:
                shapes_dicts: List[Dict[str, Any]] = []
                for sh in getattr(canvas, "shapes", ()) or ():
                    pts = [
                        [float(p.x()), float(p.y())]
                        for p in (getattr(sh, "points", ()) or ())
                    ]
                    sh_dict: Dict[str, Any] = {
                        "label": str(getattr(sh, "label", "") or ""),
                        "points": pts,
                        "group_id": getattr(sh, "group_id", None),
                        "description": str(getattr(sh, "description", "") or ""),
                        "shape_type": str(
                            getattr(sh, "shape_type", "polygon") or "polygon"
                        ),
                        "flags": dict(getattr(sh, "flags", None) or {}),
                    }
                    other = getattr(sh, "other_data", None)
                    if isinstance(other, dict):
                        for k, v in other.items():
                            sh_dict.setdefault(k, v)
                    shapes_dicts.append(sh_dict)
                existing_payload = {
                    "shapes": shapes_dicts,
                    "imagePath": Path(img_path).name if img_path else "",
                }
        if not img_path or not Path(img_path).is_file():
            src = self.source_edit.text().strip()
            if src and Path(src).is_file():
                img_path = src
        if not img_path or not Path(img_path).is_file():
            raise ValueError(
                "No active image frame is open on the canvas (or specified in Input source)."
            )
        return img_path, frame_idx, existing_payload

    def _on_draft_current_frame_clicked(self) -> None:
        try:
            cfg = self.build_config()
            img_path, frame_idx, existing_payload = (
                self._resolve_active_canvas_image_and_payload()
            )
            schema_obj = build_pose_schema_from_draft_config(
                cfg, base_schema=self._loaded_schema
            )
        except Exception as exc:
            self._set_status(str(exc), level="error")
            return

        vlm_cb = self._vlm_callable

        def _work(_progress, cancel_event):
            draft = draft_keypoints_for_image(
                img_path,
                cfg,
                frame_index=frame_idx,
                existing_payload=existing_payload,
                cancel_event=cancel_event,
                vlm_callable=vlm_cb,
            )
            return draft, schema_obj, cfg

        self._set_status(f"Running zero-shot VLM pilot on {Path(img_path).name}…")
        self._start_worker("single_frame", _work)

    def _on_run_batch_clicked(self) -> None:
        src = self.source_edit.text().strip()
        if not src:
            self._set_status(
                "Select an image folder or video source first.", level="error"
            )
            return
        try:
            cfg = self.build_config()
        except Exception as exc:
            self._set_status(str(exc), level="error")
            return

        out_dir = self.output_dir_edit.text().strip() or None
        resume = self.resume_cb.isChecked()
        sample_n = int(self.sample_frames_spin.value())
        min_gap = int(self.min_gap_spin.value())
        pilot_cap = int(self.pilot_limit_spin.value()) or None
        base_schema = self._loaded_schema
        vlm_cb = self._vlm_callable

        def _work(progress, cancel_event):
            return run_vlm_keypoint_draft_batch(
                src,
                cfg,
                output_dir=out_dir,
                resume=resume,
                pilot_limit=pilot_cap,
                sample_frames=sample_n,
                min_frame_gap=min_gap,
                pose_schema=base_schema,
                progress_callback=progress,
                cancel_event=cancel_event,
                vlm_callable=vlm_cb,
            )

        self._set_status("Starting resumable VLM keypoint batch draft…")
        self._start_worker("batch_draft", _work)

    def _on_load_session_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Keypoint Draft Session",
            self.output_dir_edit.text().strip() or str(Path.cwd()),
            f"Keypoint Draft Session ({SESSION_FILENAME} *.json);;All Files (*)",
        )
        if not path:
            return
        try:
            session = KeypointDraftSession.load(path)
            self._set_session(session)
            self.source_edit.setText(session.source_path)
            self.output_dir_edit.setText(session.output_dir)
            self.export_source_edit.setText(session.output_dir)
            self._set_status(f"Loaded session from {path}", level="ok")
            self.select_tab("review")
        except Exception as exc:
            self._set_status(f"Failed loading session: {exc}", level="error")

    def _on_open_output_in_annolid(self) -> None:
        target = self.output_dir_edit.text().strip() or (
            self._session.output_dir if self._session is not None else ""
        )
        if target and Path(target).is_dir():
            self.openDirectoryRequested.emit(target)

    # ------------------------------------------------------------------
    # Review Queue & Sync
    # ------------------------------------------------------------------
    def _set_session(self, session: KeypointDraftSession) -> None:
        self._session = session
        self._update_cost_badge_from_frames(session.frames.values())
        self._refresh_review_table()

    def _update_cost_badge_from_frames(self, frames) -> None:
        from annolid.services.vlm_keypoint_draft import summarize_draft_costs

        summary = summarize_draft_costs(frames)
        unpriced = " · unpriced rate" if summary.has_unknown_pricing else ""
        self.cost_badge_label.setText(
            f"Cost: ${summary.total_cost_usd:.4f} "
            f"(${summary.cost_per_100_frames_usd:.2f} / 100 frames · "
            f"{summary.total_input_tokens + summary.total_output_tokens:,} tok{unpriced})"
        )

    def shutdown_worker(self, timeout_ms: int = 3000) -> None:
        """Cooperatively cancel and wait for any active background worker thread."""
        worker = self._active_worker
        if worker is not None and worker.isRunning():
            worker.request_cancel()
            worker.wait(max(100, int(timeout_ms)))

    def _refresh_review_table(self) -> None:
        if self._session is None:
            self._review_items = []
            self.review_table.setRowCount(0)
            return

        thr = float(self.conf_threshold_spin.value())
        cut = float(self.disagreement_spin.value())
        items = self._session.review_queue(
            confidence_threshold=thr,
            disagreement_cutoff=cut,
            only_flagged=self.only_flagged_cb.isChecked(),
            include_verified=self.include_verified_cb.isChecked(),
        )
        self._review_items = items

        stats = self._session.summary_stats()
        self.review_summary_label.setText(
            f"Frames: {stats['frames_completed']} completed | "
            f"Keypoints: {stats['keypoints_valid']}/{stats['keypoints_total']} valid ({stats['valid_rate']:.1%}) | "
            f"Showing {len(items)} review item(s) at conf < {thr:.2f} / disagreement > {cut:.3f} | "
            f"Verified: {stats['keypoints_verified']} | Preserved manual: {stats['preserved_manual_keypoints']}"
        )

        self.review_table.setSortingEnabled(False)
        self.review_table.setRowCount(0)
        for idx, item in enumerate(items):
            self.review_table.insertRow(idx)
            f_item = SortableTableWidgetItem(
                str(item.frame_index), sort_key=item.frame_index
            )
            f_item.setData(QtCore.Qt.UserRole, idx)
            self.review_table.setItem(idx, 0, f_item)
            self.review_table.setItem(
                idx, 1, QtWidgets.QTableWidgetItem(Path(item.image_path).name)
            )
            self.review_table.setItem(
                idx, 2, QtWidgets.QTableWidgetItem(item.instance_label)
            )
            self.review_table.setItem(
                idx, 3, QtWidgets.QTableWidgetItem(item.keypoint_name)
            )

            conf_str = f"{item.confidence:.2f}" if item.confidence is not None else "—"
            conf_sort = item.confidence if item.confidence is not None else -1.0
            c_item = SortableTableWidgetItem(conf_str, sort_key=conf_sort)
            if (
                item.confidence is not None
                and item.confidence < thr
                and not item.manual_verified
            ):
                c_item.setForeground(QtGui.QColor("#b45309"))
            self.review_table.setItem(idx, 4, c_item)

            dis_str = (
                f"{item.disagreement_norm:.4f}"
                if item.disagreement_norm is not None
                else "—"
            )
            dis_sort = (
                item.disagreement_norm if item.disagreement_norm is not None else -1.0
            )
            d_item = SortableTableWidgetItem(dis_str, sort_key=dis_sort)
            if (
                item.disagreement_norm is not None
                and item.disagreement_norm > cut
                and not item.manual_verified
            ):
                d_item.setForeground(QtGui.QColor("#dc2626"))
            self.review_table.setItem(idx, 5, d_item)

            self.review_table.setItem(
                idx, 6, QtWidgets.QTableWidgetItem(", ".join(item.review_reasons))
            )
            status_text = (
                "Verified"
                if item.manual_verified
                else ("Flagged" if item.needs_review else "Accepted")
            )
            s_item = QtWidgets.QTableWidgetItem(status_text)
            if item.manual_verified:
                s_item.setForeground(QtGui.QColor("#15803d"))
            elif item.needs_review:
                s_item.setForeground(QtGui.QColor("#b91c1c"))
            self.review_table.setItem(idx, 7, s_item)
        self.review_table.setSortingEnabled(True)

    def _selected_review_items(self) -> List[ReviewQueueItem]:
        selected_rows = sorted(
            {idx.row() for idx in self.review_table.selectedIndexes()}
        )
        out: List[ReviewQueueItem] = []
        for row in selected_rows:
            cell = self.review_table.item(row, 0)
            if cell is None:
                continue
            item_idx = cell.data(QtCore.Qt.UserRole)
            if isinstance(item_idx, int) and 0 <= item_idx < len(self._review_items):
                out.append(self._review_items[item_idx])
        return out

    def _on_review_item_activated(self, table_item: QtWidgets.QTableWidgetItem) -> None:
        row = table_item.row()
        cell = self.review_table.item(row, 0)
        if cell is None:
            return
        item_idx = cell.data(QtCore.Qt.UserRole)
        if not (isinstance(item_idx, int) and 0 <= item_idx < len(self._review_items)):
            return
        review_item = self._review_items[item_idx]
        if review_item.image_path and Path(review_item.image_path).is_file():
            self.openImageRequested.emit(review_item.image_path)
        self.jumpToFrameRequested.emit(int(review_item.frame_index))
        # Highlight matching keypoint shape on main canvas if open.
        win = self._owner_window
        canvas = getattr(win, "canvas", None) if win is not None else None
        if canvas is not None:
            if hasattr(canvas, "setPoseColorMode"):
                with contextlib.suppress(Exception):
                    canvas.setPoseColorMode("confidence")
            matches = []
            for sh in getattr(canvas, "shapes", ()) or ():
                if str(getattr(sh, "shape_type", "")).lower() != "point":
                    continue
                lbl = str(getattr(sh, "label", "") or "").strip().lower()
                other = getattr(sh, "other_data", None) or {}
                disp = str(other.get("display_label") or "").strip().lower()
                if review_item.keypoint_name.lower() in {lbl, disp}:
                    matches.append(sh)
            if matches and hasattr(canvas, "selectShapes"):
                with contextlib.suppress(Exception):
                    canvas.selectShapes(matches[:1])

    def _on_sync_session_clicked(self) -> None:
        if self._session is None:
            return
        n = sync_session_with_labelme_dir(self._session)
        with contextlib.suppress(Exception):
            self._session.save()
        self._refresh_review_table()
        self._set_status(
            f"Synced {n} keypoint update(s) from LabelMe JSON files.", level="ok"
        )

    def _on_mark_selected_verified(self) -> None:
        if self._session is None:
            return
        items = self._selected_review_items()
        if not items:
            self._set_status(
                "Select one or more rows in the review table first.", level="warn"
            )
            return
        verified = 0
        for item in items:
            if mark_session_keypoint_verified(
                self._session,
                frame_key_or_image=item.image_path,
                instance_label=item.instance_label,
                keypoint_name=item.keypoint_name,
            ):
                verified += 1
        self._refresh_review_table()
        self._set_status(
            f"Marked {verified} keypoint(s) as manually verified.", level="ok"
        )

    def _on_redraft_flagged_only(self) -> None:
        self.redraft_flagged_cb.setChecked(True)
        self.preserve_manual_cb.setChecked(True)
        self.resume_cb.setChecked(True)
        self._on_run_batch_clicked()

    # ------------------------------------------------------------------
    # Export & downstream handoff
    # ------------------------------------------------------------------
    def _on_export_clicked(self) -> None:
        src = self.export_source_edit.text().strip() or (
            self._session.output_dir if self._session is not None else ""
        )
        dst = self.export_out_edit.text().strip()
        if not src or not Path(src).is_dir():
            self._set_status(
                "Select a valid drafted LabelMe directory first.", level="error"
            )
            return
        fmt = str(self.export_format_combo.currentData() or "deeplabcut_project")
        if not dst:
            dst = str(Path(src) / f"export_{fmt}")
            self.export_out_edit.setText(dst)

        exclude_flagged = self.export_exclude_flagged_cb.isChecked()
        include_occluded = self.export_include_occluded_cb.isChecked()

        def _work(_progress, _cancel):
            return export_keypoint_draft_dataset(
                src,
                dst,
                target_format=fmt,
                include_occluded=include_occluded,
                exclude_unverified_flagged=exclude_flagged,
            )

        self._set_status(f"Exporting labels to {fmt}…")
        self._start_worker("export", _work)

    def _on_open_fastpose_clicked(self) -> None:
        target = self.export_source_edit.text().strip() or (
            self._session.output_dir if self._session is not None else ""
        )
        self.openFastPoseStudioRequested.emit(target)

    # ------------------------------------------------------------------
    # File browser helpers
    # ------------------------------------------------------------------
    def _browse_dir(self, target_edit: QtWidgets.QLineEdit, title: str) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, target_edit.text().strip() or str(Path.cwd())
        )
        if path:
            target_edit.setText(path)

    def _browse_file(
        self, target_edit: QtWidgets.QLineEdit, title: str, file_filter: str
    ) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, title, target_edit.text().strip() or str(Path.cwd()), file_filter
        )
        if path:
            target_edit.setText(path)


class VLMKeypointDraftDialog(QtWidgets.QDialog):
    """Non-modal dialog hosting ``VLMKeypointDraftWidget``."""

    jumpToFrameRequested = QtCore.Signal(int)
    openImageRequested = QtCore.Signal(str)
    openDirectoryRequested = QtCore.Signal(str)
    openFastPoseStudioRequested = QtCore.Signal(str)
    openPoseWorkbenchRequested = QtCore.Signal(str)
    applyFrameDraftRequested = QtCore.Signal(object, object)

    def __init__(
        self,
        owner_window: Optional[Any] = None,
        *,
        initial_tab: str = "define",
        vlm_callable: Optional[Callable[..., Any]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("VLM Keypoint Draft Studio — Annolid")
        self.setModal(False)
        self.resize(980, 740)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.studio = VLMKeypointDraftWidget(
            owner_window=owner_window,
            initial_tab=initial_tab,
            vlm_callable=vlm_callable,
            parent=self,
        )
        layout.addWidget(self.studio)

        self.studio.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        self.studio.openImageRequested.connect(self.openImageRequested.emit)
        self.studio.openDirectoryRequested.connect(self.openDirectoryRequested.emit)
        self.studio.openFastPoseStudioRequested.connect(
            self.openFastPoseStudioRequested.emit
        )
        self.studio.openPoseWorkbenchRequested.connect(
            self.openPoseWorkbenchRequested.emit
        )
        self.studio.applyFrameDraftRequested.connect(self.applyFrameDraftRequested.emit)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.studio.shutdown_worker()
        super().closeEvent(event)


def apply_frame_keypoint_draft_to_window(
    window: Any,
    frame_draft: FrameKeypointDraft,
    pose_schema: Optional[PoseSchema] = None,
    *,
    preserve_manual_edits: bool = True,
) -> int:
    """Apply a ``FrameKeypointDraft`` onto an Annolid ``MainWindow`` canvas safely (Undo-preserving)."""
    from annolid.annotation.shape_io import deserialize_shape_record

    canvas = getattr(window, "canvas", None)
    if canvas is None:
        return 0

    if not getattr(canvas, "shapesBackups", None) and hasattr(canvas, "storeShapes"):
        canvas.storeShapes()

    existing_shapes_dicts: List[Dict[str, Any]] = []
    for sh in list(getattr(canvas, "shapes", ()) or ()):
        pts = [[float(p.x()), float(p.y())] for p in (getattr(sh, "points", ()) or ())]
        rec: Dict[str, Any] = {
            "label": str(getattr(sh, "label", "") or ""),
            "points": pts,
            "group_id": getattr(sh, "group_id", None),
            "description": str(getattr(sh, "description", "") or ""),
            "shape_type": str(getattr(sh, "shape_type", "polygon") or "polygon"),
            "flags": dict(getattr(sh, "flags", None) or {}),
            "mask": getattr(sh, "mask", None),
        }
        other = getattr(sh, "other_data", None)
        if isinstance(other, dict):
            for k, v in other.items():
                rec.setdefault(k, v)
        existing_shapes_dicts.append(rec)

    existing_payload = {
        "shapes": existing_shapes_dicts,
        "imagePath": Path(frame_draft.image_path).name
        if frame_draft.image_path
        else "",
        "imageWidth": int(frame_draft.image_width),
        "imageHeight": int(frame_draft.image_height),
    }

    primary_provider = ""
    if frame_draft.usages:
        primary_provider = str(frame_draft.usages[0].provider or "")

    merged_payload, _preserved = merge_vlm_draft_into_labelme_payload(
        existing_payload,
        frame_draft,
        pose_schema=pose_schema,
        preserve_manual_edits=preserve_manual_edits,
        prefix_labels_with_instance=(len(frame_draft.instances) > 1),
        primary_provider=primary_provider,
    )

    if pose_schema is not None and hasattr(canvas, "setPoseSchema"):
        with contextlib.suppress(Exception):
            canvas.setPoseSchema(pose_schema)
    if hasattr(canvas, "setPoseColorMode"):
        with contextlib.suppress(Exception):
            canvas.setPoseColorMode("confidence")

    normalized = [
        deserialize_shape_record(d) for d in merged_payload.get("shapes") or []
    ]
    materialize = getattr(window, "_materialize_label_shapes", None)
    if callable(materialize) and hasattr(window, "loadShapes"):
        shapes_objs = materialize(normalized)
        window.loadShapes(shapes_objs, replace=True)
    if hasattr(window, "setDirty"):
        window.setDirty()
    return frame_draft.valid_count


__all__ = [
    "VLMKeypointDraftDialog",
    "VLMKeypointDraftWidget",
    "apply_frame_keypoint_draft_to_window",
]
