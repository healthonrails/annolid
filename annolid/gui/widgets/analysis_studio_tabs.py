"""Tab builders, file-browser actions, and table helpers for AnalysisStudioWidget."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets._qc_ui_helpers import populate_sortable_table

__all__ = [
    "AnalysisStudioTabsMixin",
    "_configure_table",
    "_fill_table_rows",
    "_fmt_num",
]


def _configure_table(
    table: QtWidgets.QTableWidget, headers: Sequence[str]
) -> QtWidgets.QTableWidget:
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels([str(h) for h in headers])
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    table.setAlternatingRowColors(True)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _fill_table_rows(
    table: QtWidgets.QTableWidget,
    rows: Sequence[Sequence[Any]],
    *,
    frame_targets: Optional[Sequence[Optional[int]]] = None,
    severity_col: Optional[int] = None,
    row_payloads: Optional[Sequence[Any]] = None,
) -> None:
    populate_sortable_table(
        table,
        rows,
        frame_targets=frame_targets,
        severity_col=severity_col,
        row_payloads=row_payloads,
    )


def _fmt_num(val: Any, digits: int = 3, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


class AnalysisStudioTabsMixin:
    """UI tab-builder and file-browser mixin composed into AnalysisStudioWidget."""

    def _make_kpi_card(self, title: str, initial: str = "—") -> QtWidgets.QLabel:
        frame = QtWidgets.QFrame(self)
        frame.setProperty("kpiCard", True)
        lay = QtWidgets.QVBoxLayout(frame)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)
        t_lbl = QtWidgets.QLabel(title, frame)
        t_lbl.setProperty("kpiTitle", True)
        v_lbl = QtWidgets.QLabel(initial, frame)
        v_lbl.setProperty("kpiValue", True)
        lay.addWidget(t_lbl)
        lay.addWidget(v_lbl)
        v_lbl._card_frame = frame  # type: ignore[attr-defined]
        return v_lbl

    # ------------------------------------------------------------------
    # Tab Builders
    # ------------------------------------------------------------------
    def _build_report_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        top_bar = QtWidgets.QHBoxLayout()
        self.report_title_edit = QtWidgets.QLineEdit(page)
        self.report_title_edit.setPlaceholderText("Optional custom report title")
        self.run_report_btn = QtWidgets.QPushButton("Generate Unified Report", page)
        self.open_html_btn = QtWidgets.QPushButton("Open HTML Report", page)
        self.open_md_btn = QtWidgets.QPushButton("Open Markdown", page)
        self.open_report_dir_btn = QtWidgets.QPushButton("Open Folder", page)
        for btn in (self.open_html_btn, self.open_md_btn, self.open_report_dir_btn):
            btn.setEnabled(False)

        self.run_report_btn.clicked.connect(
            lambda: self._dispatch_task(
                "report", self._prepare_report_job, is_preparer=True
            )
        )
        self.open_html_btn.clicked.connect(self._open_report_html)
        self.open_md_btn.clicked.connect(self._open_report_md)
        self.open_report_dir_btn.clicked.connect(self._open_report_folder)

        top_bar.addWidget(QtWidgets.QLabel("Report Title:"))
        top_bar.addWidget(self.report_title_edit, 1)
        top_bar.addWidget(self.run_report_btn)
        top_bar.addWidget(self.open_html_btn)
        top_bar.addWidget(self.open_md_btn)
        top_bar.addWidget(self.open_report_dir_btn)
        lay.addLayout(top_bar)

        eco_bar = QtWidgets.QHBoxLayout()
        self.export_movement_btn = QtWidgets.QPushButton(
            "Export movement (.nc / .npz)…", page
        )
        self.export_movement_btn.setToolTip(
            "Export calibrated pose dataset with physical units and hardware timestamps to movement format"
        )
        self.export_movement_btn.clicked.connect(self._export_movement_from_studio)
        self.export_nwb_btn = QtWidgets.QPushButton("Export NWB (ndx-pose)…", page)
        self.export_nwb_btn.setToolTip(
            "Export DANDI-ready NWB file with PoseEstimation and optional TimeIntervals"
        )
        self.export_nwb_btn.clicked.connect(self._export_nwb_from_studio)
        self.export_peth_btn = QtWidgets.QPushButton("Export PETH SVG…", page)
        self.export_peth_btn.setToolTip(
            "Compute peri-event time histogram (baseline z-score + permutation CI) from an external trace CSV and events CSV"
        )
        self.export_peth_btn.clicked.connect(self._export_peth_from_studio)
        eco_bar.addWidget(QtWidgets.QLabel("Ecosystem & Multimodal:"))
        eco_bar.addWidget(self.export_movement_btn)
        eco_bar.addWidget(self.export_nwb_btn)
        eco_bar.addWidget(self.export_peth_btn)
        eco_bar.addStretch(1)
        lay.addLayout(eco_bar)

        kpi_row = QtWidgets.QHBoxLayout()
        self.rep_status_val = self._make_kpi_card("Quality Gate")
        self.rep_frames_val = self._make_kpi_card("Total Frames")
        self.rep_fps_val = self._make_kpi_card("FPS")
        self.rep_instances_val = self._make_kpi_card("Instances")
        self.rep_sections_val = self._make_kpi_card("Active Sections")
        for v in (
            self.rep_status_val,
            self.rep_frames_val,
            self.rep_fps_val,
            self.rep_instances_val,
            self.rep_sections_val,
        ):
            kpi_row.addWidget(v._card_frame)  # type: ignore[attr-defined]
        lay.addLayout(kpi_row)

        self.report_preview = QtWidgets.QTextBrowser(page)
        self.report_preview.setOpenExternalLinks(True)
        lay.addWidget(self.report_preview, 1)
        return page

    def _build_track_qc_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(6)

        ctrl = QtWidgets.QHBoxLayout()
        self.expected_instances_spin = QtWidgets.QSpinBox(page)
        self.expected_instances_spin.setRange(0, 100)
        self.expected_instances_spin.setSpecialValueText("Auto")
        self.run_track_qc_btn = QtWidgets.QPushButton("Run Track QC & Gap Audit", page)
        self.run_track_qc_btn.clicked.connect(
            lambda: self._dispatch_task(
                "track_qc", self._prepare_track_qc_job, is_preparer=True
            )
        )
        self.tqc_thresholds_toggle_btn = QtWidgets.QToolButton(page)
        self.tqc_thresholds_toggle_btn.setText("Thresholds ▸")
        self.tqc_thresholds_toggle_btn.setCheckable(True)
        self.tqc_thresholds_toggle_btn.toggled.connect(self._toggle_tqc_thresholds)

        self.tqc_export_btn = QtWidgets.QPushButton("Export QC…", page)
        self.tqc_export_btn.setToolTip(
            "Export track_qc_report.json, track_qc_issues.csv, and track_qc_review_queue.csv"
        )
        self.tqc_export_btn.setEnabled(False)
        self.tqc_export_btn.clicked.connect(
            lambda _checked=False: self._export_track_qc_bundle()
        )

        self.tqc_queue_btn = QtWidgets.QPushButton("Send to Queue", page)
        self.tqc_queue_btn.setToolTip(
            "Send visible review-queue anchor frames to the Frame Selection Queue"
        )
        self.tqc_queue_btn.setEnabled(False)
        self.tqc_queue_btn.clicked.connect(self._send_track_qc_to_queue)

        self.tqc_repair_btn = QtWidgets.QPushButton("Repair Identities…", page)
        self.tqc_repair_btn.setToolTip(
            "Open Identity Governor for temporal or policy-based identity repair"
        )
        self.tqc_repair_btn.clicked.connect(self._request_identity_governor)

        ctrl.addWidget(QtWidgets.QLabel("Expected Instances:"))
        ctrl.addWidget(self.expected_instances_spin)
        ctrl.addWidget(self.run_track_qc_btn)
        ctrl.addWidget(self.tqc_thresholds_toggle_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.tqc_queue_btn)
        ctrl.addWidget(self.tqc_export_btn)
        ctrl.addWidget(self.tqc_repair_btn)
        lay.addLayout(ctrl)

        # Collapsible QC threshold tuning panel
        self.tqc_thresholds_box = QtWidgets.QGroupBox("Track QC Thresholds", page)
        thr_lay = QtWidgets.QHBoxLayout(self.tqc_thresholds_box)
        thr_lay.setContentsMargins(8, 6, 8, 6)
        thr_lay.setSpacing(8)

        self.tqc_min_score_spin = QtWidgets.QDoubleSpinBox(self.tqc_thresholds_box)
        self.tqc_min_score_spin.setRange(0.0, 1.0)
        self.tqc_min_score_spin.setSingleStep(0.05)
        self.tqc_min_score_spin.setDecimals(2)
        self.tqc_min_score_spin.setValue(0.35)

        self.tqc_overlap_iou_spin = QtWidgets.QDoubleSpinBox(self.tqc_thresholds_box)
        self.tqc_overlap_iou_spin.setRange(0.0, 1.0)
        self.tqc_overlap_iou_spin.setSingleStep(0.05)
        self.tqc_overlap_iou_spin.setDecimals(2)
        self.tqc_overlap_iou_spin.setValue(0.25)

        self.tqc_area_ratio_spin = QtWidgets.QDoubleSpinBox(self.tqc_thresholds_box)
        self.tqc_area_ratio_spin.setRange(1.1, 20.0)
        self.tqc_area_ratio_spin.setSingleStep(0.25)
        self.tqc_area_ratio_spin.setDecimals(2)
        self.tqc_area_ratio_spin.setValue(2.50)

        self.tqc_min_jump_spin = QtWidgets.QDoubleSpinBox(self.tqc_thresholds_box)
        self.tqc_min_jump_spin.setRange(1.0, 1000.0)
        self.tqc_min_jump_spin.setSingleStep(5.0)
        self.tqc_min_jump_spin.setDecimals(1)
        self.tqc_min_jump_spin.setValue(25.0)

        self.tqc_merge_gap_spin = QtWidgets.QSpinBox(self.tqc_thresholds_box)
        self.tqc_merge_gap_spin.setRange(0, 200)
        self.tqc_merge_gap_spin.setValue(5)

        self.tqc_reset_thresholds_btn = QtWidgets.QPushButton(
            "Defaults", self.tqc_thresholds_box
        )
        self.tqc_reset_thresholds_btn.clicked.connect(self._reset_tqc_thresholds)

        thr_lay.addWidget(QtWidgets.QLabel("Min Conf:"))
        thr_lay.addWidget(self.tqc_min_score_spin)
        thr_lay.addWidget(QtWidgets.QLabel("Overlap IoU:"))
        thr_lay.addWidget(self.tqc_overlap_iou_spin)
        thr_lay.addWidget(QtWidgets.QLabel("Max Area Ratio:"))
        thr_lay.addWidget(self.tqc_area_ratio_spin)
        thr_lay.addWidget(QtWidgets.QLabel("Min Jump (px):"))
        thr_lay.addWidget(self.tqc_min_jump_spin)
        thr_lay.addWidget(QtWidgets.QLabel("Merge Gap (f):"))
        thr_lay.addWidget(self.tqc_merge_gap_spin)
        thr_lay.addStretch(1)
        thr_lay.addWidget(self.tqc_reset_thresholds_btn)
        self.tqc_thresholds_box.setVisible(False)
        lay.addWidget(self.tqc_thresholds_box)

        # KPI summary cards
        kpi_row = QtWidgets.QHBoxLayout()
        self.tqc_gate_val = self._make_kpi_card("Quality Gate")
        self.tqc_errors_val = self._make_kpi_card("Errors")
        self.tqc_warnings_val = self._make_kpi_card("Warnings")
        self.tqc_bouts_val = self._make_kpi_card("Review Bouts")
        self.tqc_instances_val = self._make_kpi_card("Instances")
        for v in (
            self.tqc_gate_val,
            self.tqc_errors_val,
            self.tqc_warnings_val,
            self.tqc_bouts_val,
            self.tqc_instances_val,
        ):
            kpi_row.addWidget(v._card_frame)  # type: ignore[attr-defined]
        lay.addLayout(kpi_row)

        # Filter bar for Review Queue and All Issues
        filter_row = QtWidgets.QHBoxLayout()
        self.tqc_severity_filter_combo = QtWidgets.QComboBox(page)
        self.tqc_severity_filter_combo.addItem("All Severities", "all")
        self.tqc_severity_filter_combo.addItem("Errors", "error")
        self.tqc_severity_filter_combo.addItem("Warnings", "warning")
        self.tqc_severity_filter_combo.addItem("Info", "info")
        self.tqc_severity_filter_combo.currentIndexChanged.connect(
            self._render_track_qc_filtered_tables
        )

        self.tqc_code_filter_combo = QtWidgets.QComboBox(page)
        self.tqc_code_filter_combo.addItem("All Issue Types", "all")
        self.tqc_code_filter_combo.currentIndexChanged.connect(
            self._render_track_qc_filtered_tables
        )

        self.tqc_search_edit = QtWidgets.QLineEdit(page)
        self.tqc_search_edit.setClearButtonEnabled(True)
        self.tqc_search_edit.setPlaceholderText(
            "Filter bouts/issues by instance, code, action, or summary…"
        )
        self.tqc_search_edit.textChanged.connect(
            lambda _txt: self._render_track_qc_filtered_tables()
        )

        filter_row.addWidget(QtWidgets.QLabel("Severity:"))
        filter_row.addWidget(self.tqc_severity_filter_combo)
        filter_row.addWidget(QtWidgets.QLabel("Issue:"))
        filter_row.addWidget(self.tqc_code_filter_combo)
        filter_row.addWidget(self.tqc_search_edit, 1)
        lay.addLayout(filter_row)

        self.tqc_subtabs = QtWidgets.QTabWidget(page)

        self.tqc_review_table = _configure_table(
            QtWidgets.QTableWidget(self.tqc_subtabs),
            [
                "Rank",
                "Anchor Frame",
                "Window",
                "Severity",
                "Risk Score",
                "Recommended Action",
                "Instances",
                "Issue Codes",
                "Summary",
            ],
        )
        self.tqc_review_table.setSortingEnabled(True)
        self.tqc_review_table.setToolTip(
            "Double-click a review bout to jump to its highest-risk anchor frame"
        )
        self.tqc_review_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(self.tqc_review_table, r, fallback_col=1)
        )

        self.tqc_issues_table = _configure_table(
            QtWidgets.QTableWidget(self.tqc_subtabs),
            [
                "Anchor Frame",
                "Severity",
                "Code",
                "Window",
                "Score",
                "Instances",
                "Details",
            ],
        )
        self.tqc_issues_table.setSortingEnabled(True)
        self.tqc_issues_table.setToolTip(
            "Double-click any detected issue to jump to its anchor frame"
        )
        self.tqc_issues_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(self.tqc_issues_table, r, fallback_col=0)
        )

        self.tqc_instances_table = _configure_table(
            QtWidgets.QTableWidget(self.tqc_subtabs),
            [
                "Instance",
                "Observed Frames",
                "Missing Frames",
                "Coverage %",
                "Duplicates",
                "Gaps",
                "Longest Gap (f)",
                "Median Speed (px/f)",
                "Max Speed (px/f)",
            ],
        )
        self.tqc_instances_table.setSortingEnabled(True)

        self.tqc_gaps_table = _configure_table(
            QtWidgets.QTableWidget(self.tqc_subtabs),
            ["Instance", "Start Frame", "End Frame", "Duration (f)", "Duration (s)"],
        )
        self.tqc_gaps_table.setSortingEnabled(True)
        self.tqc_gaps_table.setToolTip(
            "Double-click any tracking gap to jump to its start frame"
        )
        self.tqc_gaps_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(self.tqc_gaps_table, r, fallback_col=1)
        )

        self.tqc_subtabs.addTab(self.tqc_review_table, "Review Queue (0)")
        self.tqc_subtabs.addTab(self.tqc_issues_table, "All Issues (0)")
        self.tqc_subtabs.addTab(self.tqc_instances_table, "Instances (0)")
        self.tqc_subtabs.addTab(self.tqc_gaps_table, "Tracking Gaps (0)")
        lay.addWidget(self.tqc_subtabs, 1)
        return page

    def _toggle_tqc_thresholds(self, checked: bool) -> None:
        self.tqc_thresholds_box.setVisible(bool(checked))
        self.tqc_thresholds_toggle_btn.setText(
            "Thresholds ▾" if checked else "Thresholds ▸"
        )

    def _reset_tqc_thresholds(self) -> None:
        self.tqc_min_score_spin.setValue(0.35)
        self.tqc_overlap_iou_spin.setValue(0.25)
        self.tqc_area_ratio_spin.setValue(2.50)
        self.tqc_min_jump_spin.setValue(25.0)
        self.tqc_merge_gap_spin.setValue(5)

    def _build_kinematics_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        ctrl = QtWidgets.QHBoxLayout()
        self.freeze_thresh_spin = QtWidgets.QDoubleSpinBox(page)
        self.freeze_thresh_spin.setRange(0.0, 5000.0)
        self.freeze_thresh_spin.setDecimals(2)
        self.freeze_thresh_spin.setSpecialValueText("Adaptive")
        self.min_freeze_dur_spin = QtWidgets.QDoubleSpinBox(page)
        self.min_freeze_dur_spin.setRange(0.05, 60.0)
        self.min_freeze_dur_spin.setDecimals(2)
        self.min_freeze_dur_spin.setValue(0.50)

        self.run_kinematics_btn = QtWidgets.QPushButton(
            "Compute Kinematics & Freezing", page
        )
        self.export_kin_events_btn = QtWidgets.QPushButton(
            "Export Bouts to Events CSV…", page
        )
        self.export_kin_events_btn.setEnabled(False)
        self.open_classic_analysis_btn = QtWidgets.QPushButton(
            "Pixel Freezing / Classic…", page
        )
        self.open_classic_analysis_btn.setToolTip(
            "Open training-free CPU Pixel-Change Freezing, Empty-Chamber Noise Calibration, and Classic BgSub Tracker"
        )
        self.run_kinematics_btn.clicked.connect(
            lambda: self._dispatch_task(
                "kinematics", self._prepare_kinematics_job, is_preparer=True
            )
        )
        self.export_kin_events_btn.clicked.connect(self._export_kinematics_events_csv)
        self.open_classic_analysis_btn.clicked.connect(
            self._open_classic_analysis_dialog
        )

        ctrl.addWidget(QtWidgets.QLabel("Freeze Speed (px/s):"))
        ctrl.addWidget(self.freeze_thresh_spin)
        ctrl.addWidget(QtWidgets.QLabel("Min Freeze (s):"))
        ctrl.addWidget(self.min_freeze_dur_spin)
        ctrl.addWidget(self.run_kinematics_btn)
        ctrl.addWidget(self.export_kin_events_btn)
        ctrl.addWidget(self.open_classic_analysis_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, page)
        self.kin_instances_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Instance",
                "Distance (px)",
                "Distance (cm)",
                "Mean Speed (px/s)",
                "Mean Speed (cm/s)",
                "P95 Speed (px/s)",
                "Freezing %",
                "Freeze Bouts",
                "Straightness",
                "Tortuosity",
            ],
        )
        self.kin_instances_table.setSortingEnabled(True)

        self.kin_bouts_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Instance",
                "Kind",
                "Start Frame",
                "End Frame",
                "Start (s)",
                "Duration (s)",
                "Mean Speed (px/s)",
            ],
        )
        self.kin_bouts_table.setSortingEnabled(True)
        self.kin_bouts_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(self.kin_bouts_table, r, fallback_col=2)
        )

        self.kin_pairwise_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Pair",
                "Shared Frames",
                "Mean Dist (px)",
                "Min Dist (px)",
                "Mean Dist (cm)",
                "Close Contact %",
                "Velocity Corr (r)",
            ],
        )
        self.kin_pairwise_table.setSortingEnabled(True)

        splitter.addWidget(self.kin_instances_table)
        splitter.addWidget(self.kin_bouts_table)
        splitter.addWidget(self.kin_pairwise_table)
        lay.addWidget(splitter, 1)
        return page

    def _build_behavior_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        ctrl = QtWidgets.QHBoxLayout()
        self.beh_session_dur_spin = QtWidgets.QDoubleSpinBox(page)
        self.beh_session_dur_spin.setRange(0.0, 864000.0)
        self.beh_session_dur_spin.setDecimals(2)
        self.beh_session_dur_spin.setSpecialValueText("Union Span")
        self.beh_bin_spin = QtWidgets.QDoubleSpinBox(page)
        self.beh_bin_spin.setRange(0.0, 36000.0)
        self.beh_bin_spin.setDecimals(1)
        self.beh_bin_spin.setSpecialValueText("No Bins")
        self.beh_bin_spin.setValue(60.0)

        self.beh_exclude_edit = QtWidgets.QLineEdit(page)
        self.beh_exclude_edit.setPlaceholderText("e.g. out_of_sight, occluded")
        self.beh_exclude_edit.setToolTip(
            "BORIS Out-of-Sight subtraction: subtract these behavior intervals from each subject's session denominator"
        )

        self.run_behavior_btn = QtWidgets.QPushButton(
            "Run Time Budget & Ethogram QC", page
        )
        self.run_behavior_btn.clicked.connect(
            lambda: self._dispatch_task(
                "behavior", self._prepare_behavior_job, is_preparer=True
            )
        )
        self.export_ethogram_svg_btn = QtWidgets.QPushButton(
            "Export Ethogram SVG…", page
        )
        self.export_ethogram_svg_btn.setEnabled(False)
        self.export_ethogram_svg_btn.clicked.connect(self._export_behavior_ethogram_svg)
        self.export_time_budget_svg_btn = QtWidgets.QPushButton(
            "Export Time Budget SVG…", page
        )
        self.export_time_budget_svg_btn.setToolTip(
            "Export BORIS-style dual-panel Duration & Occurrences Time Budget SVG chart"
        )
        self.export_time_budget_svg_btn.setEnabled(False)
        self.export_time_budget_svg_btn.clicked.connect(
            lambda _checked=False: self._export_behavior_time_budget_svg()
        )
        self.export_transitions_btn = QtWidgets.QPushButton(
            "Export Transitions SVG / DOT…", page
        )
        self.export_transitions_btn.setEnabled(False)
        self.export_transitions_btn.clicked.connect(self._export_behavior_transitions)

        ctrl.addWidget(QtWidgets.QLabel("Session Duration (s):"))
        ctrl.addWidget(self.beh_session_dur_spin)
        ctrl.addWidget(QtWidgets.QLabel("Bin Width (s):"))
        ctrl.addWidget(self.beh_bin_spin)
        ctrl.addWidget(QtWidgets.QLabel("Exclude:"))
        ctrl.addWidget(self.beh_exclude_edit, 1)
        ctrl.addWidget(self.run_behavior_btn)
        ctrl.addWidget(self.export_ethogram_svg_btn)
        ctrl.addWidget(self.export_time_budget_svg_btn)
        ctrl.addWidget(self.export_transitions_btn)
        lay.addLayout(ctrl)

        qc_ctrl = QtWidgets.QHBoxLayout()
        self.beh_use_project_schema_cb = QtWidgets.QCheckBox(
            "Validate with active Project Schema", page
        )
        self.beh_use_project_schema_cb.setChecked(True)
        self.beh_use_project_schema_cb.setToolTip(
            "Check subjects, behaviors, modifiers, point-vs-state usage, and exclusive_with overlaps against the active Project Schema"
        )
        self.beh_strict_schema_cb = QtWidgets.QCheckBox("Strict schema", page)
        self.beh_strict_schema_cb.setChecked(False)
        self.beh_strict_schema_cb.setToolTip(
            "Promote undeclared subjects, behaviors, and modifiers from warnings to errors"
        )
        self.beh_qc_severity_combo = QtWidgets.QComboBox(page)
        self.beh_qc_severity_combo.addItem("All QC Alerts", "all")
        self.beh_qc_severity_combo.addItem("Errors Only", "error")
        self.beh_qc_severity_combo.addItem("Warnings Only", "warning")
        self.beh_qc_severity_combo.currentIndexChanged.connect(
            self._render_behavior_qc_table
        )
        self.export_beh_qc_btn = QtWidgets.QPushButton("Export QC Report…", page)
        self.export_beh_qc_btn.setToolTip(
            "Export Ethogram QC report JSON and issues CSV"
        )
        self.export_beh_qc_btn.setEnabled(False)
        self.export_beh_qc_btn.clicked.connect(
            lambda _checked=False: self._export_behavior_qc_report()
        )

        qc_ctrl.addWidget(self.beh_use_project_schema_cb)
        qc_ctrl.addWidget(self.beh_strict_schema_cb)
        qc_ctrl.addSpacing(10)
        qc_ctrl.addWidget(QtWidgets.QLabel("QC Filter:"))
        qc_ctrl.addWidget(self.beh_qc_severity_combo)
        qc_ctrl.addStretch(1)
        qc_ctrl.addWidget(self.export_beh_qc_btn)
        lay.addLayout(qc_ctrl)

        boris_ctrl = QtWidgets.QHBoxLayout()
        self.beh_include_modifiers_cb = QtWidgets.QCheckBox("Include modifiers", page)
        self.beh_include_modifiers_cb.setChecked(False)
        self.beh_include_modifiers_cb.setToolTip(
            "Stratify time-budget and binned rows by BORIS modifier combination"
        )
        self.beh_latency_ref_edit = QtWidgets.QLineEdit(page)
        self.beh_latency_ref_edit.setPlaceholderText(
            "Cue ref(s) for latency (e.g. tone_cue, door_open)"
        )
        self.beh_latency_ref_edit.setToolTip(
            "Compute BORIS-style cue-to-target latency from comma-separated reference behavior(s)"
        )
        self.export_boris_formats_btn = QtWidgets.QPushButton(
            "Export BORIS / SRT / TextGrid…", page
        )
        self.export_boris_formats_btn.setToolTip(
            "Export events as BORIS Binary Table CSV, Behatrix Sequences TXT, Praat TextGrid, SubRip SRT, or SDIS"
        )
        self.export_boris_formats_btn.setEnabled(False)
        self.export_boris_formats_btn.clicked.connect(
            lambda _checked=False: self._export_behavior_ecosystem_formats()
        )
        self.export_beh_xlsx_btn = QtWidgets.QPushButton("Export Excel (.xlsx)…", page)
        self.export_beh_xlsx_btn.setToolTip(
            "Export multi-sheet Excel workbook (Time Budget, Binned, Latency, Co-occurrence, Transitions, Events)"
        )
        self.export_beh_xlsx_btn.setEnabled(False)
        self.export_beh_xlsx_btn.clicked.connect(
            lambda _checked=False: self._export_behavior_xlsx_workbook()
        )
        boris_ctrl.addWidget(self.beh_include_modifiers_cb)
        boris_ctrl.addSpacing(10)
        boris_ctrl.addWidget(QtWidgets.QLabel("Latency Cue Ref(s):"))
        boris_ctrl.addWidget(self.beh_latency_ref_edit, 1)
        boris_ctrl.addWidget(self.export_boris_formats_btn)
        boris_ctrl.addWidget(self.export_beh_xlsx_btn)
        lay.addLayout(boris_ctrl)

        self.beh_qc_summary_label = QtWidgets.QLabel(
            "Run Time Budget & Ethogram QC to inspect intervals, binned budgets, and schema/ethogram consistency alerts.",
            page,
        )
        self.beh_qc_summary_label.setWordWrap(True)
        lay.addWidget(self.beh_qc_summary_label)

        self.beh_subtabs = QtWidgets.QTabWidget(page)
        self.beh_summary_table = _configure_table(
            QtWidgets.QTableWidget(self.beh_subtabs),
            [
                "Subject",
                "Behavior",
                "Occurrences",
                "Total (s)",
                "Mean Bout (s)",
                "SD (s)",
                "Median Bout (s)",
                "Rate (/min)",
                "Latency (s)",
                "% of Session",
            ],
        )
        self.beh_summary_table.setSortingEnabled(True)

        self.beh_binned_table = _configure_table(
            QtWidgets.QTableWidget(self.beh_subtabs),
            [
                "Bin #",
                "Window (s)",
                "Subject",
                "Behavior",
                "Occurrences",
                "Duration (s)",
                "% of Bin",
            ],
        )
        self.beh_binned_table.setSortingEnabled(True)

        self.beh_qc_table = _configure_table(
            QtWidgets.QTableWidget(self.beh_subtabs),
            [
                "Approx Frame",
                "Severity",
                "Code",
                "Line",
                "Subject",
                "Behavior",
                "Time (s)",
                "Message",
            ],
        )
        self.beh_qc_table.setSortingEnabled(True)
        self.beh_qc_table.setToolTip(
            "Double-click a timestamped alert row to jump the canvas to its approximate frame"
        )
        self.beh_qc_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(self.beh_qc_table, r, fallback_col=0)
        )

        self.beh_latency_table = _configure_table(
            QtWidgets.QTableWidget(self.beh_subtabs),
            [
                "Subject",
                "Reference",
                "Target",
                "Cues",
                "Paired",
                "Censored",
                "First (s)",
                "Mean (s)",
                "Median (s)",
                "Min–Max (s)",
            ],
        )
        self.beh_latency_table.setSortingEnabled(True)

        self.beh_subtabs.addTab(self.beh_summary_table, "Time Budget (0)")
        self.beh_subtabs.addTab(self.beh_binned_table, "Binned (0)")
        self.beh_subtabs.addTab(self.beh_qc_table, "Ethogram QC (0)")
        self.beh_subtabs.addTab(self.beh_latency_table, "Latency (0)")
        lay.addWidget(self.beh_subtabs, 1)
        return page

    def _build_irr_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        files_row = QtWidgets.QHBoxLayout()
        self.irr_files_list = QtWidgets.QListWidget(page)
        self.irr_files_list.setMaximumHeight(82)
        btn_col = QtWidgets.QVBoxLayout()
        add_btn = QtWidgets.QPushButton("Add Rater CSVs…", page)
        clear_btn = QtWidgets.QPushButton("Clear", page)
        add_btn.clicked.connect(self._add_irr_csvs)
        clear_btn.clicked.connect(self.irr_files_list.clear)
        btn_col.addWidget(add_btn)
        btn_col.addWidget(clear_btn)
        files_row.addWidget(self.irr_files_list, 1)
        files_row.addLayout(btn_col)
        lay.addLayout(files_row)

        ctrl = QtWidgets.QHBoxLayout()
        self.irr_bin_spin = QtWidgets.QDoubleSpinBox(page)
        self.irr_bin_spin.setRange(0.01, 60.0)
        self.irr_bin_spin.setDecimals(2)
        self.irr_bin_spin.setValue(0.10)
        self.irr_tol_spin = QtWidgets.QDoubleSpinBox(page)
        self.irr_tol_spin.setRange(0.0, 60.0)
        self.irr_tol_spin.setDecimals(2)
        self.irr_tol_spin.setValue(0.50)
        self.irr_pool_chk = QtWidgets.QCheckBox("Pool subjects", page)
        self.irr_include_modifiers_cb = QtWidgets.QCheckBox("Include modifiers", page)
        self.irr_include_modifiers_cb.setToolTip(
            "Compare behavior + modifier combinations (BORIS v9.6+ modifier-aware IRR)"
        )
        self.run_irr_btn = QtWidgets.QPushButton("Compute IRR & Disagreements", page)
        self.export_irr_dis_btn = QtWidgets.QPushButton(
            "Export Disagreements CSV…", page
        )
        self.export_irr_dis_btn.setEnabled(False)
        self.run_irr_btn.clicked.connect(
            lambda: self._dispatch_task("irr", self._prepare_irr_job, is_preparer=True)
        )
        self.export_irr_dis_btn.clicked.connect(self._export_irr_disagreements_csv)

        ctrl.addWidget(QtWidgets.QLabel("Bin (s):"))
        ctrl.addWidget(self.irr_bin_spin)
        ctrl.addWidget(QtWidgets.QLabel("Onset Tol (s):"))
        ctrl.addWidget(self.irr_tol_spin)
        ctrl.addWidget(self.irr_pool_chk)
        ctrl.addWidget(self.irr_include_modifiers_cb)
        ctrl.addWidget(self.run_irr_btn)
        ctrl.addWidget(self.export_irr_dis_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        kpi_row = QtWidgets.QHBoxLayout()
        self.irr_kappa_val = self._make_kpi_card("Macro Cohen κ")
        self.irr_fleiss_val = self._make_kpi_card("Macro Fleiss κ")
        self.irr_alpha_val = self._make_kpi_card("Krippendorff α")
        self.irr_f1_val = self._make_kpi_card("Bout Onset F1")
        self.irr_nw_val = self._make_kpi_card("Seq Sim (N-W)")
        for v in (
            self.irr_kappa_val,
            self.irr_fleiss_val,
            self.irr_alpha_val,
            self.irr_f1_val,
            self.irr_nw_val,
        ):
            kpi_row.addWidget(v._card_frame)  # type: ignore[attr-defined]
        lay.addLayout(kpi_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, page)
        self.irr_rows_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Subject",
                "Behavior",
                "Cohen κ",
                "95% CI",
                "Krippendorff α",
                "Fleiss κ",
                "PABAK",
                "Onset F1",
            ],
        )
        self.irr_rows_table.setSortingEnabled(True)

        self.irr_disagreements_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Approx Frame",
                "Subject",
                "Behavior",
                "Start (s)",
                "End (s)",
                "Duration (s)",
                "Present Raters",
                "Absent Raters",
            ],
        )
        self.irr_disagreements_table.setSortingEnabled(True)
        self.irr_disagreements_table.cellDoubleClicked.connect(
            lambda r, _c: self._emit_row_frame(
                self.irr_disagreements_table, r, fallback_col=0
            )
        )

        splitter.addWidget(self.irr_rows_table)
        splitter.addWidget(self.irr_disagreements_table)
        lay.addWidget(splitter, 1)
        return page

    def _build_cohort_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        in_row = QtWidgets.QHBoxLayout()
        self.cohort_manifest_edit = QtWidgets.QLineEdit(page)
        self.cohort_manifest_edit.setPlaceholderText(
            "Cohort manifest CSV/JSON or directory of behavior event CSVs"
        )
        manifest_btn = QtWidgets.QPushButton("Manifest…", page)
        folder_btn = QtWidgets.QPushButton("Cohort Folder…", page)
        manifest_btn.clicked.connect(self._browse_cohort_manifest)
        folder_btn.clicked.connect(self._browse_cohort_folder)

        self.cohort_meta_edit = QtWidgets.QLineEdit(page)
        self.cohort_meta_edit.setPlaceholderText("Optional metadata CSV (unblinding)")
        meta_btn = QtWidgets.QPushButton("Metadata…", page)
        meta_btn.clicked.connect(self._browse_cohort_metadata)

        in_row.addWidget(self.cohort_manifest_edit, 2)
        in_row.addWidget(manifest_btn)
        in_row.addWidget(folder_btn)
        in_row.addWidget(self.cohort_meta_edit, 1)
        in_row.addWidget(meta_btn)
        lay.addLayout(in_row)

        ctrl = QtWidgets.QHBoxLayout()
        self.cohort_unit_combo = QtWidgets.QComboBox(page)
        self.cohort_unit_combo.addItem(
            "Recording (prevents dyadic pseudoreplication)", userData="recording"
        )
        self.cohort_unit_combo.addItem("Subject", userData="subject")
        self.cohort_posthoc_combo = QtWidgets.QComboBox(page)
        self.cohort_posthoc_combo.addItem("Auto (Tukey + Dunn)", userData="auto")
        self.cohort_posthoc_combo.addItem("Tukey-Kramer", userData="tukey")
        self.cohort_posthoc_combo.addItem("Dunn-Holm", userData="dunn")
        self.cohort_posthoc_combo.addItem("Off", userData="none")
        self.cohort_posthoc_combo.setToolTip(
            "Pairwise post-hoc comparisons for multi-group cohorts (SciPy-free Tukey-Kramer & Dunn + Holm-Bonferroni)"
        )
        self.cohort_posthoc_combo.currentIndexChanged.connect(
            self._on_cohort_posthoc_mode_changed
        )
        self.run_cohort_btn = QtWidgets.QPushButton(
            "Run Cohort Inferential Stats & Transitions", page
        )
        self.export_cohort_cmp_btn = QtWidgets.QPushButton(
            "Export Comparisons CSV…", page
        )
        self.export_cohort_cmp_btn.setEnabled(False)
        self.export_cohort_synthetic_btn = QtWidgets.QPushButton(
            "Export Synthetic Budget CSV…", page
        )
        self.export_cohort_synthetic_btn.setToolTip(
            "Export BORIS-style wide Synthetic Time Budget CSV across all cohort observations"
        )
        self.export_cohort_synthetic_btn.setEnabled(False)
        self.export_cohort_report_btn = QtWidgets.QPushButton(
            "Export HTML / MD Report…", page
        )
        self.export_cohort_report_btn.setToolTip(
            "Export self-contained Cohort HTML5 + Markdown report bundle with group bar charts & transition diagram SVGs"
        )
        self.export_cohort_report_btn.setEnabled(False)
        self.export_cohort_xlsx_btn = QtWidgets.QPushButton(
            "Export Excel (.xlsx)…", page
        )
        self.export_cohort_xlsx_btn.setToolTip(
            "Export multi-sheet Cohort Excel workbook (Group Summary, Comparisons, Synthetic Budget, Transitions)"
        )
        self.export_cohort_xlsx_btn.setEnabled(False)
        self.run_cohort_btn.clicked.connect(
            lambda: self._dispatch_task(
                "cohort", self._prepare_cohort_job, is_preparer=True
            )
        )
        self.export_cohort_cmp_btn.clicked.connect(self._export_cohort_comparisons_csv)
        self.export_cohort_synthetic_btn.clicked.connect(
            lambda _checked=False: self._export_cohort_synthetic_budget_csv()
        )
        self.export_cohort_report_btn.clicked.connect(
            lambda _checked=False: self._export_cohort_report_bundle()
        )
        self.export_cohort_xlsx_btn.clicked.connect(
            lambda _checked=False: self._export_cohort_xlsx_workbook()
        )

        ctrl.addWidget(QtWidgets.QLabel("Analysis Unit:"))
        ctrl.addWidget(self.cohort_unit_combo)
        ctrl.addWidget(QtWidgets.QLabel("Post-Hoc:"))
        ctrl.addWidget(self.cohort_posthoc_combo)
        ctrl.addWidget(self.run_cohort_btn)
        ctrl.addWidget(self.export_cohort_cmp_btn)
        ctrl.addWidget(self.export_cohort_synthetic_btn)
        ctrl.addWidget(self.export_cohort_report_btn)
        ctrl.addWidget(self.export_cohort_xlsx_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, page)
        self.cohort_cmp_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Behavior",
                "Endpoint",
                "Groups",
                "Test",
                "p-value",
                "BH-FDR q",
                "Hedges' g",
                "Cliff's δ",
                "Diff 95% CI",
                "Log-Rank p",
            ],
        )
        self.cohort_cmp_table.setSortingEnabled(True)

        self.cohort_summary_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Group",
                "Behavior",
                "N Units",
                "Responders",
                "Mean Duration (s)",
                "SD (s)",
                "Median Duration (s)",
                "KM Median Latency (s)",
            ],
        )
        self.cohort_summary_table.setSortingEnabled(True)

        self.cohort_transitions_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Group",
                "From Behavior",
                "To Behavior",
                "Count",
                "Probability",
                "Lift",
                "Perm p",
                "Direction",
            ],
        )
        self.cohort_transitions_table.setSortingEnabled(True)

        self.cohort_posthoc_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Behavior",
                "Method",
                "Group A",
                "Group B",
                "Statistic",
                "p-raw",
                "p-adj",
                "Significant",
            ],
        )
        self.cohort_posthoc_table.setSortingEnabled(True)

        splitter.addWidget(self.cohort_cmp_table)
        splitter.addWidget(self.cohort_posthoc_table)
        splitter.addWidget(self.cohort_summary_table)
        splitter.addWidget(self.cohort_transitions_table)
        lay.addWidget(splitter, 1)
        return page

    def _build_social_hierarchy_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(6)

        row1 = QtWidgets.QHBoxLayout()
        self.hier_interactions_edit = QtWidgets.QLineEdit(page)
        self.hier_interactions_edit.setPlaceholderText(
            "Directed interactions CSV (winner/loser) or leave empty with 'From Tracking' to use Source CSV"
        )
        self.hier_inter_browse_btn = QtWidgets.QPushButton("Interactions CSV…", page)
        self.hier_inter_browse_btn.clicked.connect(self._browse_hierarchy_interactions)
        self.hier_from_tracking_cb = QtWidgets.QCheckBox("From Tracking CSV", page)
        self.hier_from_tracking_cb.setToolTip(
            "Derive chase/displacement/approach interactions directly from multi-animal tracking CSV"
        )
        self.hier_behaviors_edit = QtWidgets.QLineEdit(page)
        self.hier_behaviors_edit.setPlaceholderText(
            "Optional behaviors filter (e.g. push,retreat,chase)"
        )
        self.hier_behaviors_edit.setMaximumWidth(230)
        row1.addWidget(QtWidgets.QLabel("Interactions:"))
        row1.addWidget(self.hier_interactions_edit, 1)
        row1.addWidget(self.hier_inter_browse_btn)
        row1.addWidget(self.hier_from_tracking_cb)
        row1.addWidget(self.hier_behaviors_edit)
        lay.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.hier_stability_edit = QtWidgets.QLineEdit(page)
        self.hier_stability_edit.setPlaceholderText(
            "Optional multi-assay / multi-day rankings CSV (e.g. FPCT, Tube Test, Warm Spot Test)"
        )
        self.hier_stab_browse_btn = QtWidgets.QPushButton("Stability CSV…", page)
        self.hier_stab_browse_btn.clicked.connect(self._browse_hierarchy_stability)
        self.hier_higher_dom_cb = QtWidgets.QCheckBox("Higher = #1", page)
        self.hier_higher_dom_cb.setToolTip(
            "Interpret stability CSV values as dominance scores (higher = more dominant) rather than 1..N ranks"
        )
        self.run_hierarchy_btn = QtWidgets.QPushButton("Run Social Hierarchy", page)
        self.run_hierarchy_btn.clicked.connect(
            lambda: self._dispatch_task(
                "social_hierarchy", self._prepare_social_hierarchy_job, is_preparer=True
            )
        )
        self.hier_export_btn = QtWidgets.QPushButton("Export Bundle…", page)
        self.hier_export_btn.setToolTip(
            "Export social_hierarchy_report.json, CSV, Elo SVG, Dominance Network SVG, and Stability Heatmap SVG"
        )
        self.hier_export_btn.setEnabled(False)
        self.hier_export_btn.clicked.connect(
            lambda _checked=False: self._export_social_hierarchy_bundle()
        )
        row2.addWidget(QtWidgets.QLabel("Multi-Assay Ranks:"))
        row2.addWidget(self.hier_stability_edit, 1)
        row2.addWidget(self.hier_stab_browse_btn)
        row2.addWidget(self.hier_higher_dom_cb)
        row2.addWidget(self.run_hierarchy_btn)
        row2.addWidget(self.hier_export_btn)
        lay.addLayout(row2)

        row3 = QtWidgets.QHBoxLayout()
        self.hier_confounds_edit = QtWidgets.QLineEdit(page)
        self.hier_confounds_edit.setPlaceholderText(
            "Optional competition confound audit JSON (side bias, training baseline, opponent ΔL, body weights, stranger trials)"
        )
        self.hier_confounds_browse_btn = QtWidgets.QPushButton("Confounds JSON…", page)
        self.hier_confounds_browse_btn.clicked.connect(self._browse_hierarchy_confounds)
        row3.addWidget(QtWidgets.QLabel("Confound Audit:"))
        row3.addWidget(self.hier_confounds_edit, 1)
        row3.addWidget(self.hier_confounds_browse_btn)
        lay.addLayout(row3)

        kpi_row = QtWidgets.QHBoxLayout()
        self.hier_landau_val = self._make_kpi_card("Landau h'")
        self.hier_steepness_val = self._make_kpi_card("Steepness")
        self.hier_trans_val = self._make_kpi_card("Transitivity (t_tri)")
        self.hier_elo_stab_val = self._make_kpi_card("Elo Stability")
        self.hier_kendall_w_val = self._make_kpi_card("Kendall's W")
        self.hier_flips_val = self._make_kpi_card("Rank Flips")
        for v in (
            self.hier_landau_val,
            self.hier_steepness_val,
            self.hier_trans_val,
            self.hier_elo_stab_val,
            self.hier_kendall_w_val,
            self.hier_flips_val,
        ):
            kpi_row.addWidget(v._card_frame)  # type: ignore[attr-defined]
        lay.addLayout(kpi_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, page)
        self.hier_individuals_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Rank",
                "Subject",
                "Wins",
                "Losses",
                "Win Rate",
                "NormDS",
                "Elo Rating",
                "Out-Degree",
                "In-Degree",
            ],
        )
        self.hier_individuals_table.setSortingEnabled(True)

        self.hier_stability_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Assay A",
                "Assay B",
                "N",
                "Consistency %",
                "Spearman rho",
                "Spearman p",
                "Kendall tau-b",
                "Kendall p",
            ],
        )
        self.hier_stability_table.setSortingEnabled(True)

        self.hier_confounds_table = _configure_table(
            QtWidgets.QTableWidget(splitter),
            [
                "Confound Check",
                "Statistic",
                "p-value",
                "Status",
                "Detail",
            ],
        )
        self.hier_confounds_table.setSortingEnabled(True)

        splitter.addWidget(self.hier_individuals_table)
        splitter.addWidget(self.hier_stability_table)
        splitter.addWidget(self.hier_confounds_table)
        lay.addWidget(splitter, 1)
        return page

    # ------------------------------------------------------------------
    # File Browsers
    # ------------------------------------------------------------------
    def _browse_source_file(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video or Tracking CSV",
            self.source_edit.text().strip() or str(Path.cwd()),
            "Videos & CSVs (*.mp4 *.avi *.mov *.mkv *.csv);;All Files (*)",
        )
        if chosen:
            self.source_edit.setText(chosen)

    def _browse_source_dir(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Frame JSON or Workspace Directory",
            self.source_edit.text().strip() or str(Path.cwd()),
        )
        if chosen:
            self.source_edit.setText(chosen)

    def _browse_events_csv(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Behavior Event CSV",
            self.events_csv_edit.text().strip() or str(Path.cwd()),
            "CSV Files (*.csv)",
        )
        if chosen:
            self.events_csv_edit.setText(chosen)

    def _browse_zone_file(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Zone JSON File",
            self.zone_file_edit.text().strip() or str(Path.cwd()),
            "JSON Files (*.json)",
        )
        if chosen:
            self.zone_file_edit.setText(chosen)

    def _browse_calibration_file(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Planar / Homography Calibration JSON",
            self.calibration_edit.text().strip() or str(Path.cwd()),
            "JSON Files (*.json)",
        )
        if chosen:
            self.calibration_edit.setText(chosen)

    def _open_spatial_calibrator(self) -> None:
        from annolid.gui.widgets.spatial_calibration_dialog import (
            SpatialCalibrationDialog,
        )

        owner = getattr(self, "_owner_window", None)
        owner_img = getattr(owner, "image", None) if owner is not None else None
        qimg = (
            owner_img
            if isinstance(owner_img, QtGui.QImage) and not owner_img.isNull()
            else None
        )
        src_hint = self.source_edit.text().strip() or (
            getattr(owner, "video_file", None) if owner is not None else None
        )
        dlg = SpatialCalibrationDialog(
            image=qimg,
            source_path=src_hint,
            parent=self,
        )
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.calibration is not None:
            cal = dlg.calibration
            self.px_per_cm_spin.setValue(float(cal.px_per_cm_nominal))
            if dlg.saved_path is not None:
                self.calibration_edit.setText(str(dlg.saved_path))
            if owner is not None:
                owner._last_spatial_calibration = cal
                if dlg.saved_path is not None:
                    owner._last_spatial_calibration_path = str(dlg.saved_path)
                zone_panel = getattr(owner, "zone_panel", None)
                if zone_panel is None:
                    zone_dock = getattr(owner, "zone_dock", None) or getattr(
                        owner, "zone_dock_widget", None
                    )
                    zone_panel = (
                        getattr(zone_dock, "zone_panel", None)
                        if zone_dock is not None
                        else getattr(owner, "_zone_authoring_panel", None)
                    )
                if zone_panel is not None:
                    refresh_fn = getattr(
                        zone_panel, "refresh_from_current_canvas", None
                    )
                    if callable(refresh_fn):
                        refresh_fn()
            self.status_label.setText(f"Applied calibration: {cal.summary_label()}")

    def _browse_timestamps_csv(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Hardware Frame Timestamps CSV",
            self.timestamps_csv_edit.text().strip() or str(Path.cwd()),
            "CSV/TSV Files (*.csv *.tsv);;All Files (*)",
        )
        if chosen:
            self.timestamps_csv_edit.setText(chosen)

    def _browse_blinding_manifest(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Blinding Manifest JSON",
            self.blinding_manifest_edit.text().strip() or str(Path.cwd()),
            "JSON Files (*.json)",
        )
        if chosen:
            self.blinding_manifest_edit.setText(chosen)

    def _check_source_timing(self) -> None:
        raw = self.source_edit.text().strip()
        if not raw:
            self.status_label.setText("Select a video source first to check timing.")
            return
        src = Path(raw).expanduser().resolve()
        if not src.is_file() or src.suffix.lower() not in {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm",
            ".m4v",
        }:
            self.status_label.setText(
                "Timing check applies to video files (.mp4, .avi, .mov, .mkv, .webm, .m4v)."
            )
            return
        try:
            from annolid.core.media.timing import inspect_video_timing

            rep = inspect_video_timing(src)
            if rep.is_vfr:
                self.status_label.setText(
                    f"VFR / timing warning: eff={rep.effective_fps} Hz, "
                    f"gaps={len(rep.dropped_frame_gaps)}. {rep.recommendation}"
                )
            else:
                self.status_label.setText(
                    f"Timing OK (CFR): nominal={rep.nominal_fps} Hz, "
                    f"effective={rep.effective_fps} Hz ({rep.probed_frames} packets checked)."
                )
        except Exception as exc:
            self.status_label.setText(f"Timing check failed: {exc}")

    def _add_irr_csvs(self) -> None:
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select 2 or More Rater Behavior Event CSVs",
            str(Path.cwd()),
            "CSV Files (*.csv)",
        )
        existing = {
            self.irr_files_list.item(i).text()
            for i in range(self.irr_files_list.count())
        }
        for f in files:
            if f not in existing:
                self.irr_files_list.addItem(f)

    def _browse_cohort_manifest(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Cohort Manifest CSV or JSON",
            self.cohort_manifest_edit.text().strip() or str(Path.cwd()),
            "Manifest Files (*.csv *.json)",
        )
        if chosen:
            self.cohort_manifest_edit.setText(chosen)

    def _browse_cohort_folder(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Cohort Events Directory",
            self.cohort_manifest_edit.text().strip() or str(Path.cwd()),
        )
        if chosen:
            self.cohort_manifest_edit.setText(chosen)

    def _browse_cohort_metadata(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Metadata CSV",
            self.cohort_meta_edit.text().strip() or str(Path.cwd()),
            "CSV Files (*.csv)",
        )
        if chosen:
            self.cohort_meta_edit.setText(chosen)

    def _browse_hierarchy_interactions(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Directed Interactions or Tracking CSV",
            self.hier_interactions_edit.text().strip() or str(Path.cwd()),
            "CSV Files (*.csv);;All Files (*)",
        )
        if chosen:
            self.hier_interactions_edit.setText(chosen)

    def _browse_hierarchy_stability(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Multi-Assay / Multi-Day Rankings CSV",
            self.hier_stability_edit.text().strip() or str(Path.cwd()),
            "CSV Files (*.csv);;All Files (*)",
        )
        if chosen:
            self.hier_stability_edit.setText(chosen)

    def _browse_hierarchy_confounds(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Competition Confound Audit JSON",
            self.hier_confounds_edit.text().strip() or str(Path.cwd()),
            "JSON Files (*.json);;All Files (*)",
        )
        if chosen:
            self.hier_confounds_edit.setText(chosen)

    def _export_movement_from_studio(self) -> None:
        src = self.source_edit.text().strip()
        if not src:
            self.status_label.setText(
                "Specify a source tracking CSV or annotation dir first."
            )
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export movement Dataset",
            "pose_movement.npz",
            "movement NPZ/NetCDF (*.npz *.nc)",
        )
        if not dst:
            return
        try:
            from annolid.annotation.pose_interop import read_pose_dataset
            from annolid.annotation.pose_interop.nwb_movement import (
                export_pose_to_movement,
            )

            ds = read_pose_dataset(src)
            ppc = float(self.px_per_cm_spin.value())
            out = export_pose_to_movement(
                ds,
                dst,
                fps=float(self.fps_spin.value() or 30.0),
                px_per_cm=ppc if ppc > 0.0 else None,
                calibration=self.calibration_edit.text().strip() or None,
                timestamps=self.timestamps_csv_edit.text().strip() or None,
            )
            self.status_label.setText(
                f"Exported movement ({out['format']}, shape={out['shape']}) -> {Path(out['output_path']).name}"
            )
        except Exception as exc:
            self.status_label.setText(f"movement export failed: {exc}")

    def _export_nwb_from_studio(self) -> None:
        src = self.source_edit.text().strip()
        if not src:
            self.status_label.setText(
                "Specify a source tracking CSV or annotation dir first."
            )
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export NWB (ndx-pose)", "session.nwb", "NWB Files (*.nwb)"
        )
        if not dst:
            return
        try:
            from annolid.annotation.pose_interop import read_pose_dataset
            from annolid.annotation.pose_interop.nwb_movement import export_pose_to_nwb

            ds = read_pose_dataset(src)
            ppc = float(self.px_per_cm_spin.value())
            out = export_pose_to_nwb(
                ds,
                dst,
                fps=float(self.fps_spin.value() or 30.0),
                px_per_cm=ppc if ppc > 0.0 else None,
                calibration=self.calibration_edit.text().strip() or None,
                timestamps=self.timestamps_csv_edit.text().strip() or None,
                behavior_events_csv=self.events_csv_edit.text().strip() or None,
            )
            self.status_label.setText(
                f"Exported NWB -> {Path(out['output_path']).name}"
            )
        except Exception as exc:
            self.status_label.setText(f"NWB export failed: {exc}")

    def _export_peth_from_studio(self) -> None:
        ev_csv = self.events_csv_edit.text().strip()
        if not ev_csv:
            self.status_label.setText(
                "Specify a Behavior Events CSV first for PETH export."
            )
            return
        ext_csv, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select External Physiology / Signal CSV",
            str(Path.cwd()),
            "CSV/TSV Files (*.csv *.tsv)",
        )
        if not ext_csv:
            return
        svg_dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save PETH SVG", "peth.svg", "SVG Files (*.svg)"
        )
        if not svg_dst:
            return
        try:
            from annolid.behavior.event_utils import read_parsed_event_rows
            from annolid.behavior.external_data import (
                ExternalDataStreamSpec,
                compute_peri_event_histogram,
                load_external_data_stream,
                write_peth_svg,
            )
            from annolid.behavior.time_budget import extract_behavior_intervals

            stream = load_external_data_stream(
                ExternalDataStreamSpec(file_path=ext_csv, title=Path(ext_csv).stem)
            )
            intervals, _ = extract_behavior_intervals(
                read_parsed_event_rows(Path(ev_csv))
            )
            peth = compute_peri_event_histogram(stream, intervals)
            write_peth_svg(peth, svg_dst)
            self.status_label.setText(
                f"Exported PETH SVG (n={peth.n_trials}, peak={peth.peak_value:.2f}) -> {Path(svg_dst).name}"
            )
        except Exception as exc:
            self.status_label.setText(f"PETH export failed: {exc}")

    def _open_classic_analysis_dialog(self) -> None:
        from annolid.gui.widgets.classic_analysis_dialog import ClassicAnalysisDialog

        src = self.source_edit.text().strip() or None
        zone_file = self.zone_file_edit.text().strip() or None
        ppc = float(self.px_per_cm_spin.value())
        dlg = ClassicAnalysisDialog(
            initial_video=src,
            initial_zone_file=zone_file,
            initial_px_per_cm=ppc if ppc > 0.0 else None,
            parent=self,
        )
        dlg.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        dlg.exec()
