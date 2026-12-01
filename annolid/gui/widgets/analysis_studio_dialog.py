"""Unified Scientific Analysis, Statistics, QC & Reporting Studio for Annolid."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

from annolid.behavior.cohort import (
    compute_observation_transitions,
    write_cohort_comparisons_csv,
    write_transitions_graphviz_dot,
    write_transitions_svg,
)
from annolid.behavior.ethogram import write_ethogram_svg
from annolid.behavior.irr import write_irr_disagreements_csv
from annolid.behavior.qc import write_qc_issues_csv, write_qc_report_json
from annolid.behavior.time_budget import (
    _read_event_rows,
    compute_binned_time_budget,
    extract_behavior_intervals,
    summarize_intervals,
)
from annolid.gui.widgets._qc_ui_helpers import (
    apply_status_label_style,
    populate_sortable_table,
)
from annolid.services.behavior_analytics import (
    run_behavior_cohort,
    run_behavior_irr,
    run_behavior_qc,
)

if TYPE_CHECKING:
    from annolid.services.unified_reporting import UnifiedReportArtifacts


def _require_pandas_analytics(feature_label: str) -> None:
    try:
        import pandas  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"{feature_label} requires the 'pandas' analysis runtime. "
            "Install it in your Python environment with: pip install pandas"
        ) from exc


class _CallableWorker(QtCore.QObject):
    """Generic background QObject worker executing a callable off the UI thread."""

    finished = QtCore.Signal(str, object, str)

    def __init__(self, task_name: str, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._task_name = str(task_name)
        self._fn = fn

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._fn()
            self.finished.emit(self._task_name, result, "")
        except Exception as exc:
            self.finished.emit(self._task_name, None, str(exc))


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


class AnalysisStudioWidget(QtWidgets.QWidget):
    """Non-blocking 6-tab workbench for QC, Kinematics, Ethograms, IRR, Cohorts, and Reports."""

    jumpToFrameRequested = QtCore.Signal(int)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    openIdentityGovernorRequested = QtCore.Signal(str)

    _TAB_INDEX_BY_KEY = {
        "report": 0,
        "track_qc": 1,
        "kinematics": 2,
        "behavior": 3,
        "irr": 4,
        "cohort": 5,
    }

    def __init__(
        self,
        *,
        owner_window: Optional[QtWidgets.QWidget] = None,
        initial_source: Optional[str | Path] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._owner_window = owner_window
        self._active_thread: Optional[QtCore.QThread] = None
        self._active_worker: Optional[_CallableWorker] = None
        self._shutting_down: bool = False
        self._last_report_artifacts: Optional[UnifiedReportArtifacts] = None
        self._last_track_qc_result: Optional[Dict[str, Any]] = None
        self._last_kinematics_report: Any = None
        self._last_behavior_result: Optional[Dict[str, Any]] = None
        self._last_irr_report: Any = None
        self._last_cohort_report: Any = None

        self._setup_ui()
        self.apply_owner_context(override_source=initial_source)

    def _setup_ui(self) -> None:
        self.setStyleSheet(
            """
            QFrame[kpiCard="true"] {
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 8px;
            }
            QLabel[kpiTitle="true"] {
                color: palette(mid);
                font-size: 11px;
                font-weight: 600;
            }
            QLabel[kpiValue="true"] {
                color: palette(text);
                font-size: 17px;
                font-weight: 700;
            }
            """
        )
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Shared Context Header
        ctx_group = QtWidgets.QGroupBox("Session & Calibration Context", self)
        ctx_grid = QtWidgets.QGridLayout(ctx_group)
        ctx_grid.setHorizontalSpacing(8)
        ctx_grid.setVerticalSpacing(6)

        self.source_edit = QtWidgets.QLineEdit(self)
        self.source_edit.setPlaceholderText(
            "Video (.mp4), tracking CSV (*_tracking.csv), frame JSON folder, or workspace directory"
        )
        self.source_browse_btn = QtWidgets.QPushButton("Browse File…", self)
        self.source_browse_dir_btn = QtWidgets.QPushButton("Browse Folder…", self)
        self.use_open_session_btn = QtWidgets.QPushButton("Use Open Session", self)
        self.source_browse_btn.clicked.connect(self._browse_source_file)
        self.source_browse_dir_btn.clicked.connect(self._browse_source_dir)
        self.use_open_session_btn.clicked.connect(lambda: self.apply_owner_context())

        self.events_csv_edit = QtWidgets.QLineEdit(self)
        self.events_csv_edit.setPlaceholderText(
            "Optional Behavior Event CSV (leave empty to auto-discover or use active Behavior Log)"
        )
        self.events_browse_btn = QtWidgets.QPushButton("Events CSV…", self)
        self.events_browse_btn.clicked.connect(self._browse_events_csv)

        self.zone_file_edit = QtWidgets.QLineEdit(self)
        self.zone_file_edit.setPlaceholderText("Optional *_zones.json file")
        self.zone_browse_btn = QtWidgets.QPushButton("Zones JSON…", self)
        self.zone_browse_btn.clicked.connect(self._browse_zone_file)

        self.fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.fps_spin.setRange(0.0, 2000.0)
        self.fps_spin.setDecimals(2)
        self.fps_spin.setSpecialValueText("Auto FPS")
        self.fps_spin.setValue(0.0)

        self.px_per_cm_spin = QtWidgets.QDoubleSpinBox(self)
        self.px_per_cm_spin.setRange(0.0, 10000.0)
        self.px_per_cm_spin.setDecimals(3)
        self.px_per_cm_spin.setSpecialValueText("Uncalibrated (px)")
        self.px_per_cm_spin.setValue(0.0)

        ctx_grid.addWidget(QtWidgets.QLabel("Source:"), 0, 0)
        ctx_grid.addWidget(self.source_edit, 0, 1, 1, 3)
        ctx_grid.addWidget(self.source_browse_btn, 0, 4)
        ctx_grid.addWidget(self.source_browse_dir_btn, 0, 5)
        ctx_grid.addWidget(self.use_open_session_btn, 0, 6)

        ctx_grid.addWidget(QtWidgets.QLabel("Events CSV:"), 1, 0)
        ctx_grid.addWidget(self.events_csv_edit, 1, 1)
        ctx_grid.addWidget(self.events_browse_btn, 1, 2)
        ctx_grid.addWidget(QtWidgets.QLabel("Zone JSON:"), 1, 3)
        ctx_grid.addWidget(self.zone_file_edit, 1, 4, 1, 2)
        ctx_grid.addWidget(self.zone_browse_btn, 1, 6)

        calib_row = QtWidgets.QHBoxLayout()
        calib_row.addWidget(QtWidgets.QLabel("FPS:"))
        calib_row.addWidget(self.fps_spin)
        calib_row.addSpacing(12)
        calib_row.addWidget(QtWidgets.QLabel("Scale (px/cm):"))
        calib_row.addWidget(self.px_per_cm_spin)
        calib_row.addSpacing(12)
        calib_row.addWidget(QtWidgets.QLabel("Homography JSON:"))
        self.calibration_edit = QtWidgets.QLineEdit(self)
        self.calibration_edit.setPlaceholderText(
            "Optional 4-corner / perspective homography calibration JSON"
        )
        self.calibration_browse_btn = QtWidgets.QPushButton("Calibration…", self)
        self.calibration_browse_btn.clicked.connect(self._browse_calibration_file)
        calib_row.addWidget(self.calibration_edit, 1)
        calib_row.addWidget(self.calibration_browse_btn)
        ctx_grid.addLayout(calib_row, 2, 1, 1, 6)
        root.addWidget(ctx_group)

        # Main 6-Tab Workbench
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_report_tab(), "1. Unified Report")
        self.tabs.addTab(self._build_track_qc_tab(), "2. Track QC & Gaps")
        self.tabs.addTab(self._build_kinematics_tab(), "3. Kinematics & Freezing")
        self.tabs.addTab(self._build_behavior_tab(), "4. Behavior & Ethogram QC")
        self.tabs.addTab(self._build_irr_tab(), "5. Inter-Rater Reliability")
        self.tabs.addTab(self._build_cohort_tab(), "6. Cohort & Transitions")
        root.addWidget(self.tabs, 1)

        # Status & Busy Footer
        footer = QtWidgets.QHBoxLayout()
        self.busy_bar = QtWidgets.QProgressBar(self)
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(110)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setVisible(False)
        self.status_label = QtWidgets.QLabel(
            "Ready. Double-click any review bout, gap, freezing bout, QC alert, or IRR disagreement row to jump the main canvas to that frame.",
            self,
        )
        self.status_label.setWordWrap(True)
        footer.addWidget(self.busy_bar)
        footer.addWidget(self.status_label, 1)
        root.addLayout(footer)

    def select_tab(self, tab_key: str) -> None:
        idx = self._TAB_INDEX_BY_KEY.get(str(tab_key or "").strip().lower())
        if idx is not None:
            self.tabs.setCurrentIndex(idx)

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
        self.tqc_export_btn.clicked.connect(self._export_track_qc_bundle)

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
        self.run_kinematics_btn.clicked.connect(
            lambda: self._dispatch_task(
                "kinematics", self._prepare_kinematics_job, is_preparer=True
            )
        )
        self.export_kin_events_btn.clicked.connect(self._export_kinematics_events_csv)

        ctrl.addWidget(QtWidgets.QLabel("Freeze Speed (px/s):"))
        ctrl.addWidget(self.freeze_thresh_spin)
        ctrl.addWidget(QtWidgets.QLabel("Min Freeze (s):"))
        ctrl.addWidget(self.min_freeze_dur_spin)
        ctrl.addWidget(self.run_kinematics_btn)
        ctrl.addWidget(self.export_kin_events_btn)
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
        self.export_beh_qc_btn.clicked.connect(self._export_behavior_qc_report)

        qc_ctrl.addWidget(self.beh_use_project_schema_cb)
        qc_ctrl.addWidget(self.beh_strict_schema_cb)
        qc_ctrl.addSpacing(10)
        qc_ctrl.addWidget(QtWidgets.QLabel("QC Filter:"))
        qc_ctrl.addWidget(self.beh_qc_severity_combo)
        qc_ctrl.addStretch(1)
        qc_ctrl.addWidget(self.export_beh_qc_btn)
        lay.addLayout(qc_ctrl)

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

        self.beh_subtabs.addTab(self.beh_summary_table, "Time Budget (0)")
        self.beh_subtabs.addTab(self.beh_binned_table, "Binned (0)")
        self.beh_subtabs.addTab(self.beh_qc_table, "Ethogram QC (0)")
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
        ctrl.addWidget(self.run_irr_btn)
        ctrl.addWidget(self.export_irr_dis_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        kpi_row = QtWidgets.QHBoxLayout()
        self.irr_kappa_val = self._make_kpi_card("Macro Cohen κ")
        self.irr_fleiss_val = self._make_kpi_card("Macro Fleiss κ")
        self.irr_alpha_val = self._make_kpi_card("Krippendorff α")
        self.irr_f1_val = self._make_kpi_card("Bout Onset F1")
        for v in (
            self.irr_kappa_val,
            self.irr_fleiss_val,
            self.irr_alpha_val,
            self.irr_f1_val,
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
        self.run_cohort_btn = QtWidgets.QPushButton(
            "Run Cohort Inferential Stats & Transitions", page
        )
        self.export_cohort_cmp_btn = QtWidgets.QPushButton(
            "Export Comparisons CSV…", page
        )
        self.export_cohort_cmp_btn.setEnabled(False)
        self.run_cohort_btn.clicked.connect(
            lambda: self._dispatch_task(
                "cohort", self._prepare_cohort_job, is_preparer=True
            )
        )
        self.export_cohort_cmp_btn.clicked.connect(self._export_cohort_comparisons_csv)

        ctrl.addWidget(QtWidgets.QLabel("Analysis Unit:"))
        ctrl.addWidget(self.cohort_unit_combo)
        ctrl.addWidget(self.run_cohort_btn)
        ctrl.addWidget(self.export_cohort_cmp_btn)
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
            ["Group", "From Behavior", "To Behavior", "Count", "Probability", "Lift"],
        )
        self.cohort_transitions_table.setSortingEnabled(True)

        splitter.addWidget(self.cohort_cmp_table)
        splitter.addWidget(self.cohort_summary_table)
        splitter.addWidget(self.cohort_transitions_table)
        lay.addWidget(splitter, 1)
        return page

    # ------------------------------------------------------------------
    # Context & File Browsers
    # ------------------------------------------------------------------
    def apply_owner_context(
        self, *, override_source: Optional[str | Path] = None
    ) -> None:
        if override_source is not None and str(override_source).strip():
            self.source_edit.setText(str(Path(override_source).expanduser().resolve()))
        elif self._owner_window is not None:
            w = self._owner_window
            for attr in ("video_file", "video_results_folder", "annotation_dir"):
                raw = getattr(w, attr, None)
                if raw and str(raw).strip():
                    self.source_edit.setText(str(Path(str(raw)).expanduser()))
                    break
            zone_p = getattr(w, "zone_path", None)
            if zone_p and str(zone_p).strip():
                self.zone_file_edit.setText(str(zone_p).strip())
            fps_val = getattr(w, "fps", None)
            if fps_val:
                try:
                    self.fps_spin.setValue(max(0.0, float(fps_val)))
                except (TypeError, ValueError):
                    pass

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

    # ------------------------------------------------------------------
    # Parameter Extraction & Jump Helpers
    # ------------------------------------------------------------------
    def _effective_fps(self) -> Optional[float]:
        val = float(self.fps_spin.value())
        return val if val > 0 else None

    def _effective_px_per_cm(self) -> Optional[float]:
        val = float(self.px_per_cm_spin.value())
        return val if val > 0 else None

    def _effective_calibration_path(self) -> Optional[Path]:
        txt = self.calibration_edit.text().strip()
        return Path(txt).expanduser().resolve() if txt else None

    def _resolve_tracking_input(self) -> Path:
        raw = self.source_edit.text().strip()
        if not raw:
            raise ValueError(
                "Select a video, tracking CSV, or frame JSON directory first."
            )
        p = Path(raw).expanduser().resolve()
        if p.is_file() and p.suffix.lower() != ".csv":
            for suf in ("_tracking.csv", "_tracked.csv"):
                cand = p.parent / f"{p.stem}{suf}"
                if cand.is_file():
                    return cand
            cand_dir = p.with_suffix("")
            if cand_dir.is_dir():
                return cand_dir
        return p

    def _resolve_events_csv_source(self) -> tuple[Path, bool]:
        explicit = self.events_csv_edit.text().strip()
        if explicit:
            p = Path(explicit).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Events CSV not found: {p}")
            return p, False

        # Fallback: export active BehaviorController events from main window on GUI thread
        w = self._owner_window
        beh_ctrl = getattr(w, "behavior_controller", None) if w is not None else None
        if beh_ctrl is not None and getattr(beh_ctrl, "events_count", 0) > 0:
            est = getattr(w, "_estimate_recording_time", None)
            fallback_fn = (lambda evt: est(evt.frame)) if callable(est) else None
            if hasattr(beh_ctrl, "export_detailed_rows"):
                detailed = beh_ctrl.export_detailed_rows(timestamp_fallback=fallback_fn)
                if detailed:
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    cols = [
                        "Trial time",
                        "Recording time",
                        "Subject",
                        "Behavior",
                        "Event",
                        "Modifiers",
                        "Comment",
                    ]
                    writer.writerow(cols)
                    for d_row in detailed:
                        writer.writerow([d_row.get(c, "") for c in cols])
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        prefix="annolid_session_events_",
                        suffix=".csv",
                        encoding="utf-8",
                        newline="",
                        delete=False,
                    ) as tmp_fh:
                        tmp_fh.write(buf.getvalue())
                        tmp_path = Path(tmp_fh.name)
                    return tmp_path, True
            rows = beh_ctrl.export_rows(timestamp_fallback=fallback_fn)
            if rows:
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(
                    ["Trial time", "Recording time", "Subject", "Behavior", "Event"]
                )
                for r in rows:
                    writer.writerow(list(r))
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    prefix="annolid_session_events_",
                    suffix=".csv",
                    encoding="utf-8",
                    newline="",
                    delete=False,
                ) as tmp_fh:
                    tmp_fh.write(buf.getvalue())
                    tmp_path = Path(tmp_fh.name)
                return tmp_path, True

        src_text = self.source_edit.text().strip()
        if src_text:
            sp = Path(src_text).expanduser().resolve()
            stem = sp.name if sp.is_dir() else sp.stem
            for suf in ("_tracking", "_tracked"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            parent = sp if sp.is_dir() else sp.parent
            for cand_name in (f"{stem}_events.csv", f"{stem}_behavior_events.csv"):
                cand = parent / cand_name
                if cand.is_file():
                    return cand, False

        raise ValueError(
            "Provide a Behavior Event CSV or record behavior events in the main window."
        )

    def _resolve_events_csv_or_temp(self) -> Path:
        path, _ = self._resolve_events_csv_source()
        return path

    def _emit_row_frame(
        self, table: QtWidgets.QTableWidget, row: int, *, fallback_col: int = 0
    ) -> None:
        first_item = table.item(row, 0)
        if first_item is not None:
            role_val = first_item.data(QtCore.Qt.UserRole)
            if role_val is not None:
                self.jumpToFrameRequested.emit(max(0, int(role_val)))
                return
        cell = table.item(row, fallback_col)
        if cell is not None:
            try:
                self.jumpToFrameRequested.emit(max(0, int(float(cell.text().strip()))))
            except ValueError:
                pass

    # ------------------------------------------------------------------
    # GUI-Thread Parameter Snapshots & Background-Safe Job Builders
    # ------------------------------------------------------------------
    def _prepare_report_job(self) -> Callable[[], UnifiedReportArtifacts]:
        raw = self.source_edit.text().strip()
        if not raw:
            raise ValueError("Please specify a Source path first.")
        src_path = Path(raw).expanduser().resolve()
        ev_text = self.events_csv_edit.text().strip()
        ev_path = Path(ev_text).expanduser().resolve() if ev_text else None
        z_text = self.zone_file_edit.text().strip()
        zone_path = Path(z_text).expanduser().resolve() if z_text else None
        cal_path = self._effective_calibration_path()
        fps_val = self._effective_fps()
        ppc_val = self._effective_px_per_cm()
        title = self.report_title_edit.text().strip() or None

        def _job() -> UnifiedReportArtifacts:
            _require_pandas_analytics("Unified Report generation")
            from annolid.services.unified_reporting import (
                build_unified_analysis_report,
            )

            return build_unified_analysis_report(
                src_path,
                events_csv=ev_path,
                zone_file=zone_path,
                calibration_path=cal_path,
                fps=fps_val,
                px_per_cm=ppc_val,
                title=title,
                include_plots=True,
            )

        return _job

    def _resolve_owner_pose_schema_path(self, track_in: Path) -> Optional[Path]:
        """Resolve PoseSchema path on the GUI thread before launching background jobs."""
        from annolid.annotation.pose_schema import find_pose_schema_in_dir

        owner = getattr(self, "_owner_window", None)
        if owner is not None:
            raw_ps = getattr(owner, "pose_schema_path", None)
            if raw_ps:
                p = Path(str(raw_ps)).expanduser()
                if p.is_file():
                    return p
            seq = getattr(owner, "keypoint_sequencer", None)
            if seq is not None and callable(getattr(seq, "schema_path", None)):
                sp = seq.schema_path()
                if sp and Path(sp).is_file():
                    return Path(sp)
        return find_pose_schema_in_dir(track_in, search_parent=True)

    @staticmethod
    def _fallback_gaps_from_track_qc(
        tqc: Any, raw_src: Path, fps_val: Optional[float]
    ) -> Dict[str, Any]:
        """Build a gap-summary dictionary from TrackQCReport when pandas is unavailable."""
        gaps_by_inst: Dict[str, List[Dict[str, Any]]] = {}
        for issue in getattr(tqc, "issues", ()):
            if getattr(issue, "code", "") != "missing_instance_gap":
                continue
            inst_name = issue.instances[0] if issue.instances else ""
            if not inst_name:
                continue
            dur = max(1, int(issue.frame_end) - int(issue.frame_start) + 1)
            gaps_by_inst.setdefault(inst_name, []).append(
                {
                    "start_frame": int(issue.frame_start),
                    "end_frame": int(issue.frame_end),
                    "duration_frames": dur,
                    "duration_seconds": (
                        round(dur / float(fps_val), 4)
                        if fps_val and fps_val > 0
                        else None
                    ),
                }
            )
        inst_rows: List[Dict[str, Any]] = []
        total_events = 0
        for inst in getattr(tqc, "instances", ()):
            igaps = sorted(
                gaps_by_inst.get(inst.instance, []),
                key=lambda g: int(g["start_frame"]),
            )
            total_events += len(igaps)
            longest = max((int(g["duration_frames"]) for g in igaps), default=0)
            inst_rows.append(
                {
                    "instance": inst.instance,
                    "observed_frames": int(inst.observed_frames),
                    "missing_frames": int(inst.missing_frames),
                    "coverage_ratio": round(float(inst.coverage_ratio), 6),
                    "gap_count": len(igaps),
                    "longest_gap_frames": longest,
                    "longest_gap_seconds": (
                        round(longest / float(fps_val), 4)
                        if fps_val and fps_val > 0
                        else None
                    ),
                    "gaps": igaps,
                }
            )
        return {
            "schema": "tracking_gap_report/v1",
            "video_path": str(raw_src),
            "total_frames": int(getattr(tqc, "total_frame_span", 0) or 0),
            "fps": round(float(fps_val), 4) if fps_val and fps_val > 0 else None,
            "total_gap_events": total_events,
            "instances": inst_rows,
        }

    def _prepare_track_qc_job(self) -> Callable[[], Dict[str, Any]]:
        track_in = self._resolve_tracking_input()
        exp = int(self.expected_instances_spin.value())
        fps_val = self._effective_fps()
        raw_src = Path(self.source_edit.text().strip()).expanduser().resolve()
        pose_schema_candidate = self._resolve_owner_pose_schema_path(track_in)
        min_score = float(self.tqc_min_score_spin.value())
        overlap_iou = float(self.tqc_overlap_iou_spin.value())
        max_area_ratio = float(self.tqc_area_ratio_spin.value())
        min_jump_px = float(self.tqc_min_jump_spin.value())
        merge_gap = int(self.tqc_merge_gap_spin.value())

        def _job() -> Dict[str, Any]:
            from annolid.services.track_analytics import run_track_qc

            tqc = run_track_qc(
                track_in,
                pose_schema_path=pose_schema_candidate,
                expected_instances=exp if exp > 0 else None,
                fps=fps_val,
                min_score=min_score,
                overlap_iou_threshold=overlap_iou,
                max_area_ratio=max_area_ratio,
                min_jump_px=min_jump_px,
                bout_merge_gap_frames=merge_gap,
                top_k_review=50,
            )
            try:
                from annolid.postprocessing.tracking_reports import (
                    summarize_tracking_gaps,
                )

                gaps = summarize_tracking_gaps(raw_src, fps=fps_val)
            except ModuleNotFoundError:
                gaps = self._fallback_gaps_from_track_qc(tqc, raw_src, fps_val)
            return {"track_qc": tqc, "gaps": gaps, "track_input": str(track_in)}

        return _job

    def _prepare_kinematics_job(self) -> Callable[[], Any]:
        track_in = self._resolve_tracking_input()
        fps_val = self._effective_fps()
        ppc_val = self._effective_px_per_cm()
        cal_path = self._effective_calibration_path()
        freeze_thr = float(self.freeze_thresh_spin.value())
        min_freeze_s = float(self.min_freeze_dur_spin.value())

        def _job() -> Any:
            _require_pandas_analytics("Kinematics & Freezing analysis")
            from annolid.services.kinematics_analytics import run_kinematics_analysis

            return run_kinematics_analysis(
                track_in,
                fps=fps_val,
                px_per_cm=ppc_val,
                calibration=cal_path,
                freeze_speed_threshold=freeze_thr if freeze_thr > 0 else None,
                min_freeze_duration_s=min_freeze_s,
            )

        return _job

    def _prepare_behavior_job(self) -> Callable[[], Dict[str, Any]]:
        ev_path, is_temp = self._resolve_events_csv_source()
        sess_dur = float(self.beh_session_dur_spin.value())
        bin_w = float(self.beh_bin_spin.value())
        excl_raw = self.beh_exclude_edit.text().strip()
        exclude_behaviors = [
            x.strip() for x in excl_raw.split(",") if x.strip()
        ] or None
        use_schema = bool(self.beh_use_project_schema_cb.isChecked())
        strict_schema = bool(self.beh_strict_schema_cb.isChecked())
        owner_schema = (
            getattr(self._owner_window, "project_schema", None)
            if (use_schema and self._owner_window is not None)
            else None
        )

        def _job() -> Dict[str, Any]:
            try:
                rows = _read_event_rows(ev_path)
                intervals, warnings = extract_behavior_intervals(rows)
                summary = summarize_intervals(
                    intervals,
                    session_duration=sess_dur if sess_dur > 0 else None,
                    exclude_behaviors=exclude_behaviors,
                )
                binned = (
                    compute_binned_time_budget(intervals, bin_w) if bin_w > 0 else []
                )
                transitions = compute_observation_transitions(intervals)
                qc_report = run_behavior_qc(
                    ev_path,
                    schema=owner_schema,
                    strict_schema=strict_schema,
                )
                return {
                    "intervals": intervals,
                    "transitions": transitions,
                    "exclude_behaviors": exclude_behaviors,
                    "summary": summary,
                    "binned": binned,
                    "warnings": warnings,
                    "qc": qc_report,
                    "used_schema": owner_schema is not None,
                }
            finally:
                if is_temp:
                    ev_path.unlink(missing_ok=True)

        return _job

    def _prepare_irr_job(self) -> Callable[[], Any]:
        csv_paths = [
            Path(self.irr_files_list.item(i).text()).expanduser().resolve()
            for i in range(self.irr_files_list.count())
        ]
        if len(csv_paths) < 2:
            raise ValueError("Add at least 2 rater Behavior Event CSVs.")
        bin_s = float(self.irr_bin_spin.value())
        tol_s = float(self.irr_tol_spin.value())
        pool_subjs = bool(self.irr_pool_chk.isChecked())

        def _job() -> Any:
            return run_behavior_irr(
                csv_paths,
                bin_seconds=bin_s,
                onset_tolerance_seconds=tol_s,
                pool_subjects=pool_subjs,
            )

        return _job

    def _prepare_cohort_job(self) -> Callable[[], Any]:
        target_str = self.cohort_manifest_edit.text().strip()
        if not target_str:
            raise ValueError(
                "Select a Cohort Manifest file or Cohort Events directory."
            )
        target = Path(target_str).expanduser().resolve()
        meta_str = self.cohort_meta_edit.text().strip()
        meta_p = Path(meta_str).expanduser().resolve() if meta_str else None
        unit = str(self.cohort_unit_combo.currentData() or "recording")

        def _job() -> Any:
            if target.is_dir():
                return run_behavior_cohort(
                    events_csvs=[target],
                    metadata_csv=meta_p,
                    analysis_unit=unit,
                )
            return run_behavior_cohort(
                manifest_path=target,
                metadata_csv=meta_p,
                analysis_unit=unit,
            )

        return _job

    def _compute_report_job(self) -> UnifiedReportArtifacts:
        return self._prepare_report_job()()

    def _compute_track_qc_job(self) -> Dict[str, Any]:
        return self._prepare_track_qc_job()()

    def _compute_kinematics_job(self) -> Any:
        return self._prepare_kinematics_job()()

    def _compute_behavior_job(self) -> Dict[str, Any]:
        return self._prepare_behavior_job()()

    def _compute_irr_job(self) -> Any:
        return self._prepare_irr_job()()

    def _compute_cohort_job(self) -> Any:
        return self._prepare_cohort_job()()

    # Direct synchronous entrypoints for deterministic tests & callers
    def run_unified_report_sync(self) -> UnifiedReportArtifacts:
        res = self._compute_report_job()
        self._apply_task_result("report", res)
        return res

    def run_track_qc_sync(self) -> Dict[str, Any]:
        res = self._compute_track_qc_job()
        self._apply_task_result("track_qc", res)
        return res

    def run_kinematics_sync(self) -> Any:
        res = self._compute_kinematics_job()
        self._apply_task_result("kinematics", res)
        return res

    def run_behavior_sync(self) -> Dict[str, Any]:
        res = self._compute_behavior_job()
        self._apply_task_result("behavior", res)
        return res

    def run_irr_sync(self) -> Any:
        res = self._compute_irr_job()
        self._apply_task_result("irr", res)
        return res

    def run_cohort_sync(self) -> Any:
        res = self._compute_cohort_job()
        self._apply_task_result("cohort", res)
        return res

    # ------------------------------------------------------------------
    # Async Worker Dispatch & Result Rendering
    # ------------------------------------------------------------------
    def _dispatch_task(
        self,
        task_name: str,
        fn: Callable[[], Any],
        *,
        is_preparer: bool = False,
    ) -> None:
        if self._active_thread is not None:
            self.status_label.setText("Another analysis task is currently running…")
            return

        if is_preparer:
            try:
                job_fn = fn()
            except Exception as exc:
                self.status_label.setText(f"{task_name} failed: {exc}")
                if self.isVisible():
                    QtWidgets.QMessageBox.warning(
                        self, "Analysis Error", f"{task_name} failed:\n\n{exc}"
                    )
                return
        else:
            job_fn = fn

        if not self.isVisible():
            try:
                result = job_fn()
                self._apply_task_result(task_name, result)
            except Exception as exc:
                self.status_label.setText(f"{task_name} failed: {exc}")
            return

        self._shutting_down = False
        self.busy_bar.setVisible(True)
        self.status_label.setText(f"Running {task_name} in background…")
        thread = QtCore.QThread(self)
        worker = _CallableWorker(task_name, job_fn)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_worker)
        self._active_thread = thread
        self._active_worker = worker
        thread.start()

    def _clear_worker(self) -> None:
        self._active_thread = None
        self._active_worker = None

    def shutdown(self, wait_ms: int = 5000) -> None:
        """Disconnect and wait for any active background worker thread before close."""
        self._shutting_down = True
        worker = self._active_worker
        thread = self._active_thread
        if worker is not None:
            try:
                worker.finished.disconnect(self._on_worker_finished)
            except (RuntimeError, TypeError):
                pass
        if thread is not None:
            try:
                thread.finished.disconnect(self._clear_worker)
            except (RuntimeError, TypeError):
                pass
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(max(0, int(wait_ms)))
            except RuntimeError:
                pass
        self._active_thread = None
        self._active_worker = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)

    @QtCore.Slot(str, object, str)
    def _on_worker_finished(self, task_name: str, result: object, error: str) -> None:
        if self._shutting_down:
            return
        self.busy_bar.setVisible(False)
        if error:
            self.status_label.setText(f"{task_name} failed: {error}")
            QtWidgets.QMessageBox.warning(
                self, "Analysis Error", f"{task_name} failed:\n\n{error}"
            )
            return
        self._apply_task_result(task_name, result)

    def _apply_task_result(self, task_name: str, result: Any) -> None:
        eff_fps = self._effective_fps() or 30.0

        if (
            task_name == "report"
            and hasattr(result, "payload")
            and hasattr(result, "html_path")
        ):
            self._last_report_artifacts = result
            payload = result.payload
            src = payload.get("source") or {}
            sections = payload.get("sections") or {}
            active_secs = [k for k, v in sections.items() if v is not None]
            inst_list = (
                (sections.get("kinematics") or {}).get("instances")
                or (sections.get("track_qc") or {}).get("instances")
                or []
            )
            overall_status = str(payload.get("overall_status", "PASS"))
            self.rep_status_val.setText(overall_status)
            apply_status_label_style(self.rep_status_val, overall_status)
            self.rep_frames_val.setText(str(src.get("total_frames", 0)))
            self.rep_fps_val.setText(_fmt_num(src.get("fps"), 2))
            self.rep_instances_val.setText(str(len(inst_list)))
            self.rep_sections_val.setText(str(len(active_secs)))
            self.open_html_btn.setEnabled(result.html_path.is_file())
            self.open_md_btn.setEnabled(result.markdown_path.is_file())
            self.open_report_dir_btn.setEnabled(result.output_dir.is_dir())
            try:
                md_content = result.markdown_path.read_text(encoding="utf-8")
                self.report_preview.setMarkdown(md_content)
            except Exception:
                self.report_preview.setPlainText(str(result.html_path))
            self.status_label.setText(f"Unified report saved to {result.html_path}")
            return

        if task_name == "track_qc" and isinstance(result, dict):
            self._last_track_qc_result = result
            tqc = result["track_qc"]
            gaps = result["gaps"]
            self.tqc_export_btn.setEnabled(True)
            self.tqc_queue_btn.setEnabled(bool(tqc.review_queue))

            gate = (
                "FAIL" if tqc.has_errors else ("WARN" if tqc.warning_count else "PASS")
            )
            self.tqc_gate_val.setText(gate)
            apply_status_label_style(self.tqc_gate_val, gate)
            self.tqc_errors_val.setText(str(tqc.error_count))
            apply_status_label_style(
                self.tqc_errors_val, "error" if tqc.error_count else ""
            )
            self.tqc_warnings_val.setText(str(tqc.warning_count))
            apply_status_label_style(
                self.tqc_warnings_val, "warning" if tqc.warning_count else ""
            )
            self.tqc_bouts_val.setText(str(len(tqc.review_queue)))
            self.tqc_instances_val.setText(str(len(tqc.instances)))

            gap_stats_by_inst = {
                str(info.get("instance", "")): info
                for info in (gaps.get("instances") or [])
            }
            _fill_table_rows(
                self.tqc_instances_table,
                [
                    [
                        inst.instance,
                        inst.observed_frames,
                        inst.missing_frames,
                        f"{inst.coverage_ratio * 100.0:.1f}%",
                        inst.duplicate_frames,
                        int(
                            gap_stats_by_inst.get(inst.instance, {}).get(
                                "gap_count",
                                sum(
                                    1
                                    for iss in tqc.issues
                                    if iss.code == "missing_instance_gap"
                                    and inst.instance in iss.instances
                                ),
                            )
                        ),
                        int(
                            gap_stats_by_inst.get(inst.instance, {}).get(
                                "longest_gap_frames",
                                max(
                                    (
                                        int(iss.frame_end) - int(iss.frame_start) + 1
                                        for iss in tqc.issues
                                        if iss.code == "missing_instance_gap"
                                        and inst.instance in iss.instances
                                    ),
                                    default=0,
                                ),
                            )
                        ),
                        _fmt_num(inst.median_speed_px_per_frame, 2),
                        _fmt_num(inst.max_speed_px_per_frame, 2),
                    ]
                    for inst in tqc.instances
                ],
            )
            self.tqc_subtabs.setTabText(2, f"Instances ({len(tqc.instances)})")

            self.tqc_code_filter_combo.blockSignals(True)
            self.tqc_code_filter_combo.clear()
            self.tqc_code_filter_combo.addItem(
                f"All Issue Types ({len(tqc.issues)})", "all"
            )
            for code, count in sorted(tqc.issue_counts.items()):
                self.tqc_code_filter_combo.addItem(f"{code} ({count})", code)
            self.tqc_code_filter_combo.blockSignals(False)

            self._render_track_qc_filtered_tables()

            gap_rows: List[List[Any]] = []
            gap_frames: List[int] = []
            for inst_info in gaps.get("instances") or []:
                lbl = inst_info.get("instance", "")
                for g in inst_info.get("gaps") or []:
                    sf = int(g["start_frame"])
                    gap_frames.append(sf)
                    gap_rows.append(
                        [
                            lbl,
                            sf,
                            int(g["end_frame"]),
                            int(g["duration_frames"]),
                            _fmt_num(g.get("duration_seconds"), 3),
                        ]
                    )
            _fill_table_rows(self.tqc_gaps_table, gap_rows, frame_targets=gap_frames)
            self.tqc_subtabs.setTabText(3, f"Tracking Gaps ({len(gap_rows)})")
            self.status_label.setText(
                f"Track QC complete ({gate}): {tqc.error_count} error(s), "
                f"{tqc.warning_count} warning(s), {len(tqc.review_queue)} review bout(s)."
            )
            return

        if task_name == "kinematics":
            self._last_kinematics_report = result
            self.export_kin_events_btn.setEnabled(True)
            d = result.to_dict()
            _fill_table_rows(
                self.kin_instances_table,
                [
                    [
                        r.get("instance", ""),
                        _fmt_num(r.get("total_distance_px"), 1),
                        _fmt_num(r.get("total_distance_cm"), 2),
                        _fmt_num(r.get("mean_speed_px_s"), 2),
                        _fmt_num(r.get("mean_speed_cm_s"), 2),
                        _fmt_num(r.get("p95_speed_px_s"), 2),
                        _fmt_num(
                            r.get("freezing_percent", r.get("freezing_pct")), 1, "%"
                        ),
                        r.get("freezing_bout_count", r.get("freezing_bouts", 0)),
                        _fmt_num(r.get("straightness_index"), 3),
                        _fmt_num(r.get("tortuosity"), 2),
                    ]
                    for r in (d.get("instances") or [])
                ],
            )
            bouts = d.get("bouts") or []
            _fill_table_rows(
                self.kin_bouts_table,
                [
                    [
                        b.get("instance", ""),
                        b.get("bout_type", b.get("kind", "")),
                        b.get("start_frame", 0),
                        b.get("end_frame", 0),
                        _fmt_num(b.get("start_s"), 2),
                        _fmt_num(b.get("duration_s"), 2),
                        _fmt_num(b.get("mean_value", b.get("mean_speed_px_s")), 2),
                    ]
                    for b in bouts
                ],
                frame_targets=[int(b.get("start_frame", 0)) for b in bouts],
            )
            _fill_table_rows(
                self.kin_pairwise_table,
                [
                    [
                        f"{p.get('instance_a', '')} ↔ {p.get('instance_b', '')}",
                        p.get("shared_frames", 0),
                        _fmt_num(p.get("mean_distance_px"), 1),
                        _fmt_num(p.get("min_distance_px"), 1),
                        _fmt_num(p.get("mean_distance_cm"), 2),
                        _fmt_num(
                            p.get("close_contact_percent", p.get("close_contact_pct")),
                            1,
                            "%",
                        ),
                        _fmt_num(p.get("velocity_correlation"), 3),
                    ]
                    for p in (d.get("pairwise") or [])
                ],
            )
            self.status_label.setText(
                f"Kinematics complete: {len(d.get('instances') or [])} instance(s), {len(bouts)} bout(s)."
            )
            return

        if task_name == "behavior" and isinstance(result, dict):
            self._last_behavior_result = result
            has_intervals = bool(result.get("intervals"))
            self.export_ethogram_svg_btn.setEnabled(has_intervals)
            self.export_transitions_btn.setEnabled(bool(result.get("transitions")))
            self.export_beh_qc_btn.setEnabled(result.get("qc") is not None)
            summary = result["summary"]
            binned = result["binned"]
            qc = result["qc"]
            _fill_table_rows(
                self.beh_summary_table,
                [
                    [
                        r.subject,
                        r.behavior,
                        r.occurrences,
                        _fmt_num(r.total_duration, 3),
                        _fmt_num(r.mean_duration, 3),
                        _fmt_num(r.std_duration, 3),
                        _fmt_num(r.median_duration, 3),
                        _fmt_num(r.rate_per_min, 2),
                        _fmt_num(r.latency_to_first, 3),
                        _fmt_num(r.percent_of_session, 2, "%"),
                    ]
                    for r in summary
                ],
            )
            self.beh_subtabs.setTabText(0, f"Time Budget ({len(summary)})")
            _fill_table_rows(
                self.beh_binned_table,
                [
                    [
                        idx,
                        f"{b.bin_start:.1f}–{b.bin_end:.1f}",
                        b.subject,
                        b.behavior,
                        int(getattr(b, "occurrences", 0)),
                        _fmt_num(b.duration, 3),
                        _fmt_num(
                            100.0
                            * float(b.duration)
                            / max(1e-9, float(b.bin_end) - float(b.bin_start)),
                            1,
                            "%",
                        ),
                    ]
                    for idx, b in enumerate(binned)
                ],
            )
            self.beh_subtabs.setTabText(1, f"Binned ({len(binned)})")

            qc_status = (
                "FAILED"
                if qc.error_count
                else ("WARN" if qc.warning_count else "PASSED")
            )
            schema_note = (
                " | Project Schema checked" if result.get("used_schema") else ""
            )
            self.beh_qc_summary_label.setText(
                f"Ethogram QC: {qc_status} | Errors: {qc.error_count} | "
                f"Warnings: {qc.warning_count} | Valid Intervals: {qc.valid_interval_count} | "
                f"Point Events: {qc.point_event_count}{schema_note}"
            )
            apply_status_label_style(self.beh_qc_summary_label, qc_status)
            self._render_behavior_qc_table()
            self.status_label.setText(
                f"Behavior analysis complete ({qc_status}): {len(summary)} subject-behavior row(s), "
                f"{len(qc.issues)} QC alert(s)."
            )
            return

        if task_name == "irr":
            self._last_irr_report = result
            self.export_irr_dis_btn.setEnabled(True)
            d = result.to_dict()
            self.irr_kappa_val.setText(_fmt_num(d.get("macro_cohens_kappa"), 3))
            self.irr_fleiss_val.setText(_fmt_num(d.get("macro_fleiss_kappa"), 3))
            self.irr_alpha_val.setText(_fmt_num(d.get("macro_krippendorff_alpha"), 3))
            self.irr_f1_val.setText(_fmt_num(d.get("macro_onset_f1"), 3))
            _fill_table_rows(
                self.irr_rows_table,
                [
                    [
                        r.get("subject", ""),
                        r.get("behavior", ""),
                        _fmt_num(r.get("cohens_kappa"), 3),
                        (
                            f"[{r['cohens_kappa_ci95_low']:.3f}, {r['cohens_kappa_ci95_high']:.3f}]"
                            if r.get("cohens_kappa_ci95_low") is not None
                            and r.get("cohens_kappa_ci95_high") is not None
                            else "—"
                        ),
                        _fmt_num(r.get("krippendorff_alpha"), 3),
                        _fmt_num(r.get("fleiss_kappa"), 3),
                        _fmt_num(r.get("pabak"), 3),
                        _fmt_num(r.get("onset_f1"), 3),
                    ]
                    for r in (d.get("rows") or [])
                ],
            )
            dis_list = d.get("disagreements") or []
            dis_frames = [
                int(round(float(b.get("start_s", 0.0)) * eff_fps)) for b in dis_list
            ]
            _fill_table_rows(
                self.irr_disagreements_table,
                [
                    [
                        frm,
                        b.get("subject", ""),
                        b.get("behavior", ""),
                        _fmt_num(b.get("start_s"), 2),
                        _fmt_num(b.get("end_s"), 2),
                        _fmt_num(b.get("duration_s"), 2),
                        ", ".join(b.get("raters_active") or []),
                        ", ".join(b.get("raters_inactive") or []),
                    ]
                    for frm, b in zip(dis_frames, dis_list)
                ],
                frame_targets=dis_frames,
            )
            self.status_label.setText(
                f"IRR complete across {len(d.get('raters') or [])} raters: {len(dis_list)} disagreement bout(s)."
            )
            return

        if task_name == "cohort":
            self._last_cohort_report = result
            self.export_cohort_cmp_btn.setEnabled(bool(result.comparisons))
            d = result.to_dict()
            _fill_table_rows(
                self.cohort_cmp_table,
                [
                    [
                        c.get("behavior", ""),
                        "total_duration_s",
                        " vs ".join(c.get("groups") or []),
                        c.get("parametric_test", ""),
                        _fmt_num(c.get("p_parametric"), 4),
                        _fmt_num(c.get("q_parametric_bh"), 4),
                        _fmt_num(c.get("hedges_g"), 3),
                        _fmt_num(c.get("cliffs_delta"), 3),
                        (
                            f"[{c['mean_diff_ci95_low_s']:.3f}, {c['mean_diff_ci95_high_s']:.3f}]"
                            if c.get("mean_diff_ci95_low_s") is not None
                            and c.get("mean_diff_ci95_high_s") is not None
                            else "—"
                        ),
                        _fmt_num(c.get("logrank_p_value"), 4),
                    ]
                    for c in (d.get("comparisons") or [])
                ],
            )
            _fill_table_rows(
                self.cohort_summary_table,
                [
                    [
                        g.get("group", ""),
                        g.get("behavior", ""),
                        g.get("n_subjects", 0),
                        g.get("n_responders", 0),
                        _fmt_num(g.get("mean_total_duration_s"), 3),
                        _fmt_num(g.get("sd_total_duration_s"), 3),
                        _fmt_num(g.get("median_total_duration_s"), 3),
                        _fmt_num(g.get("median_latency_censored_s"), 3),
                    ]
                    for g in (d.get("group_summaries") or [])
                ],
            )
            _fill_table_rows(
                self.cohort_transitions_table,
                [
                    [
                        t.get("group", ""),
                        t.get("from_behavior", ""),
                        t.get("to_behavior", ""),
                        t.get("count", 0),
                        _fmt_num(t.get("probability"), 3),
                        _fmt_num(t.get("lift"), 3),
                    ]
                    for t in (d.get("transitions") or [])
                ],
            )
            self.status_label.setText(
                f"Cohort analysis complete ({d.get('analysis_unit', 'recording')} unit): "
                f"{len(d.get('comparisons') or [])} comparison row(s)."
            )

    # ------------------------------------------------------------------
    # QC Filtering, Queue & Export Helpers
    # ------------------------------------------------------------------
    def _filtered_track_qc_bouts(self) -> List[Any]:
        res = self._last_track_qc_result
        if not res:
            return []
        tqc = res["track_qc"]
        sev = str(self.tqc_severity_filter_combo.currentData() or "all")
        code = str(self.tqc_code_filter_combo.currentData() or "all")
        query = self.tqc_search_edit.text().strip().lower()
        out = []
        for bout in tqc.review_queue:
            if sev != "all" and str(bout.max_severity).lower() != sev:
                continue
            if code != "all" and code not in bout.issue_codes:
                continue
            if query:
                hay = " ".join(
                    [
                        " ".join(bout.instances),
                        " ".join(bout.issue_codes),
                        bout.recommended_action,
                        bout.summary,
                    ]
                ).lower()
                if query not in hay:
                    continue
            out.append(bout)
        return out

    def _filtered_track_qc_issues(self) -> List[Any]:
        res = self._last_track_qc_result
        if not res:
            return []
        tqc = res["track_qc"]
        sev = str(self.tqc_severity_filter_combo.currentData() or "all")
        code = str(self.tqc_code_filter_combo.currentData() or "all")
        query = self.tqc_search_edit.text().strip().lower()
        out = []
        for iss in tqc.issues:
            if sev != "all" and str(iss.severity).lower() != sev:
                continue
            if code != "all" and iss.code != code:
                continue
            if query:
                hay = " ".join([" ".join(iss.instances), iss.code, iss.message]).lower()
                if query not in hay:
                    continue
            out.append(iss)
        return out

    def _render_track_qc_filtered_tables(self) -> None:
        bouts = self._filtered_track_qc_bouts()
        _fill_table_rows(
            self.tqc_review_table,
            [
                [
                    b.rank,
                    b.anchor_frame,
                    f"{b.frame_start}..{b.frame_end}",
                    str(b.max_severity).upper(),
                    _fmt_num(b.risk_score, 2),
                    b.recommended_action,
                    ", ".join(b.instances),
                    ", ".join(b.issue_codes),
                    b.summary,
                ]
                for b in bouts
            ],
            frame_targets=[int(b.anchor_frame) for b in bouts],
            severity_col=3,
        )
        self.tqc_subtabs.setTabText(0, f"Review Queue ({len(bouts)})")

        issues = self._filtered_track_qc_issues()
        _fill_table_rows(
            self.tqc_issues_table,
            [
                [
                    iss.anchor_frame,
                    str(iss.severity).upper(),
                    iss.code,
                    (
                        str(iss.frame_start)
                        if iss.frame_start == iss.frame_end
                        else f"{iss.frame_start}..{iss.frame_end}"
                    ),
                    _fmt_num(iss.score, 2),
                    ", ".join(iss.instances),
                    iss.message,
                ]
                for iss in issues
            ],
            frame_targets=[int(iss.anchor_frame) for iss in issues],
            severity_col=1,
        )
        self.tqc_subtabs.setTabText(1, f"All Issues ({len(issues)})")
        self.tqc_queue_btn.setEnabled(bool(bouts))

    def _render_behavior_qc_table(self) -> None:
        if not self._last_behavior_result:
            return
        qc = self._last_behavior_result.get("qc")
        if qc is None:
            return
        eff_fps = self._effective_fps() or 30.0
        sev = str(self.beh_qc_severity_combo.currentData() or "all")
        filtered = [
            iss for iss in qc.issues if sev == "all" or str(iss.severity).lower() == sev
        ]
        qc_frames: List[Optional[int]] = [
            int(round(float(iss.timestamp) * eff_fps))
            if iss.timestamp is not None
            else None
            for iss in filtered
        ]
        _fill_table_rows(
            self.beh_qc_table,
            [
                [
                    frm,
                    str(iss.severity).upper(),
                    iss.code,
                    iss.line_number,
                    iss.subject or "",
                    iss.behavior or "",
                    _fmt_num(iss.timestamp, 3),
                    iss.message,
                ]
                for frm, iss in zip(qc_frames, filtered)
            ],
            frame_targets=qc_frames,
            severity_col=1,
        )
        self.beh_subtabs.setTabText(2, f"Ethogram QC ({len(filtered)})")

    def _export_track_qc_bundle(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, Path]]:
        res = self._last_track_qc_result
        if not res:
            return None
        tqc = res["track_qc"]
        if output_dir is None:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Track QC Report",
                str(Path(self.source_edit.text().strip() or Path.cwd()).parent),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)

        from annolid.postprocessing.track_qc import (
            write_review_queue_csv,
            write_track_qc_issues_csv,
            write_track_qc_report_json,
        )

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            json_path = write_track_qc_report_json(
                tqc, out_dir / "track_qc_report.json"
            )
            issues_path = write_track_qc_issues_csv(
                tqc.issues, out_dir / "track_qc_issues.csv"
            )
            queue_path = write_review_queue_csv(
                tqc.review_queue, out_dir / "track_qc_review_queue.csv"
            )
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Failed", f"Could not export Track QC report:\n{exc}"
            )
            return None
        self.status_label.setText(f"Track QC bundle exported to {out_dir}")
        return {
            "json": json_path,
            "issues_csv": issues_path,
            "review_queue_csv": queue_path,
        }

    def _send_track_qc_to_queue(self) -> None:
        bouts = self._filtered_track_qc_bouts()
        if not bouts and self._last_track_qc_result:
            bouts = list(self._last_track_qc_result["track_qc"].review_queue)
        if not bouts:
            return
        reasons_map: Dict[int, str] = {}
        ordered_frames: List[int] = []
        seen: set[int] = set()
        for bout in bouts:
            f_idx = int(bout.anchor_frame)
            codes = ", ".join(bout.issue_codes)
            entry = f"[{str(bout.max_severity).upper()}] {codes}: {bout.summary}"
            if f_idx in reasons_map:
                reasons_map[f_idx] = f"{reasons_map[f_idx]} | {entry}"
            else:
                reasons_map[f_idx] = entry
            if f_idx not in seen:
                seen.add(f_idx)
                ordered_frames.append(f_idx)
        video_path = ""
        if self._owner_window is not None:
            video_path = str(getattr(self._owner_window, "video_file", "") or "")
        if not video_path:
            raw = self.source_edit.text().strip()
            if raw and Path(raw).is_file() and Path(raw).suffix.lower() != ".csv":
                video_path = raw
        self.queueFramesRequested.emit(ordered_frames, video_path, reasons_map)
        self.status_label.setText(
            f"Queued {len(ordered_frames)} Track QC anchor frame(s) in Frame Selection Queue."
        )

    def _request_identity_governor(self) -> None:
        target = ""
        if self._last_track_qc_result and self._last_track_qc_result.get("track_input"):
            cand = Path(str(self._last_track_qc_result["track_input"]))
            target = str(cand if cand.is_dir() else cand.parent)
        elif self.source_edit.text().strip():
            cand = Path(self.source_edit.text().strip()).expanduser()
            if cand.is_dir():
                target = str(cand)
            elif cand.with_suffix("").is_dir():
                target = str(cand.with_suffix(""))
            else:
                target = str(cand.parent)
        self.openIdentityGovernorRequested.emit(target)

    def _export_behavior_qc_report(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, Path]]:
        if not self._last_behavior_result:
            return None
        qc = self._last_behavior_result.get("qc")
        if qc is None:
            return None
        if output_dir is None:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Ethogram QC Report",
                str(Path(self.events_csv_edit.text().strip() or Path.cwd()).parent),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            json_path = out_dir / "behavior_qc_report.json"
            csv_path = out_dir / "behavior_qc_issues.csv"
            write_qc_report_json(qc, json_path)
            write_qc_issues_csv(qc, csv_path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Failed", f"Could not export Ethogram QC report:\n{exc}"
            )
            return None
        self.status_label.setText(f"Ethogram QC report exported to {out_dir}")
        return {"json": json_path, "csv": csv_path}

    # ------------------------------------------------------------------
    # Export & Open Helpers
    # ------------------------------------------------------------------
    def _open_report_html(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.html_path.is_file()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._last_report_artifacts.html_path))
            )

    def _open_report_md(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.markdown_path.is_file()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(
                    str(self._last_report_artifacts.markdown_path)
                )
            )

    def _open_report_folder(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.output_dir.is_dir()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._last_report_artifacts.output_dir))
            )

    def _export_kinematics_events_csv(self) -> None:
        if self._last_kinematics_report is None:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Kinematics Bouts as Behavior Events CSV",
            "kinematics_events.csv",
            "CSV Files (*.csv)",
        )
        if chosen:
            _require_pandas_analytics("Kinematics events export")
            from annolid.postprocessing.kinematics_stats import (
                write_kinematics_events_csv,
            )

            write_kinematics_events_csv(self._last_kinematics_report, Path(chosen))
            self.status_label.setText(f"Exported kinematics bouts to {chosen}")

    def _export_irr_disagreements_csv(self) -> None:
        if self._last_irr_report is None:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export IRR Disagreement Bouts CSV",
            "irr_disagreements.csv",
            "CSV Files (*.csv)",
        )
        if chosen:
            write_irr_disagreements_csv(
                self._last_irr_report.disagreements, Path(chosen)
            )
            self.status_label.setText(f"Exported IRR disagreements to {chosen}")

    def _export_cohort_comparisons_csv(self) -> None:
        if self._last_cohort_report is None:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Cohort Inferential Comparisons CSV",
            "cohort_comparisons.csv",
            "CSV Files (*.csv)",
        )
        if chosen:
            write_cohort_comparisons_csv(
                self._last_cohort_report.comparisons, Path(chosen)
            )
            self.status_label.setText(f"Exported cohort comparisons to {chosen}")

    def _export_behavior_ethogram_svg(self) -> None:
        if not self._last_behavior_result:
            return
        intervals = self._last_behavior_result.get("intervals") or []
        if not intervals:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Ethogram Plot SVG",
            "ethogram.svg",
            "SVG Vector Graphics (*.svg)",
        )
        if not chosen:
            return
        schema = (
            getattr(self._owner_window, "project_schema", None)
            if self._owner_window is not None
            else None
        )
        write_ethogram_svg(
            intervals,
            Path(chosen),
            schema=schema,
            exclude_behaviors=self._last_behavior_result.get("exclude_behaviors"),
        )
        self.status_label.setText(f"Exported ethogram SVG to {chosen}")

    def _export_behavior_transitions(self) -> None:
        if not self._last_behavior_result:
            return
        edges = self._last_behavior_result.get("transitions") or []
        if not edges:
            return
        chosen, sel_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Behavioral Transition Diagram",
            "transitions.svg",
            "SVG Flow Diagram (*.svg);;Graphviz DOT Script (*.dot)",
        )
        if not chosen:
            return
        out = Path(chosen)
        if out.suffix.lower() == ".dot" or "DOT" in sel_filter:
            if out.suffix.lower() != ".dot":
                out = out.with_suffix(".dot")
            write_transitions_graphviz_dot(edges, out)
        else:
            if out.suffix.lower() != ".svg":
                out = out.with_suffix(".svg")
            write_transitions_svg(edges, out)
        self.status_label.setText(f"Exported behavioral transitions to {out}")


class AnalysisStudioDialog(QtWidgets.QDialog):
    """Non-modal top-level dialog hosting ``AnalysisStudioWidget``."""

    jumpToFrameRequested = QtCore.Signal(int)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    openIdentityGovernorRequested = QtCore.Signal(str)

    def __init__(
        self,
        *,
        owner_window: Optional[QtWidgets.QWidget] = None,
        initial_source: Optional[str | Path] = None,
        initial_tab: str = "report",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid Analysis, Statistics & Reporting Studio")
        self.resize(1280, 860)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.studio = AnalysisStudioWidget(
            owner_window=owner_window or parent,
            initial_source=initial_source,
            parent=self,
        )
        self.studio.jumpToFrameRequested.connect(self.jumpToFrameRequested.emit)
        self.studio.queueFramesRequested.connect(self.queueFramesRequested.emit)
        self.studio.openIdentityGovernorRequested.connect(
            self.openIdentityGovernorRequested.emit
        )
        self.studio.select_tab(initial_tab)
        lay.addWidget(self.studio)

    def shutdown(self, wait_ms: int = 5000) -> None:
        self.studio.shutdown(wait_ms=wait_ms)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.studio.shutdown()
        super().closeEvent(event)
