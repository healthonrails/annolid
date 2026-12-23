"""Unified Scientific Analysis, Statistics, QC & Reporting Studio for Annolid."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets._qc_ui_helpers import apply_status_label_style
from annolid.gui.widgets.analysis_studio_runners import (
    _ORIG_STUDIO_SYMBOLS,
    AnalysisStudioRunnersMixin,
    _CallableWorker,
    _require_pandas_analytics,
)
from annolid.gui.widgets.analysis_studio_tabs import (
    AnalysisStudioTabsMixin,
    _configure_table,
    _fill_table_rows,
    _fmt_num,
)
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.services.unified_reporting import UnifiedReportArtifacts

__all__ = [
    "AnalysisStudioDialog",
    "AnalysisStudioRunnersMixin",
    "AnalysisStudioTabsMixin",
    "AnalysisStudioWidget",
    "_CallableWorker",
    "_configure_table",
    "_fill_table_rows",
    "_fmt_num",
    "_require_pandas_analytics",
]


class AnalysisStudioWidget(
    AnalysisStudioTabsMixin, AnalysisStudioRunnersMixin, QtWidgets.QWidget
):
    """Non-blocking 7-tab workbench for QC, Kinematics, Ethograms, IRR, Cohorts, Hierarchy, and Reports."""

    jumpToFrameRequested = QtCore.Signal(int)
    queueFramesRequested = QtCore.Signal(list, str, dict)
    openIdentityGovernorRequested = QtCore.Signal(str)

    _TAB_INDEX_BY_KEY: ClassVar[dict[str, int]] = {
        "report": 0,
        "track_qc": 1,
        "kinematics": 2,
        "behavior": 3,
        "irr": 4,
        "cohort": 5,
        "social_hierarchy": 6,
        "hierarchy": 6,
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
        self._last_cohort_posthoc: List[Dict[str, Any]] = []
        self._last_hierarchy_result: Optional[Dict[str, Any]] = None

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
        self.calibrate_interactive_btn = QtWidgets.QPushButton("Calibrate…", self)
        self.calibrate_interactive_btn.setToolTip(
            "Launch interactive 2-point ruler or 4-corner perspective homography calibrator on a video frame"
        )
        self.calibrate_interactive_btn.clicked.connect(self._open_spatial_calibrator)
        calib_row.addWidget(self.calibration_edit, 1)
        calib_row.addWidget(self.calibration_browse_btn)
        calib_row.addWidget(self.calibrate_interactive_btn)
        ctx_grid.addLayout(calib_row, 2, 1, 1, 6)

        rigor_row = QtWidgets.QHBoxLayout()
        rigor_row.addWidget(QtWidgets.QLabel("Timestamps CSV:"))
        self.timestamps_csv_edit = QtWidgets.QLineEdit(self)
        self.timestamps_csv_edit.setPlaceholderText(
            "Optional hardware frame timestamps CSV (Miniscope, Bonsai, FLIR)"
        )
        self.timestamps_browse_btn = QtWidgets.QPushButton("Timestamps…", self)
        self.timestamps_browse_btn.clicked.connect(self._browse_timestamps_csv)
        self.check_timing_btn = QtWidgets.QPushButton("Check Timing", self)
        self.check_timing_btn.setToolTip(
            "Inspect source video for Variable Frame Rate (VFR) drift or dropped frames"
        )
        self.check_timing_btn.clicked.connect(self._check_source_timing)
        rigor_row.addWidget(self.timestamps_csv_edit, 1)
        rigor_row.addWidget(self.timestamps_browse_btn)
        rigor_row.addWidget(self.check_timing_btn)
        rigor_row.addSpacing(8)
        rigor_row.addWidget(QtWidgets.QLabel("Blinding:"))
        self.blinding_manifest_edit = QtWidgets.QLineEdit(self)
        self.blinding_manifest_edit.setPlaceholderText(
            "Optional blinding_manifest.json for ARRIVE 2.0 report card"
        )
        self.blinding_browse_btn = QtWidgets.QPushButton("Manifest…", self)
        self.blinding_browse_btn.clicked.connect(self._browse_blinding_manifest)
        rigor_row.addWidget(self.blinding_manifest_edit, 1)
        rigor_row.addWidget(self.blinding_browse_btn)
        ctx_grid.addLayout(rigor_row, 3, 1, 1, 6)
        root.addWidget(ctx_group)

        # Main 7-Tab Workbench
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_report_tab(), "1. Unified Report")
        self.tabs.addTab(self._build_track_qc_tab(), "2. Track QC & Gaps")
        self.tabs.addTab(self._build_kinematics_tab(), "3. Kinematics & Freezing")
        self.tabs.addTab(self._build_behavior_tab(), "4. Behavior & Ethogram QC")
        self.tabs.addTab(self._build_irr_tab(), "5. Inter-Rater Reliability")
        self.tabs.addTab(self._build_cohort_tab(), "6. Cohort & Transitions")
        self.tabs.addTab(self._build_social_hierarchy_tab(), "7. Social Hierarchy")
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

    # ------------------------------------------------------------------
    # Context & Jump Helpers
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

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Worker Slot & Result Rendering
    # ------------------------------------------------------------------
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
            self._apply_report_result(result)
        elif task_name == "track_qc" and isinstance(result, dict):
            self._apply_track_qc_result(result)
        elif task_name == "kinematics":
            self._apply_kinematics_result(result)
        elif task_name == "behavior" and isinstance(result, dict):
            self._apply_behavior_result(result)
        elif task_name == "irr":
            self._apply_irr_result(result, eff_fps=eff_fps)
        elif task_name == "cohort":
            self._apply_cohort_result(result)
        elif task_name == "social_hierarchy" and isinstance(result, dict):
            self._apply_social_hierarchy_result(result)

    def _apply_report_result(self, result: Any) -> None:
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
        except Exception as exc:
            logger.debug(
                "Failed rendering markdown report preview %s: %s",
                result.markdown_path,
                exc,
            )
            self.report_preview.setPlainText(str(result.html_path))
        self.status_label.setText(f"Unified report saved to {result.html_path}")

    def _apply_track_qc_result(self, result: Dict[str, Any]) -> None:
        self._last_track_qc_result = result
        tqc = result["track_qc"]
        gaps = result["gaps"]
        self.tqc_export_btn.setEnabled(True)
        self.tqc_queue_btn.setEnabled(bool(tqc.review_queue))

        gate = "FAIL" if tqc.has_errors else ("WARN" if tqc.warning_count else "PASS")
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

    def _apply_kinematics_result(self, result: Any) -> None:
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
                    _fmt_num(r.get("freezing_percent", r.get("freezing_pct")), 1, "%"),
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

    def _apply_behavior_result(self, result: Dict[str, Any]) -> None:
        self._last_behavior_result = result
        has_intervals = bool(result.get("intervals"))
        self.export_ethogram_svg_btn.setEnabled(has_intervals)
        self.export_time_budget_svg_btn.setEnabled(bool(result.get("summary")))
        self.export_transitions_btn.setEnabled(bool(result.get("transitions")))
        self.export_beh_qc_btn.setEnabled(result.get("qc") is not None)
        self.export_boris_formats_btn.setEnabled(bool(result.get("raw_rows")))
        self.export_beh_xlsx_btn.setEnabled(
            bool(result.get("summary") or result.get("raw_rows"))
        )
        summary = result["summary"]
        binned = result["binned"]
        latencies = result.get("latencies") or []
        qc = result["qc"]
        _fill_table_rows(
            self.beh_summary_table,
            [
                [
                    r.subject,
                    (
                        f"{r.behavior} ({'|'.join(r.modifiers)})"
                        if getattr(r, "modifiers", ())
                        else r.behavior
                    ),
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
                    (
                        f"{b.behavior} ({'|'.join(b.modifiers)})"
                        if getattr(b, "modifiers", ())
                        else b.behavior
                    ),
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

        _fill_table_rows(
            self.beh_latency_table,
            [
                [
                    row.subject,
                    row.reference_behavior,
                    row.target_behavior,
                    row.reference_count,
                    row.paired_count,
                    row.censored_count,
                    _fmt_num(row.first_latency, 3),
                    _fmt_num(row.mean_latency, 3),
                    _fmt_num(row.median_latency, 3),
                    (
                        f"{row.min_latency:.3f}–{row.max_latency:.3f}"
                        if row.min_latency is not None and row.max_latency is not None
                        else "—"
                    ),
                ]
                for row in latencies
            ],
        )
        self.beh_subtabs.setTabText(3, f"Latency ({len(latencies)})")

        qc_status = (
            "FAILED" if qc.error_count else ("WARN" if qc.warning_count else "PASSED")
        )
        schema_note = " | Project Schema checked" if result.get("used_schema") else ""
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

    def _apply_irr_result(self, result: Any, *, eff_fps: float) -> None:
        self._last_irr_report = result
        self.export_irr_dis_btn.setEnabled(True)
        d = result.to_dict()
        self.irr_kappa_val.setText(_fmt_num(d.get("macro_cohens_kappa"), 3))
        self.irr_fleiss_val.setText(_fmt_num(d.get("macro_fleiss_kappa"), 3))
        self.irr_alpha_val.setText(_fmt_num(d.get("macro_krippendorff_alpha"), 3))
        self.irr_f1_val.setText(_fmt_num(d.get("macro_onset_f1"), 3))
        self.irr_nw_val.setText(_fmt_num(d.get("macro_sequence_similarity"), 1, "%"))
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

    def _apply_cohort_result(self, result: Any) -> None:
        self._last_cohort_report = result
        self.export_cohort_cmp_btn.setEnabled(bool(result.comparisons))
        self.export_cohort_synthetic_btn.setEnabled(
            bool(getattr(result, "subject_rows", None))
        )
        self.export_cohort_report_btn.setEnabled(True)
        self.export_cohort_xlsx_btn.setEnabled(True)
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
        sig_lookup = {
            (s.get("group"), s.get("from_behavior"), s.get("to_behavior")): s
            for s in (d.get("transition_significance") or [])
        }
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
                    _fmt_num(
                        (
                            sig_lookup.get(
                                (
                                    t.get("group"),
                                    t.get("from_behavior"),
                                    t.get("to_behavior"),
                                )
                            )
                            or {}
                        ).get("p_value_two_sided"),
                        4,
                    ),
                    (
                        sig_lookup.get(
                            (
                                t.get("group"),
                                t.get("from_behavior"),
                                t.get("to_behavior"),
                            )
                        )
                        or {}
                    ).get("direction", "—"),
                ]
                for t in (d.get("transitions") or [])
            ],
        )
        self.status_label.setText(
            f"Cohort analysis complete ({d.get('analysis_unit', 'recording')} unit): "
            f"{len(d.get('comparisons') or [])} comparison row(s)."
        )
        self._populate_cohort_posthoc_table(result)

    def _on_cohort_posthoc_mode_changed(self, *_args: Any) -> None:
        if self._last_cohort_report is not None:
            self._populate_cohort_posthoc_table(self._last_cohort_report)

    def _populate_cohort_posthoc_table(self, result: Any) -> None:
        table = getattr(self, "cohort_posthoc_table", None)
        if table is None:
            return
        if result is None:
            self._last_cohort_posthoc = []
            _fill_table_rows(table, [])
            return
        mode = str(
            self.cohort_posthoc_combo.currentData()
            if getattr(self, "cohort_posthoc_combo", None) is not None
            else "auto"
        )
        if mode == "none":
            self._last_cohort_posthoc = []
            _fill_table_rows(table, [])
            return

        from annolid.behavior.stats import dunn_posthoc, tukey_kramer_posthoc

        unit = str(getattr(result, "analysis_unit", "recording"))
        by_beh_grp: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        for row in getattr(result, "subject_rows", ()) or ():
            beh = str(row.behavior)
            grp = str(row.group)
            unit_key = (
                str(row.recording_id)
                if unit == "recording"
                else f"{row.recording_id}::{row.subject}"
            )
            by_beh_grp.setdefault(beh, {}).setdefault(grp, {}).setdefault(
                unit_key, []
            ).append(float(row.total_duration_s))

        table_rows: List[List[Any]] = []
        posthoc_records: List[Dict[str, Any]] = []
        for beh in sorted(by_beh_grp):
            grp_samples: Dict[str, List[float]] = {}
            for grp, units_map in sorted(by_beh_grp[beh].items()):
                vals = [sum(vs) / float(len(vs)) for vs in units_map.values() if vs]
                if vals:
                    grp_samples[grp] = vals
            if len(grp_samples) < 2:
                continue
            if mode == "auto" and len(grp_samples) < 3:
                continue
            methods = (
                ["tukey", "dunn"]
                if mode == "auto"
                else ([mode] if mode in {"tukey", "dunn"} else [])
            )
            grp_names = list(grp_samples.keys())
            grp_vals = [grp_samples[g] for g in grp_names]
            for meth in methods:
                try:
                    rows = (
                        tukey_kramer_posthoc(grp_vals, grp_names)
                        if meth == "tukey"
                        else dunn_posthoc(grp_vals, grp_names)
                    )
                except ValueError:
                    continue
                for pr in rows:
                    label = "Tukey-Kramer" if meth == "tukey" else "Dunn-Holm"
                    table_rows.append(
                        [
                            beh,
                            label,
                            pr.group_a,
                            pr.group_b,
                            _fmt_num(pr.stat, 3),
                            _fmt_num(pr.p_raw, 4),
                            _fmt_num(pr.p_adj, 4),
                            "Yes" if pr.p_adj < 0.05 else "No",
                        ]
                    )
                    posthoc_records.append(
                        {"behavior": beh, "method": label, **pr.to_dict()}
                    )
        self._last_cohort_posthoc = posthoc_records
        _fill_table_rows(table, table_rows)

    def _apply_social_hierarchy_result(self, result: Dict[str, Any]) -> None:
        self._last_hierarchy_result = result
        hier = result.get("hierarchy")
        stab = result.get("stability")
        conf = result.get("confounds")
        self.hier_export_btn.setEnabled(
            hier is not None or stab is not None or conf is not None
        )

        if hier is not None:
            self.hier_landau_val.setText(_fmt_num(hier.landau_h_prime, 3))
            self.hier_steepness_val.setText(_fmt_num(hier.steepness, 3))
            self.hier_trans_val.setText(
                _fmt_num(hier.triangle_transitivity, 3)
                if hier.triangle_transitivity is not None
                else "—"
            )
            self.hier_elo_stab_val.setText(_fmt_num(hier.elo_stability, 3))
            _fill_table_rows(
                self.hier_individuals_table,
                [
                    [
                        r.rank,
                        r.subject,
                        r.wins,
                        r.losses,
                        _fmt_num(r.win_rate * 100.0, 1, "%"),
                        _fmt_num(r.norm_davids_score, 3),
                        _fmt_num(r.elo_rating, 1),
                        r.out_degree,
                        r.in_degree,
                    ]
                    for r in hier.individuals
                ],
            )
        else:
            for lbl in (
                self.hier_landau_val,
                self.hier_steepness_val,
                self.hier_trans_val,
                self.hier_elo_stab_val,
            ):
                lbl.setText("—")
            _fill_table_rows(self.hier_individuals_table, [])

        if stab is not None:
            self.hier_kendall_w_val.setText(
                f"{stab.kendall_w:.3f} (p={stab.kendall_w_p:.3g})"
            )
            self.hier_flips_val.setText(str(stab.total_rank_flips))
            _fill_table_rows(
                self.hier_stability_table,
                [
                    [
                        p.assay_a,
                        p.assay_b,
                        p.n_subjects,
                        _fmt_num(p.exact_consistency_pct, 1, "%"),
                        _fmt_num(p.spearman_rho, 3),
                        _fmt_num(p.spearman_p, 4),
                        _fmt_num(p.kendall_tau_b, 3),
                        _fmt_num(p.kendall_p, 4),
                    ]
                    for p in stab.pairwise
                ],
            )
        else:
            self.hier_kendall_w_val.setText("—")
            self.hier_flips_val.setText("—")
            _fill_table_rows(self.hier_stability_table, [])

        conf_table = getattr(self, "hier_confounds_table", None)
        if conf_table is not None:
            if conf is not None:
                c_rows: List[List[Any]] = []
                if conf.side_bias_p_value is not None:
                    c_rows.append(
                        [
                            "Side-Entry Bias",
                            f"{conf.side_bias_left_wins}/{conf.side_bias_total_trials} left",
                            _fmt_num(conf.side_bias_p_value, 4),
                            "WARN" if conf.side_bias_p_value < 0.05 else "OK",
                            "Exact two-sided binomial test",
                        ]
                    )
                if conf.training_baseline_mean_diff_s is not None:
                    p_tr = (
                        conf.training_baseline_wilcoxon_p
                        if conf.training_baseline_wilcoxon_p is not None
                        else conf.training_baseline_paired_p
                    )
                    c_rows.append(
                        [
                            "Training Baseline Equivalence",
                            f"Δ={conf.training_baseline_mean_diff_s:+.2f}s",
                            _fmt_num(p_tr, 4),
                            "WARN" if (p_tr is not None and p_tr < 0.05) else "OK",
                            f"paired t p={_fmt_num(conf.training_baseline_paired_p, 4)}",
                        ]
                    )
                if conf.opponent_presence_latency_delta_s is not None:
                    p_op = (
                        conf.opponent_presence_wilcoxon_p
                        if conf.opponent_presence_wilcoxon_p is not None
                        else conf.opponent_presence_paired_p
                    )
                    c_rows.append(
                        [
                            "Opponent Presence ΔL",
                            f"ΔL={conf.opponent_presence_latency_delta_s:+.2f}s",
                            _fmt_num(p_op, 4),
                            "NOTE" if (p_op is not None and p_op < 0.05) else "OK",
                            "Competition minus solo training latency",
                        ]
                    )
                if conf.weight_rank_spearman_rho is not None:
                    c_rows.append(
                        [
                            "Body Weight vs Rank",
                            f"ρ={conf.weight_rank_spearman_rho:+.3f}",
                            _fmt_num(conf.weight_rank_p_value, 4),
                            (
                                "WARN"
                                if (
                                    conf.weight_rank_p_value is not None
                                    and conf.weight_rank_p_value < 0.05
                                )
                                else "OK"
                            ),
                            "Spearman rank correlation",
                        ]
                    )
                if conf.stranger_chance_subjects:
                    c_rows.append(
                        [
                            "Unfamiliar Stranger Control",
                            f"{conf.stranger_extreme_streak_count} streak(s)",
                            "—",
                            "WARN" if conf.stranger_extreme_streak_count > 0 else "OK",
                            f"Checked {len(conf.stranger_chance_subjects)} subject(s) against 0.50 chance",
                        ]
                    )
                _fill_table_rows(conf_table, c_rows, severity_col=3)
            else:
                _fill_table_rows(conf_table, [])

        parts: List[str] = []
        if hier is not None:
            parts.append(
                f"{len(hier.subjects)} subjects, {hier.interaction_count} interactions "
                f"(h'={hier.landau_h_prime:.3f}, steepness={hier.steepness:.3f})"
            )
        if stab is not None:
            parts.append(
                f"{len(stab.assays)} assays (Kendall W={stab.kendall_w:.3f}, "
                f"consistency={stab.mean_pairwise_consistency_pct:.1f}%)"
            )
        if conf is not None:
            parts.append(f"confound warnings={len(conf.warnings)}")
        self.status_label.setText(
            "Social hierarchy analysis complete: " + " | ".join(parts)
            if parts
            else "Social hierarchy analysis complete."
        )

    # ------------------------------------------------------------------
    # QC Filtering & Queue Helpers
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

    def _resolve_studio_symbol(self, name: str, local_value: Any) -> Any:
        orig = _ORIG_STUDIO_SYMBOLS.get(name)
        if local_value is not orig:
            return local_value
        mod_val = globals().get(name, orig)
        return mod_val if mod_val is not orig else local_value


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
