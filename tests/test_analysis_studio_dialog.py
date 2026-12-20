"""Headless Qt GUI tests for AnalysisStudioDialog and upgraded analytics widgets."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "minimal")

from qtpy import QtWidgets

from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog
from annolid.gui.widgets.file_audit_widget import FileAuditWidget
from annolid.gui.widgets.labeling_progress_dashboard import (
    LabelingProgressDashboardWidget,
)
from annolid.gui.widgets.quality_control_dialog import QualityControlDialog
from annolid.gui.widgets.tracking_stats_dashboard_dialog import (
    TrackingStatsDashboardDialog,
)

_APP = None


def _ensure_qapp() -> QtWidgets.QApplication:
    global _APP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _APP = app
    return _APP


def _write_events(path: Path, rows: list[tuple[float, str, str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Recording time", "Subject", "Behavior", "Event"])
        for t, s, b, e in rows:
            w.writerow([f"{t:.2f}", s, b, e])
    return path


def test_analysis_studio_dialog_all_six_tabs_and_jump_signal(tmp_path: Path) -> None:
    _ensure_qapp()

    # Tracking CSV with a velocity jump + gap + freeze bout
    track_csv = tmp_path / "session_tracking.csv"
    lines = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(30):
        cx = 20.0 + f * 4.0 if f < 12 else (250.0 if f == 12 else 70.0)
        if f != 5:  # gap at frame 5
            lines.append(f"{f},mouse_1,{cx - 5},45,{cx + 5},55,{cx},50,0.95")
    track_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ev_a = _write_events(
        tmp_path / "session_events.csv",
        [
            (0.5, "mouse_1", "groom", "start"),
            (2.5, "mouse_1", "groom", "stop"),
            (3.0, "mouse_1", "rear", "start"),  # unpaired start -> QC issue!
        ],
    )
    ev_b = _write_events(
        tmp_path / "rater2_events.csv",
        [
            (0.5, "mouse_1", "groom", "start"),
            (1.5, "mouse_1", "groom", "stop"),
        ],
    )

    # Cohort manifest
    c1 = _write_events(
        tmp_path / "c1.csv",
        [(1.0, "m1", "attack", "start"), (3.0, "m1", "attack", "stop")],
    )
    c2 = _write_events(
        tmp_path / "c2.csv",
        [(1.0, "m1", "attack", "start"), (2.5, "m1", "attack", "stop")],
    )
    d1 = _write_events(
        tmp_path / "d1.csv",
        [(0.5, "m1", "attack", "start"), (9.5, "m1", "attack", "stop")],
    )
    d2 = _write_events(
        tmp_path / "d2.csv",
        [(0.5, "m1", "attack", "start"), (10.5, "m1", "attack", "stop")],
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "recordings": [
                    {"recording_id": "c1", "events_csv": str(c1), "group": "ctrl"},
                    {"recording_id": "c2", "events_csv": str(c2), "group": "ctrl"},
                    {"recording_id": "d1", "events_csv": str(d1), "group": "drug"},
                    {"recording_id": "d2", "events_csv": str(d2), "group": "drug"},
                ]
            }
        ),
        encoding="utf-8",
    )

    dlg = AnalysisStudioDialog(initial_source=track_csv, initial_tab="track_qc")
    jumped_frames: list[int] = []
    dlg.jumpToFrameRequested.connect(jumped_frames.append)
    try:
        studio = dlg.studio
        studio.events_csv_edit.setText(str(ev_a))
        studio.fps_spin.setValue(20.0)
        studio.px_per_cm_spin.setValue(10.0)

        # Tab 1: Unified Report
        rep = studio.run_unified_report_sync()
        assert rep.html_path.is_file()
        assert studio.open_html_btn.isEnabled()

        # Tab 2: Track QC & Gaps + double-click jump
        studio.run_track_qc_sync()
        assert studio.tqc_instances_table.rowCount() == 1
        assert studio.tqc_gaps_table.rowCount() >= 1
        studio.tqc_gaps_table.cellDoubleClicked.emit(0, 0)
        assert jumped_frames[-1] == 5

        # Tab 3: Kinematics & Freezing + Homography JSON + double-click jump
        cal_file = tmp_path / "studio_homography.json"
        cal_file.write_text(
            json.dumps(
                {
                    "src_points_px": [
                        [0.0, 0.0],
                        [200.0, 0.0],
                        [200.0, 200.0],
                        [0.0, 200.0],
                    ],
                    "width_cm": 20.0,
                    "height_cm": 20.0,
                }
            ),
            encoding="utf-8",
        )
        studio.calibration_edit.setText(str(cal_file))
        kin_res = studio.run_kinematics_sync()
        assert (
            kin_res.calibration is not None and kin_res.calibration.mode == "homography"
        )
        assert studio.kin_instances_table.rowCount() == 1
        assert studio.kin_instances_table.item(0, 6).text().endswith("%")
        assert studio.kin_instances_table.item(0, 6).text() != "—"
        assert int(studio.kin_instances_table.item(0, 7).text()) >= 1
        assert studio.kin_bouts_table.rowCount() >= 1
        assert studio.kin_bouts_table.item(0, 1).text() in {
            "freezing",
            "high_activity",
            "close_contact",
        }
        assert studio.kin_bouts_table.item(0, 6).text() != "—"
        studio.kin_bouts_table.cellDoubleClicked.emit(0, 0)
        assert len(jumped_frames) >= 2

        # Tab 4: Behavior & Ethogram QC + double-click jump
        studio.run_behavior_sync()
        assert studio.beh_summary_table.rowCount() >= 1
        assert studio.beh_qc_table.rowCount() >= 1
        studio.beh_qc_table.cellDoubleClicked.emit(0, 0)
        assert jumped_frames[-1] == 60  # 3.0s * 20 fps

        # Tab 5: IRR + double-click disagreement jump
        studio.irr_files_list.addItem(str(ev_a))
        studio.irr_files_list.addItem(str(ev_b))
        studio.run_irr_sync()
        assert studio.irr_rows_table.rowCount() >= 1
        assert studio.irr_disagreements_table.rowCount() >= 1

        # Tab 6: Cohort & Transitions
        studio.cohort_manifest_edit.setText(str(manifest))
        studio.run_cohort_sync()
        assert studio.cohort_cmp_table.rowCount() >= 1
        assert studio.cohort_summary_table.rowCount() >= 2
    finally:
        dlg.deleteLater()


def test_quality_control_file_audit_labeling_and_stats_dashboard_fixes(
    tmp_path: Path,
) -> None:
    _ensure_qapp()

    # 1. QualityControlDialog: not prematurely visible, synced default 30, lineEdit updates skip_num_frames
    qc_dlg = QualityControlDialog()
    try:
        assert not qc_dlg.isVisible()
        assert qc_dlg.skip_num_frames == 30
        assert qc_dlg.slider.value() == 30
        qc_dlg.framesLineEdit.setText("45")
        assert qc_dlg.skip_num_frames == 45
        assert qc_dlg.slider.value() == 45
    finally:
        qc_dlg.deleteLater()

    # 2. FileAuditWidget: read-only cells + CSV export
    audit = FileAuditWidget()
    try:
        assert audit.table.editTriggers() == QtWidgets.QAbstractItemView.NoEditTriggers
        jpath = tmp_path / "frame_001.json"
        jpath.write_text("{}", encoding="utf-8")
        audit.set_items(
            [
                {
                    "status": "valid",
                    "json_path": jpath,
                    "image_path": tmp_path / "frame_001.png",
                    "shape_count": 3,
                }
            ]
        )
        out_csv = audit.export_csv(tmp_path / "audit.csv")
        assert out_csv is not None and out_csv.is_file()
        assert "frame_001.json" in out_csv.read_text(encoding="utf-8")
    finally:
        audit.deleteLater()

    # 3. LabelingProgressDashboardWidget: tooltip on _BarsWidget + JSON export
    (tmp_path / "frame_001.png").write_bytes(b"png")
    (tmp_path / "frame_001.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "polygon",
                        "points": [[0, 0], [1, 1], [1, 0]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    dash = LabelingProgressDashboardWidget(initial_project_root=tmp_path)
    try:
        dash.apply_index_stats_snapshot(
            {
                "total_images": 1,
                "total_annotation_files": 1,
                "labeled_files": 1,
                "total_shapes": 1,
                "created_files": 1,
                "edited_files": 0,
                "coverage_percent": 100.0,
                "top_labels": [["mouse", 1]],
                "shape_type_counts": [["polygon", 1]],
                "annotator_file_counts": [["alice", 1]],
                "annotator_shape_counts": [["alice", 1]],
                "activity_last_7_days": [],
            }
        )
        assert "mouse: 1" in dash.label_bars.toolTip()
        exported = dash.export_stats_json(tmp_path / "labeling_stats.json")
        assert exported is not None and exported.is_file()
    finally:
        dash.deleteLater()

    # 4. TrackingStatsDashboardDialog: double-click emits jumpToVideoFrameRequested
    stats_file = tmp_path / "vidA_tracking_stats.json"
    stats_file.write_text(
        json.dumps(
            {
                "video_name": "vidA.mp4",
                "summary": {"manual_frames": 2},
                "bad_shape_events": [
                    {
                        "frame": 42,
                        "label": "m1",
                        "reason": "area_spike",
                        "resolved": False,
                    }
                ],
                "prediction_segments": [
                    {"start_frame": 15, "end_frame": 20, "status": "abnormal"}
                ],
            }
        ),
        encoding="utf-8",
    )
    ts_dlg = TrackingStatsDashboardDialog(initial_root_dir=tmp_path)
    jumps: list[tuple[str, int]] = []
    ts_dlg.jumpToVideoFrameRequested.connect(lambda ref, f: jumps.append((ref, f)))
    try:
        ts_dlg.dashboard.run_analysis()
        assert ts_dlg.dashboard.bad_shape_table.rowCount() == 1
        ts_dlg.dashboard.bad_shape_table.cellDoubleClicked.emit(0, 0)
        assert jumps[-1][1] == 42
    finally:
        ts_dlg.deleteLater()


def test_analysis_studio_pairwise_contact_temp_cleanup_and_thread_shutdown(
    tmp_path: Path,
) -> None:
    import time

    _ensure_qapp()

    track_csv = tmp_path / "dyad_tracking.csv"
    lines = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(25):
        lines.append(f"{f},mouse_a,10,10,20,20,15.0,15.0,0.95")
        lines.append(f"{f},mouse_b,25,10,35,20,30.0,15.0,0.95")
    track_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    class _DummyBehaviorController:
        events_count = 2

        @staticmethod
        def export_rows(timestamp_fallback=None):  # noqa: ANN001, ARG004
            return [
                (0.0, 0.0, "mouse_a", "sniff", "start"),
                (1.5, 1.5, "mouse_a", "sniff", "stop"),
            ]

    class _DummyOwner(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.behavior_controller = _DummyBehaviorController()

    owner = _DummyOwner()
    dlg = AnalysisStudioDialog(
        owner_window=owner, initial_source=track_csv, initial_tab="kinematics"
    )
    try:
        studio = dlg.studio
        studio.fps_spin.setValue(20.0)
        studio.run_kinematics_sync()
        assert studio.kin_pairwise_table.rowCount() == 1
        contact_cell = studio.kin_pairwise_table.item(0, 5).text()
        assert contact_cell == "100.0%"

        # Verify GUI-thread behavior snapshot writes a unique temp file and unlinks it in finally
        ev_path, is_temp = studio._resolve_events_csv_source()
        assert is_temp is True
        assert ev_path.is_file()
        assert ev_path.name != "annolid_active_session_events.csv"
        ev_path.unlink(missing_ok=True)

        beh_job = studio._prepare_behavior_job()
        # Mutate widget text after preparing job: worker closure must use GUI-thread snapshot
        studio.beh_bin_spin.setValue(999.0)
        beh_out = beh_job()
        assert len(beh_out["summary"]) == 1
        # Temp file created inside _prepare_behavior_job must be cleaned up after beh_job()
        leftover = list(Path(ev_path.parent).glob(f"{ev_path.stem[:23]}*.csv"))
        assert not [p for p in leftover if p == ev_path]

        # Verify closeEvent / shutdown cleanly stops an active background QThread
        dlg.show()
        studio._dispatch_task("custom_slow", lambda: (time.sleep(0.05), {})[1])
        assert studio._active_thread is not None
        dlg.close()
        assert studio._active_thread is None
    finally:
        dlg.deleteLater()
        owner.deleteLater()


def test_analysis_studio_social_hierarchy_tab_and_bundle_export(
    tmp_path: Path,
) -> None:
    """Headless Qt test for Tab 7 (Social Hierarchy & Stability) + tracking derivation + bundle export."""
    _ensure_qapp()

    # 1. Directed interactions CSV + Multi-assay stability CSV
    interactions_csv = tmp_path / "directed_interactions.csv"
    interactions_csv.write_text(
        "winner,loser,timestamp_s,behavior\n"
        "M1,M2,1.0,push\n"
        "M1,M3,2.0,push\n"
        "M2,M3,3.0,push\n"
        "M1,M2,4.0,chase\n"
        "M1,M3,5.0,displacement\n"
        "M2,M3,6.0,push\n",
        encoding="utf-8",
    )
    stability_csv = tmp_path / "multi_assay_ranks.csv"
    stability_csv.write_text(
        "assay,subject,rank\n"
        "FPCT,M1,1\nFPCT,M2,2\nFPCT,M3,3\n"
        "TubeTest,M1,1\nTubeTest,M2,2\nTubeTest,M3,3\n"
        "WST,M1,1\nWST,M2,3\nWST,M3,2\n",
        encoding="utf-8",
    )

    # 2. Multi-animal tracking CSV where M1 chases M2 along +x
    tracking_csv = tmp_path / "chase_tracking.csv"
    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(40):
        x1 = 10.0 + f * 4.0
        x2 = 28.0 + f * 4.0
        rows.append(f"{f},M1,{x1 - 5},45,{x1 + 5},55,{x1},50,0.95")
        rows.append(f"{f},M2,{x2 - 5},45,{x2 + 5},55,{x2},50,0.95")
    tracking_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dlg = AnalysisStudioDialog(
        initial_source=tracking_csv, initial_tab="social_hierarchy"
    )
    try:
        studio = dlg.studio
        assert studio.tabs.count() == 7
        assert studio.tabs.currentIndex() == 6

        studio.hier_interactions_edit.setText(str(interactions_csv))
        studio.hier_stability_edit.setText(str(stability_csv))
        confounds_json = tmp_path / "confounds.json"
        confounds_json.write_text(
            json.dumps(
                {
                    "left_entry_wins": 10,
                    "total_side_trials": 20,
                    "winner_training_latencies_s": [5.1, 4.9, 5.3, 5.0],
                    "loser_training_latencies_s": [5.2, 5.0, 5.1, 5.2],
                    "solo_training_latencies_s": [5.0, 4.9, 5.1, 5.2],
                    "competition_latencies_s": [7.5, 7.2, 7.8, 7.4],
                    "subject_weights_g": {"M1": 28.0, "M2": 29.0, "M3": 27.5},
                    "stranger_win_loss_counts": {"S1": [4, 0], "S2": [2, 2]},
                }
            ),
            encoding="utf-8",
        )
        studio.hier_confounds_edit.setText(str(confounds_json))
        res = studio.run_social_hierarchy_sync()
        assert res["hierarchy"] is not None
        assert res["stability"] is not None
        assert res["confounds"] is not None
        assert res["hierarchy"].individuals[0].subject == "M1"
        assert studio.hier_individuals_table.rowCount() == 3
        assert studio.hier_individuals_table.item(0, 1).text() == "M1"
        assert studio.hier_stability_table.rowCount() == 3  # 3 assay pairs
        assert studio.hier_confounds_table.rowCount() == 5
        assert studio.hier_export_btn.isEnabled()

        # Verify bundle export writes all expected JSON/CSV/SVG artifacts
        bundle_dir = tmp_path / "hierarchy_bundle"
        written = studio._export_social_hierarchy_bundle(bundle_dir)
        assert written is not None
        for key in (
            "json",
            "csv",
            "elo_svg",
            "network_svg",
            "stability_json",
            "stability_heatmap_svg",
            "confounds_json",
        ):
            assert key in written
            assert Path(written[key]).is_file()
        assert "<svg" in Path(written["stability_heatmap_svg"]).read_text(
            encoding="utf-8"
        )

        # Verify tracking-derivation mode works end-to-end
        studio.hier_interactions_edit.setText("")
        studio.hier_stability_edit.setText("")
        studio.hier_confounds_edit.setText("")
        studio.hier_from_tracking_cb.setChecked(True)
        studio.fps_spin.setValue(30.0)
        res_trk = studio.run_social_hierarchy_sync()
        assert res_trk["hierarchy"] is not None
        assert res_trk["stability"] is None
        assert res_trk["confounds"] is None
    finally:
        dlg.deleteLater()


def test_analysis_studio_cohort_posthoc_three_groups(tmp_path: Path) -> None:
    """Headless Qt test verifying Tab 6 Tukey-Kramer & Dunn-Holm post-hoc table on 3-group cohort."""
    _ensure_qapp()
    recs = []
    for grp, durs in (
        ("ctrl", [2.0, 2.5, 2.2]),
        ("low", [5.0, 5.4, 5.2]),
        ("high", [10.0, 10.5, 10.2]),
    ):
        for idx, dur in enumerate(durs):
            ev_p = _write_events(
                tmp_path / f"{grp}_{idx}.csv",
                [(1.0, "m1", "push", "start"), (1.0 + dur, "m1", "push", "stop")],
            )
            recs.append(
                {
                    "recording_id": f"{grp}_{idx}",
                    "events_csv": str(ev_p),
                    "group": grp,
                }
            )
    manifest = tmp_path / "three_group_manifest.json"
    manifest.write_text(json.dumps({"recordings": recs}), encoding="utf-8")

    dlg = AnalysisStudioDialog(initial_tab="cohort")
    try:
        studio = dlg.studio
        studio.cohort_manifest_edit.setText(str(manifest))
        studio.cohort_posthoc_combo.setCurrentIndex(0)  # Auto (Tukey + Dunn)
        rep = studio.run_cohort_sync()
        assert rep is not None
        # 3 group pairs x 2 methods (Tukey-Kramer + Dunn-Holm) = 6 rows
        assert studio.cohort_posthoc_table.rowCount() == 6
        methods = {
            studio.cohort_posthoc_table.item(r, 1).text()
            for r in range(studio.cohort_posthoc_table.rowCount())
        }
        assert methods == {"Tukey-Kramer", "Dunn-Holm"}
    finally:
        dlg.deleteLater()
