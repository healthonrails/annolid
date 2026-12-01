"""Regression tests for refactored QC backends, CLI, and upgraded QC UI surfaces."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtWidgets

from annolid.annotation.negative_frames import NEGATIVE_FRAME_FLAG
from annolid.behavior.project_schema import (
    BehaviorDefinition,
    ProjectSchema,
    SubjectDefinition,
)
from annolid.engine import cli as engine_cli
from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog
from annolid.gui.widgets.file_audit_widget import FileAuditWidget
from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchWidget
from annolid.gui.widgets.quality_control_dialog import QualityControlDialog
from annolid.gui.widgets.tracking_stats_dashboard_dialog import (
    TrackingStatsDashboardDialog,
)
from annolid.postprocessing.pose_label_qc import PoseLabelQCFlag, PoseLabelQCReport
from annolid.postprocessing.quality_control import TracksResults
from annolid.postprocessing.track_qc import evaluate_track_qc
from annolid.services.project_workspace import scan_annotation_audit
from annolid.utils.annotation_store import AnnotationStore


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_poly(cx: float, cy: float, size: float = 20.0) -> list[list[float]]:
    h = size / 2.0
    return [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]


def _write_test_video(path: Path, n_frames: int = 5) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (80, 60))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((60, 80, 3), 20 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_track_qc_dual_storage_dedup_prefix_and_body_part_action(
    tmp_path: Path,
) -> None:
    """Dual storage with non-matching prefix and metadata JSONs must not duplicate frames."""
    ann_dir = tmp_path / "session_folder"
    ann_dir.mkdir()

    # Metadata JSONs ending in digits or standard suffixes must be ignored.
    (ann_dir / "session_1_zones.json").write_text('{"shapes": []}', encoding="utf-8")
    (ann_dir / "session_tracking_stats.json").write_text("{}", encoding="utf-8")
    (ann_dir / "pose_label_qc.json").write_text("{}", encoding="utf-8")

    # Frame 0 on disk with prefix "rec" (differs from directory name "session_folder")
    # AND frame 0..2 inside rec_annotations.ndjson. Disk frame 0 must take precedence.
    (ann_dir / "rec_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    {
                        "label": "mouse_1",
                        "shape_type": "polygon",
                        "points": _make_poly(20.0, 20.0),
                        "flags": {},
                    }
                ],
                "imagePath": "rec_000000000.png",
            }
        ),
        encoding="utf-8",
    )

    store = AnnotationStore(ann_dir / "rec_annotations.ndjson")
    for f_idx in (0, 1, 2):
        shapes = [
            {
                "label": "mouse_1",
                "shape_type": "polygon",
                "points": _make_poly(20.0 + f_idx * 2.0, 20.0),
                "flags": {},
            }
        ]
        if f_idx == 2:
            shapes.append(
                {
                    "label": "ghost_parent:head",
                    "shape_type": "polygon",
                    "points": _make_poly(50.0, 50.0, size=10.0),
                    "flags": {"body_part": True, "parent_instance": "ghost_parent"},
                }
            )
        store.put_frame(
            f_idx,
            {
                "version": "5.0.1",
                "shapes": shapes,
                "imagePath": f"rec_{f_idx:09d}.png",
            },
        )

    report = evaluate_track_qc(ann_dir, expected_instances=1)
    assert report.observed_frame_count == 3
    assert report.frame_min == 0
    assert report.frame_max == 2
    assert "duplicate_instance" not in report.issue_counts
    assert report.issue_counts.get("body_part_missing_parent") == 1
    assert report.passed is True
    assert report.is_clean(strict=False) is True
    assert report.is_clean(strict=True) is False
    assert (
        report.review_queue[0].recommended_action == "link_or_relabel_body_part_parent"
    )


def test_pose_qc_cli_strict_and_missing_source_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing source exits cleanly with status 2 instead of crashing.
    rc_missing = engine_cli.main(["pose-qc", str(tmp_path / "nonexistent")])
    assert rc_missing == 2
    assert "not found" in capsys.readouterr().err.lower()

    # Negative conflict directory returns 0 without --strict and 2 with --strict.
    label_dir = tmp_path / "neg_qc"
    label_dir.mkdir()
    (label_dir / "neg_qc_000000001.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {NEGATIVE_FRAME_FLAG: True},
                "imagePath": "neg_qc_000000001.png",
                "shapes": [
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[10.0, 10.0]],
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert engine_cli.main(["pose-qc", str(label_dir)]) == 0
    capsys.readouterr()
    assert engine_cli.main(["pose-qc", str(label_dir), "--strict"]) == 2
    capsys.readouterr()


def test_tracks_results_cancellation_score_threshold_and_empty_csv(
    tmp_path: Path,
) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    empty_tr = TracksResults(tracking_csv=str(empty_csv))
    assert empty_tr.df is not None and empty_tr.df.empty

    vid_path = _write_test_video(tmp_path / "clip.mp4", n_frames=5)
    csv_path = tmp_path / "clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 30.0,
                "y2": 30.0,
                "cx": 20.0,
                "cy": 20.0,
                "instance_name": "mouse_1",
                "class_score": 0.2 if f == 0 else 0.9,
                "segmentation": np.nan,
                "tracking_id": 1,
            }
            for f in range(5)
        ]
    ).to_csv(csv_path, index=False)

    # 1. score_threshold filters frame 0 (0.2 < 0.5)
    out_filtered = tmp_path / "filtered"
    with TracksResults(str(vid_path), str(csv_path)) as trs:
        events = list(
            trs.to_labelme_json(
                str(out_filtered),
                skip_frames=1,
                score_threshold=0.5,
            )
        )
    assert trs.cap is None
    exported_jsons = [msg for _, msg in events if str(msg).endswith(".json")]
    assert "clip_000000000.json" not in exported_jsons
    assert "clip_000000001.json" in exported_jsons

    # 2. stop() / cancel_check terminates conversion early
    out_cancel = tmp_path / "cancelled"
    seen = 0
    with TracksResults(str(vid_path), str(csv_path)) as trs_c:
        gen = trs_c.to_labelme_json(str(out_cancel), skip_frames=1)
        messages = []
        for _pct, msg in gen:
            messages.append(msg)
            seen += 1
            if seen == 2:
                trs_c.stop()
    assert messages[-1] == "Cancelled"
    assert len(list(out_cancel.glob("*.json"))) <= 2


def test_audit_negative_frames_and_file_audit_widget_sorting(
    qapp, tmp_path: Path
) -> None:
    del qapp
    ann_dir = tmp_path / "neg_audit"
    ann_dir.mkdir()
    for f in range(3):
        (ann_dir / f"frame_{f:03d}.png").write_bytes(b"\x89PNG")

    # Frame 0: valid negative frame (0 shapes, marked negative_frame=True) -> valid!
    (ann_dir / "frame_000.json").write_text(
        json.dumps(
            {
                "imagePath": "frame_000.png",
                "flags": {NEGATIVE_FRAME_FLAG: True},
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )
    # Frame 1: negative conflict (marked negative_frame=True + non-zone shape) -> negative_conflict!
    (ann_dir / "frame_001.json").write_text(
        json.dumps(
            {
                "imagePath": "frame_001.png",
                "flags": {NEGATIVE_FRAME_FLAG: True},
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "point",
                        "points": [[5.0, 5.0]],
                        "flags": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Frame 2: normal valid frame with 10 shapes
    (ann_dir / "frame_002.json").write_text(
        json.dumps(
            {
                "imagePath": "frame_002.png",
                "flags": {},
                "shapes": [
                    {"label": f"m_{k}", "shape_type": "point", "points": [[k, k]]}
                    for k in range(10)
                ],
            }
        ),
        encoding="utf-8",
    )

    audit_res = scan_annotation_audit([ann_dir])
    by_name = {Path(it["json_path"]).name: it for it in audit_res["items"]}
    assert by_name["frame_000.json"]["status"] == "valid"
    assert by_name["frame_000.json"]["is_negative"] is True
    assert by_name["frame_001.json"]["status"] == "negative_conflict"
    assert by_name["frame_002.json"]["status"] == "valid"

    widget = FileAuditWidget()
    try:
        widget.set_items(audit_res["items"])
        assert "Valid: 2 | Issues: 1" in widget.summary_label.text()
        assert "negative conflict" in widget.summary_label.text()

        # Numeric sorting on Shapes column: 0 < 1 < 10 (not lexicographical 0 < 1 < 10 vs 2!)
        widget.set_items(
            [
                {
                    "status": "valid",
                    "json_path": ann_dir / "a.json",
                    "image_path": ann_dir / "frame_000.png",
                    "shape_count": 10,
                },
                {
                    "status": "valid",
                    "json_path": ann_dir / "b.json",
                    "image_path": ann_dir / "frame_001.png",
                    "shape_count": 2,
                },
            ]
        )
        widget.table.sortItems(3, QtCore.Qt.AscendingOrder)
        assert widget.table.item(0, 3).text() == "2"
        assert widget.table.item(1, 3).text() == "10"

        # Selection enables Open Selected button and emits fileOpenRequested.
        opened: list[str] = []
        widget.fileOpenRequested.connect(opened.append)
        widget.table.selectRow(0)
        assert widget.btn_open_selected.isEnabled() is True
        widget.btn_open_selected.click()
        assert len(opened) == 1
    finally:
        widget.close()


def test_analysis_studio_track_qc_and_ethogram_qc_upgrades(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del qapp

    # Tracking CSV with gap, duplicate, and velocity jump across >10 frames
    track_csv = tmp_path / "study_tracking.csv"
    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(15):
        if f in (3, 4):
            continue  # 2-frame gap for mouse_1
        cx = 20.0 + f * 2.0 if f != 10 else 250.0
        rows.append(f"{f},mouse_1,{cx - 5},10,{cx + 5},20,{cx},15,0.95")
        if f == 12:
            # Duplicate mouse_1 on frame 12
            rows.append(f"{f},mouse_1,{cx - 4},10,{cx + 6},20,{cx + 1},15,0.60")
    track_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Events CSV with an undeclared behavior (checked via owner project_schema) + missing timestamp
    ev_csv = tmp_path / "study_events.csv"
    with ev_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Recording time", "Subject", "Behavior", "Event"])
        w.writerow(["1.0", "mouse_1", "walking", "start"])
        w.writerow(["3.0", "mouse_1", "walking", "stop"])
        w.writerow(["2.0", "mouse_1", "mystery_behavior", "start"])
        w.writerow(["2.5", "mouse_1", "mystery_behavior", "stop"])
        w.writerow(["", "mouse_1", "walking", "start"])  # missing timestamp -> line 6

    schema = ProjectSchema(
        subjects=[SubjectDefinition(id="mouse_1", name="mouse_1")],
        behaviors=[BehaviorDefinition(code="walking", name="Walking", is_state=True)],
    )
    owner = SimpleNamespace(
        video_file=None,
        video_results_folder=None,
        annotation_dir=None,
        project_schema=schema,
    )

    dlg = AnalysisStudioDialog(
        owner_window=owner, initial_source=track_csv, initial_tab="track_qc"
    )
    jumped: list[int] = []
    queued: list[tuple] = []
    gov_dirs: list[str] = []
    dlg.jumpToFrameRequested.connect(jumped.append)
    dlg.queueFramesRequested.connect(lambda idxs, vp, rs: queued.append((idxs, vp, rs)))
    dlg.openIdentityGovernorRequested.connect(gov_dirs.append)
    try:
        studio = dlg.studio
        studio.events_csv_edit.setText(str(ev_csv))
        studio.fps_spin.setValue(10.0)

        # Verify Track QC works even if summarize_tracking_gaps cannot import pandas!
        import annolid.postprocessing.tracking_reports as tr_mod

        def _raise_no_pandas(*_args, **_kwargs):
            raise ModuleNotFoundError("No module named 'pandas'")

        monkeypatch.setattr(tr_mod, "summarize_tracking_gaps", _raise_no_pandas)
        studio.run_track_qc_sync()

        # Verify fixed instance summary headers and values
        headers = [
            studio.tqc_instances_table.horizontalHeaderItem(i).text()
            for i in range(studio.tqc_instances_table.columnCount())
        ]
        assert headers == [
            "Instance",
            "Observed Frames",
            "Missing Frames",
            "Coverage %",
            "Duplicates",
            "Gaps",
            "Longest Gap (f)",
            "Median Speed (px/f)",
            "Max Speed (px/f)",
        ]
        assert studio.tqc_instances_table.rowCount() == 1
        assert studio.tqc_instances_table.item(0, 2).text() == "2"  # missing frames
        assert studio.tqc_instances_table.item(0, 4).text() == "1"  # duplicate frames
        assert studio.tqc_instances_table.item(0, 5).text() == "1"  # gap count
        assert studio.tqc_instances_table.item(0, 6).text() == "2"  # longest gap

        assert studio.tqc_gate_val.text() == "FAIL"
        assert studio.tqc_issues_table.rowCount() >= 3
        assert studio.tqc_review_table.rowCount() >= 1

        # Filter by severity = error narrows issues table
        err_idx = studio.tqc_severity_filter_combo.findData("error")
        studio.tqc_severity_filter_combo.setCurrentIndex(err_idx)
        assert studio.tqc_issues_table.rowCount() >= 1
        for r in range(studio.tqc_issues_table.rowCount()):
            assert studio.tqc_issues_table.item(r, 1).text() == "ERROR"

        # Reset filter, send to queue, export bundle, request Identity Governor
        studio.tqc_severity_filter_combo.setCurrentIndex(0)
        studio._send_track_qc_to_queue()
        assert len(queued) == 1 and len(queued[0][0]) >= 1

        out_bundle = studio._export_track_qc_bundle(tmp_path / "tqc_export")
        assert out_bundle is not None
        assert out_bundle["json"].is_file()
        assert out_bundle["issues_csv"].is_file()
        assert out_bundle["review_queue_csv"].is_file()

        studio._request_identity_governor()
        assert len(gov_dirs) == 1

        # Tab 4: Behavior & Ethogram QC uses owner project_schema & handles None timestamp
        studio.beh_strict_schema_cb.setChecked(True)
        studio.run_behavior_sync()
        codes = [
            studio.beh_qc_table.item(r, 2).text()
            for r in range(studio.beh_qc_table.rowCount())
        ]
        assert "unknown_behavior" in codes
        assert "missing_required_field" in codes

        # Missing-timestamp issue row shows "—" and does NOT emit jumpToFrameRequested(0)
        missing_row = codes.index("missing_required_field")
        assert studio.beh_qc_table.item(missing_row, 0).text() == "—"
        before_jumps = len(jumped)
        studio.beh_qc_table.cellDoubleClicked.emit(missing_row, 0)
        assert len(jumped) == before_jumps

        beh_export = studio._export_behavior_qc_report(tmp_path / "beh_qc_export")
        assert beh_export is not None
        assert beh_export["json"].is_file()
        assert beh_export["csv"].is_file()
    finally:
        dlg.deleteLater()


def test_pose_workbench_qc_sorting_navigation_and_context(qapp, tmp_path: Path) -> None:
    del qapp
    ann_dir = tmp_path / "pose_annos"
    ann_dir.mkdir()
    owner = SimpleNamespace(
        canvas=None,
        video_file=None,
        annotation_dir=str(ann_dir),
        current_frame_number=0,
    )
    wb = PoseWorkbenchWidget(owner_window=owner, initial_tab="qc")
    try:
        # apply_owner_context picks up annotation_dir when video_file is None
        assert Path(wb.qc_src_edit.text()).resolve() == ann_dir.resolve()

        # Threshold spinboxes flow into PoseLabelQCConfig and reset cleanly
        wb.qc_bone_mad_spin.setValue(6.5)
        wb.qc_chimera_ratio_spin.setValue(3.4)
        cfg = wb._build_qc_config()
        assert cfg.bone_mad_threshold == pytest.approx(6.5)
        assert cfg.chimera_bridge_ratio == pytest.approx(3.4)
        wb._reset_qc_defaults()
        assert wb._build_qc_config().bone_mad_threshold == pytest.approx(4.0)

        flags = (
            PoseLabelQCFlag(
                frame_index=100,
                instance_name="mouse_1",
                issue_type="lr_flip",
                issue_label="Left / right swapped",
                score=9.5,
                details="Ear pair flipped",
            ),
            PoseLabelQCFlag(
                frame_index=12,
                instance_name="mouse_2",
                issue_type="bone_outlier",
                issue_label="Stretched or collapsed bone",
                score=5.2,
                details="Tail stretched",
            ),
            PoseLabelQCFlag(
                frame_index=2,
                instance_name="mouse_1",
                issue_type="chimera",
                issue_label="Mixed animal parts (chimera)",
                score=7.1,
                details="Bridge spine",
            ),
        )
        report = PoseLabelQCReport(
            source=str(ann_dir),
            frames_scanned=120,
            instances_scanned=200,
            skipped_predicted_instances=0,
            occluded_keypoints_excluded=0,
            keypoints=("nose", "left_ear", "right_ear"),
            edges=(),
            symmetry_pairs=(),
            ordered_chains=(),
            flags=flags,
            issue_counts={"lr_flip": 1, "bone_outlier": 1, "chimera": 1},
        )
        wb._populate_qc_result(report)

        # Sort ascending by Frame column -> numerical order 2, 12, 100
        wb.qc_table.sortItems(1, QtCore.Qt.AscendingOrder)
        assert [wb.qc_table.item(r, 1).text() for r in range(3)] == ["2", "12", "100"]

        # Double-clicking row 0 after sorting MUST jump to frame 2 (not unsorted index 0 = 100!)
        jumped: list[int] = []
        wb.jumpToFrameRequested.connect(jumped.append)
        wb._on_qc_table_double_clicked(0, 1)
        assert jumped == [2]
        assert wb.qc_reviewed_label.text() == "1 / 3 reviewed"

        # Next Unreviewed advances to frame 12
        wb._jump_next_unreviewed_qc()
        assert jumped[-1] == 12
        assert wb.qc_reviewed_label.text() == "2 / 3 reviewed"

        # Search filters down to matching row
        wb.qc_search_edit.setText("flipped")
        assert wb.qc_table.rowCount() == 1
        assert wb.qc_table.item(0, 1).text() == "100"

        # Clear search + Mark visible + Clear reviewed
        wb.qc_search_edit.clear()
        wb._mark_visible_qc_reviewed()
        assert wb.qc_reviewed_label.text() == "3 / 3 reviewed"
        wb._clear_qc_reviewed()
        assert wb.qc_reviewed_label.text() == "0 / 3 reviewed"
    finally:
        wb.close()


def test_quality_control_dialog_and_workflow_action_sync(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del qapp
    vid_path = _write_test_video(tmp_path / "trial.mp4", n_frames=3)
    csv_path = tmp_path / "trial_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "x1": 5.0,
                "y1": 5.0,
                "x2": 25.0,
                "y2": 25.0,
                "cx": 15.0,
                "cy": 15.0,
                "instance_name": "mouse_1",
                "class_score": 0.9,
                "segmentation": np.nan,
                "tracking_id": 0,
            }
            for f in range(3)
        ]
    ).to_csv(csv_path, index=False)

    # 1. Validation blocks empty accept
    empty_dlg = QualityControlDialog()
    try:
        empty_dlg.accept()
        assert empty_dlg.result() == QtWidgets.QDialog.Rejected
        assert empty_dlg.validation_label.isHidden() is False
    finally:
        empty_dlg.deleteLater()

    # 2. Auto-discovers companion *_tracking.csv when initial_video_file is provided
    prefilled = QualityControlDialog(initial_video_file=vid_path)
    try:
        assert Path(prefilled.video_file) == vid_path
        assert Path(prefilled.tracking_results) == csv_path
        assert prefilled.validate_inputs() is None
        assert prefilled.slider.tickInterval() >= 50
    finally:
        prefilled.deleteLater()

    # 3. WorkflowActionsMixin.quality_control(async_export=False) exports & imports output dir
    imported_dirs: list[str] = []

    class _Host(WorkflowActionsMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(vid_path)
            self._pred_res_folder_suffix = "_pred_res"

        def importDirImages(self, dirpath: str) -> None:
            imported_dirs.append(dirpath)

    host = _Host()

    class _StubDialog(QualityControlDialog):
        def exec_(self) -> int:  # noqa: N802
            self.skip_num_frames = 1
            return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(
        "annolid.gui.widgets.quality_control_dialog.QualityControlDialog",
        _StubDialog,
    )
    try:
        ok = host.quality_control(async_export=False)
        assert ok is True
        assert len(imported_dirs) == 1
        assert len(list(Path(imported_dirs[0]).glob("*.json"))) == 3
    finally:
        host.close()


def test_tracking_stats_dashboard_numeric_sort_and_shutdown(
    qapp, tmp_path: Path
) -> None:
    del qapp
    stats_file = tmp_path / "vid1_tracking_stats.json"
    stats_file.write_text(
        json.dumps(
            {
                "video_name": "vid1.mp4",
                "summary": {"manual_frames": 2},
                "bad_shape_events": [
                    {"frame": 42, "label": "m1", "reason": "jump", "resolved": False},
                    {"frame": 5, "label": "m1", "reason": "area", "resolved": False},
                ],
                "prediction_segments": [],
            }
        ),
        encoding="utf-8",
    )
    dlg = TrackingStatsDashboardDialog(initial_root_dir=tmp_path)
    try:
        dlg.dashboard.run_analysis()
        tbl = dlg.dashboard.bad_shape_table
        headers = [tbl.horizontalHeaderItem(c).text() for c in range(tbl.columnCount())]
        frame_col = headers.index("frame")
        tbl.sortItems(frame_col, QtCore.Qt.AscendingOrder)
        assert tbl.item(0, frame_col).text() == "5"
        assert tbl.item(1, frame_col).text() == "42"
        dlg.close()
    finally:
        dlg.deleteLater()
