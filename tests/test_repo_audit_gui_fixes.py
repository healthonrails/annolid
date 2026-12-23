"""Headless Qt regression tests for Workstream 5 GUI, mixin, controller, and tiled viewport fixes."""

from __future__ import annotations

import builtins
import csv
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.app import AnnolidWindow
from annolid.gui.behavior_controller import BehaviorController
from annolid.gui.controllers.tracking import TrackingController
from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
from annolid.gui.mixins.shape_editing_mixin import ShapeEditingMixin
from annolid.gui.shape import Shape
from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog
from annolid.gui.widgets.canvas import Canvas
from annolid.gui.widgets.place_preference_dialog import (
    TrackingAnalyzerDialog,
    _execute_zone_export_job,
)
from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchDialog
from annolid.gui.widgets.segment_editor import SegmentEditorDialog
from annolid.gui.widgets.tiled_image_view import TiledImageView
from annolid.gui.widgets.tiled_overlay_geometry import TileKey, select_pyramid_level
from annolid.gui.widgets.timeline_panel import (
    TimelineEvent,
    TimelineEventContext,
    TimelinePanel,
)
from annolid.gui.widgets.zone_manager_utils import write_zone_json
from annolid.gui.widgets.zone_panel import ZonePanelWidget
from annolid.postprocessing.spatial_calibration import PlanarCalibration
from annolid.postprocessing.zone_schema import build_zone_shape


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_png_bytes(width: int = 16, height: int = 12) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(40, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


def _wait_for_condition(predicate, *, timeout_s: float = 10.0) -> None:
    app = _ensure_qapp()
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(5):
        app.processEvents()


# ---------------------------------------------------------------------------
# 1. LabelFile save state population & POSIX backslash path normalization
# ---------------------------------------------------------------------------


def test_label_file_save_populates_instance_state_and_keeps_raw_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_png = _make_png_bytes(20, 14)
    out_json = tmp_path / "frame_0001.json"
    shapes = [
        {
            "label": "mouse_1",
            "points": [[1.0, 2.0], [10.0, 12.0]],
            "shape_type": "rectangle",
            "flags": {},
        }
    ]
    flags = {"grooming": True, "rearing": False}
    other_data = {"custom_meta": {"trial": 3}}

    lf = LabelFile()
    lf.save(
        filename=str(out_json),
        shapes=shapes,
        imagePath="frame_0001.png",
        imageHeight=14,
        imageWidth=20,
        imageData=raw_png,
        otherData=other_data,
        flags=flags,
        caption="mouse grooming near wall",
    )

    assert lf.filename == str(out_json)
    assert lf.shapes == shapes
    assert lf.flags == flags
    assert lf.otherData == other_data
    assert lf.imagePath == "frame_0001.png"
    assert lf.imageHeight == 14
    assert lf.imageWidth == 20
    assert lf.caption == "mouse grooming near wall"
    assert lf.get_caption() == "mouse grooming near wall"
    assert isinstance(lf.imageData, bytes)
    assert lf.imageData == raw_png

    # Mutating caller inputs must not mutate LabelFile internal state.
    flags["grooming"] = False
    other_data["custom_meta"] = None
    assert lf.flags["grooming"] is True
    assert lf.otherData["custom_meta"] == {"trial": 3}

    # Saving again without re-embedding imageData preserves existing raw bytes.
    lf.save(
        filename=str(out_json),
        shapes=shapes,
        imagePath="frame_0001.png",
        imageHeight=14,
        imageWidth=20,
        imageData=None,
        otherData=lf.otherData,
        flags=lf.flags,
        caption=lf.get_caption(),
    )
    assert lf.flags == {"grooming": True, "rearing": False}
    assert lf.get_caption() == "mouse grooming near wall"
    assert lf.imageData == raw_png

    # Failed atomic write must not overwrite existing instance fields.
    def _boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("annolid.gui.label_file.atomic_write_json", _boom)
    with pytest.raises(LabelFileError):
        lf.save(
            filename=str(tmp_path / "failed.json"),
            shapes=[],
            imagePath="other.png",
            imageHeight=1,
            imageWidth=1,
            flags={"other": True},
            caption="should not stick",
        )
    assert lf.filename == str(out_json)
    assert lf.caption == "mouse grooming near wall"
    assert lf.flags == {"grooming": True, "rearing": False}


def test_label_file_load_resolves_windows_backslash_image_path(tmp_path: Path) -> None:
    sub_dir = tmp_path / "nested" / "frames"
    sub_dir.mkdir(parents=True)
    img_path = sub_dir / "frame_01.png"
    img_path.write_bytes(_make_png_bytes(18, 10))

    label_path = tmp_path / "frame_01.json"
    label_path.write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "flags": {"active": True},
                "shapes": [],
                "imagePath": "nested\\frames\\frame_01.png",
                "imageData": None,
                "imageHeight": 10,
                "imageWidth": 18,
            }
        ),
        encoding="utf-8",
    )

    lf = LabelFile(str(label_path), is_video_frame=False)
    assert isinstance(lf.imageData, bytes)
    assert lf.imageWidth == 18
    assert lf.imageHeight == 10


# ---------------------------------------------------------------------------
# 2. CanvasInteractionMixin._reshapeSharedBoundaryBy
# ---------------------------------------------------------------------------


def test_canvas_reshape_shared_boundary_moves_both_adjoining_polygons() -> None:
    _ensure_qapp()
    canvas = Canvas()
    try:
        canvas._allow_shared_polygon_topology = True
        poly_a = Shape(label="region_a", shape_type="polygon")
        for x, y in ((0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)):
            poly_a.addPoint(QtCore.QPointF(x, y))
        poly_a.close()

        poly_b = Shape(label="region_b", shape_type="polygon")
        for x, y in ((50.0, 0.0), (100.0, 0.0), (100.0, 50.0), (50.0, 50.0)):
            poly_b.addPoint(QtCore.QPointF(x, y))
        poly_b.close()

        poly_b.share_vertex_with(0, poly_a, 1)
        poly_b.share_vertex_with(3, poly_a, 2)
        canvas.loadShapes([poly_a, poly_b], replace=True)
        canvas._shared_finalize_topology_edit()

        shared_idx = next(
            idx
            for idx, edge_id in enumerate(poly_a.shared_edge_ids)
            if edge_id
            and len(canvas._shared_topology_registry.edge_occurrences(edge_id)) >= 2
        )
        canvas._shared_boundary_shape = poly_a
        canvas._shared_boundary_edge_index = shared_idx

        moved = canvas._reshapeSharedBoundaryBy(QtCore.QPointF(10.0, 0.0))
        assert moved is True
        a_xs = sorted(round(pt.x(), 2) for pt in poly_a.points)
        b_xs = sorted(round(pt.x(), 2) for pt in poly_b.points)
        assert a_xs == [0.0, 0.0, 60.0, 60.0]
        assert b_xs == [60.0, 60.0, 100.0, 100.0]
    finally:
        canvas.deleteLater()


# ---------------------------------------------------------------------------
# 3. TimelinePanel subject preservation & shortcut scoping
# ---------------------------------------------------------------------------


def test_timeline_panel_event_edit_preserves_subject_and_old_subject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    ctrl = BehaviorController(lambda _label: (80, 120, 200))
    ctrl.create_interval(
        behavior="groom", start_frame=10, end_frame=20, subject="mouse_1"
    )
    ctrl.create_interval(
        behavior="groom", start_frame=10, end_frame=20, subject="mouse_2"
    )

    panel = TimelinePanel()
    try:
        panel.set_behavior_controller(ctrl)
        evt = TimelineEvent(
            track_id="groom::mouse_1",
            start_frame=10,
            end_frame=20,
            label="groom",
            behavior="groom",
            subject="mouse_1",
            kind="behavior",
        )
        ctx = TimelineEventContext(event=evt, original_start=10, original_end=20)
        panel._handle_event_edit("update", ctx, 15, 28)

        assert ctrl.timeline.get_behavior_ranges("groom", subject="mouse_1") == [
            (15, 28)
        ]
        assert ctrl.timeline.get_behavior_ranges("groom", subject="mouse_2") == [
            (10, 20)
        ]
    finally:
        panel.deleteLater()


def test_timeline_panel_digit_shortcuts_do_not_hijack_editable_combo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _ensure_qapp()
    panel = TimelinePanel()
    try:
        panel.set_behavior_catalog(provider=lambda: ["attack", "groom", "sniff"])
        panel.show()
        app.processEvents()

        # Shortcuts must be parented to _view / _track_list, never TimelinePanel itself.
        assert panel._behavior_shortcuts
        assert all(
            sc.parent() in (panel._view, panel._track_list)
            for sc in panel._behavior_shortcuts
        )
        assert all(
            sc.context() == QtCore.Qt.WidgetWithChildrenShortcut
            for sc in panel._behavior_shortcuts
        )

        # Focused editable combo lineEdit ignores shortcut activation and preserves text.
        line_edit = panel._behavior_combo.lineEdit()
        assert line_edit is not None
        panel._behavior_combo.setCurrentIndex(0)
        line_edit.setFocus()
        app.processEvents()
        monkeypatch.setattr(
            QtWidgets.QApplication, "focusWidget", staticmethod(lambda: line_edit)
        )
        panel._on_behavior_shortcut_activated(3)
        assert panel._behavior_combo.currentIndex() == 0

        # Focused graphics view allows shortcut activation to switch behavior.
        monkeypatch.setattr(
            QtWidgets.QApplication, "focusWidget", staticmethod(lambda: panel._view)
        )
        panel._on_behavior_shortcut_activated(3)
        assert panel._behavior_combo.currentText() == "sniff"
    finally:
        panel.close()
        panel.deleteLater()


# ---------------------------------------------------------------------------
# 4. Place Preference / Zone Analysis Studio fixes
# ---------------------------------------------------------------------------


def test_contested_zones_error_handling_tracked_csv_and_async_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    video_p = tmp_path / "wst_trial.mp4"
    video_p.write_bytes(b"fake")
    tracked_csv = tmp_path / "wst_trial_tracked.csv"
    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(24):
        m1_x = 150.0 if f < 8 else 50.0
        m2_x = 50.0 if f < 12 else 150.0
        rows.append(f"{f},M1,{m1_x - 5},45,{m1_x + 5},55,{m1_x},50,0.95")
        rows.append(f"{f},M2,{m2_x - 5},45,{m2_x + 5},55,{m2_x},50,0.95")
    tracked_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    zone_json = tmp_path / "wst_trial_zones.json"
    write_zone_json(
        zone_json,
        shapes=[
            build_zone_shape(
                "warm_spot",
                [[0.0, 0.0], [100.0, 100.0]],
                shape_type="rectangle",
                zone_kind="interaction_zone",
            )
        ],
        image_path=str(video_p),
        image_width=200,
        image_height=200,
    )

    dlg = TrackingAnalyzerDialog(
        video_path=str(video_p), zone_path=str(zone_json), fps=30.0
    )
    try:
        # 1) Invalid FPS returns None with clear status instead of uncaught ValueError.
        dlg.fps_edit.setText("not-a-number")
        assert dlg.export_contested_zones_to_social_hierarchy() is None
        assert "failed" in dlg.status_label.text().lower()
        assert "fps" in dlg.status_label.text().lower()
        dlg.fps_edit.setText("30.0")

        # 2) Missing pandas returns None with clear status instead of ModuleNotFoundError.
        real_import = builtins.__import__

        def _deny_pandas(name, *args, **kwargs):
            if name == "pandas" or name.startswith("pandas."):
                raise ModuleNotFoundError("No module named 'pandas'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _deny_pandas)
        assert dlg.export_contested_zones_to_social_hierarchy() is None
        assert "pandas" in dlg.status_label.text().lower()
        monkeypatch.setattr(builtins, "__import__", real_import)

        # 3) Corrupt zone JSON returns None with clear status.
        bad_zone = tmp_path / "bad_zones.json"
        bad_zone.write_text("{not valid json", encoding="utf-8")
        dlg.zone_path_edit.setText(str(bad_zone))
        assert dlg.export_contested_zones_to_social_hierarchy() is None
        assert "failed" in dlg.status_label.text().lower()
        dlg.zone_path_edit.setText(str(zone_json))

        # 4) Matches *_tracked.csv (not only *_tracking.csv) synchronously.
        res = dlg.export_contested_zones_to_social_hierarchy(open_studio=False)
        assert res is not None
        assert Path(str(res["csv_path"])).is_file()
        assert len(res["displacements"]) >= 1
        assert res["displacements"][0].winner == "M1"
        assert res["displacements"][0].loser == "M2"

        # 5) UI button dispatches off the UI thread and cleanly finishes.
        dlg.contested_hierarchy_button.click()
        assert dlg._export_thread is not None
        assert dlg.entry_rule_combo.isEnabled() is False
        assert dlg.contested_hierarchy_button.isEnabled() is False
        assert dlg.calibrate_scale_button.isEnabled() is False
        _wait_for_condition(lambda: dlg._export_thread is None)
        assert dlg._export_thread is None
        assert dlg.entry_rule_combo.isEnabled() is True
        assert dlg.contested_hierarchy_button.isEnabled() is True
        assert dlg.calibrate_scale_button.isEnabled() is True
        assert "Contested Zone Occupancy" in dlg.report_preview_text.toPlainText()
    finally:
        dlg.deleteLater()


def test_execute_zone_export_job_autodiscovered_zone_and_pose_csv_status(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    video_p = tmp_path / "fpct_pose.mp4"
    video_p.write_bytes(b"fake")
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse_1", "cx": 55, "cy": 50},
            {"frame_number": 1, "instance_name": "mouse_1", "cx": 75, "cy": 50},
        ]
    ).to_csv(tmp_path / "fpct_pose_tracked.csv", index=False)

    zone_p = tmp_path / "fpct_pose_zones.json"
    write_zone_json(
        zone_p,
        shapes=[
            build_zone_shape(
                "left_chamber",
                [[50.0, 0.0], [150.0, 100.0]],
                shape_type="rectangle",
                zone_kind="chamber",
            )
        ],
        image_path=str(video_p),
        image_width=200,
        image_height=100,
    )

    pose_dir = tmp_path / "fpct_pose"
    pose_dir.mkdir()
    for frame_idx, hind_x in ((0, 35.0), (1, 58.0)):
        frame_payload = {
            "version": "5.0.1",
            "flags": {},
            "imagePath": f"fpct_pose_{frame_idx:09d}.png",
            "imageData": None,
            "imageHeight": 100,
            "imageWidth": 200,
            "shapes": [
                {
                    "label": "near_forepaw",
                    "points": [[68.0, 50.0]],
                    "shape_type": "point",
                    "group_id": 1,
                    "flags": {},
                    "other_data": {"instance_name": "mouse_1", "visibility": 2},
                },
                {
                    "label": "far_forepaw",
                    "points": [[68.0, 52.0]],
                    "shape_type": "point",
                    "group_id": 1,
                    "flags": {},
                    "other_data": {"instance_name": "mouse_1", "visibility": 2},
                },
                {
                    "label": "near_hindpaw",
                    "points": [[hind_x, 50.0]],
                    "shape_type": "point",
                    "group_id": 1,
                    "flags": {},
                    "other_data": {"instance_name": "mouse_1", "visibility": 2},
                },
                {
                    "label": "far_hindpaw",
                    "points": [[hind_x + 2.0, 52.0]],
                    "shape_type": "point",
                    "group_id": 1,
                    "flags": {},
                    "other_data": {"instance_name": "mouse_1", "visibility": 2},
                },
            ],
        }
        (pose_dir / f"fpct_pose_{frame_idx:09d}.json").write_text(
            json.dumps(frame_payload), encoding="utf-8"
        )

    # 1) Direct job execution with zone_path=None falls back to analyzer.zone_file.
    res = _execute_zone_export_job(
        {
            "video_path": str(video_p),
            "zone_path": None,
            "fps": 10.0,
            "assay_profile": "generic",
            "export_method_name": "save_zone_metrics_to_csv",
            "entry_rule": "all_paws_inside",
            "export_events_csv": False,
        }
    )
    primary_path, events_path, was_canceled = res
    assert was_canceled is False
    assert primary_path and Path(primary_path).is_file()
    assert events_path is None
    assert res.pose_csv_path and Path(res.pose_csv_path).is_file()
    assert "left_chamber" in Path(res.pose_csv_path).read_text(encoding="utf-8")

    # 2) Dialog sync export surfaces pose entries CSV in status banner.
    dlg = TrackingAnalyzerDialog(video_path=str(video_p), fps=10.0)
    try:
        dlg.zone_path_edit.setText("")  # Force auto-discovery via analyzer.zone_file
        paw_idx = dlg.entry_rule_combo.findData("all_paws_inside")
        dlg.entry_rule_combo.setCurrentIndex(paw_idx)
        out = dlg.export_zone_metrics_csv(show_error_dialog=False)
        assert out is not None
        assert "pose entries CSV" in dlg.status_label.text()
        assert "fpct_pose_pose_zone_entries.csv" in dlg.status_label.text()
    finally:
        dlg.deleteLater()


def test_spatial_calibration_propagation_from_zone_studio_and_analysis_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    cal = PlanarCalibration.from_px_per_cm(12.5)
    saved_cal_path = tmp_path / "cal.json"

    class _FakeCalDialog:
        def __init__(self, *args, **kwargs):
            _ = args, kwargs
            self.calibration = cal
            self.saved_path = saved_cal_path

        def exec(self) -> int:
            return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(
        "annolid.gui.widgets.spatial_calibration_dialog.SpatialCalibrationDialog",
        _FakeCalDialog,
    )

    refreshed: list[bool] = []

    class _Owner(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self._last_spatial_calibration = None
            self.zone_panel = SimpleNamespace(
                refresh_from_current_canvas=lambda: refreshed.append(True)
            )

    owner = _Owner()
    z_dlg = TrackingAnalyzerDialog(parent=owner)
    a_dlg = AnalysisStudioDialog(owner_window=owner)
    try:
        z_dlg._open_spatial_calibrator_from_zone_studio()
        assert owner._last_spatial_calibration is cal
        assert refreshed == [True]

        owner._last_spatial_calibration = None
        a_dlg.studio._open_spatial_calibrator()
        assert owner._last_spatial_calibration is cal
        assert a_dlg.studio.px_per_cm_spin.value() == pytest.approx(12.5)
        assert refreshed == [True, True]
    finally:
        z_dlg.deleteLater()
        a_dlg.deleteLater()
        owner.deleteLater()


# ---------------------------------------------------------------------------
# 5. Analysis Studio: social hierarchy tracking resolution & cohort post-hoc
# ---------------------------------------------------------------------------


def test_social_hierarchy_from_tracking_resolves_video_dir_and_errors(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    vid = tmp_path / "chase_clip.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(30):
        x1 = 10.0 + f * 4.0
        x2 = 28.0 + f * 4.0
        rows.append(f"{f},M1,{x1 - 5},45,{x1 + 5},55,{x1},50,0.95")
        rows.append(f"{f},M2,{x2 - 5},45,{x2 + 5},55,{x2},50,0.95")
    csv_body = "\n".join(rows) + "\n"

    dlg = AnalysisStudioDialog(initial_source=vid, initial_tab="social_hierarchy")
    try:
        studio = dlg.studio
        studio.hier_from_tracking_cb.setChecked(True)
        studio.fps_spin.setValue(30.0)

        # 1) Raw .mp4 with NO tracking CSV raises a clear ValueError instead of parsing binary .mp4.
        with pytest.raises(ValueError, match="No tracking CSV"):
            studio._prepare_social_hierarchy_job()

        # 2) Empty directory raises a clear ValueError.
        clip_dir = tmp_path / "chase_clip"
        clip_dir.mkdir()
        with pytest.raises(ValueError, match="No tracking CSV"):
            studio._prepare_social_hierarchy_job()

        # 3) Tracking CSV inside clip directory is discovered automatically.
        nested_csv = clip_dir / "chase_clip_tracked.csv"
        nested_csv.write_text(csv_body, encoding="utf-8")
        res_dir = studio.run_social_hierarchy_sync()
        assert res_dir["hierarchy"] is not None

        # 4) Sibling *_tracked.csv is resolved when source_edit points to video.
        nested_csv.unlink()
        sibling_csv = tmp_path / "chase_clip_tracked.csv"
        sibling_csv.write_text(csv_body, encoding="utf-8")
        res_sib = studio.run_social_hierarchy_sync()
        assert res_sib["hierarchy"] is not None
    finally:
        dlg.deleteLater()


def test_analysis_studio_cohort_posthoc_init_combo_refresh_and_exports(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    recs = []
    for grp, durs in (
        ("ctrl", [1.5, 2.0, 1.8]),
        ("low", [5.0, 5.5, 5.2]),
        ("high", [10.0, 10.6, 10.3]),
    ):
        for idx, dur in enumerate(durs):
            ev_p = tmp_path / f"{grp}_{idx}.csv"
            with ev_p.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Recording time", "Subject", "Behavior", "Event"])
                writer.writerow(["1.00", "m1", "push", "start"])
                writer.writerow([f"{1.0 + dur:.2f}", "m1", "push", "stop"])
            recs.append(
                {
                    "recording_id": f"{grp}_{idx}",
                    "events_csv": str(ev_p),
                    "group": grp,
                }
            )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"recordings": recs}), encoding="utf-8")

    dlg = AnalysisStudioDialog(initial_tab="cohort")
    try:
        studio = dlg.studio
        assert studio._last_cohort_posthoc == []

        studio.cohort_manifest_edit.setText(str(manifest))
        studio.run_cohort_sync()
        assert studio.cohort_posthoc_table.rowCount() == 6
        assert len(studio._last_cohort_posthoc) == 6

        # Changing combo dynamically refreshes post-hoc table & cached list.
        tukey_idx = studio.cohort_posthoc_combo.findData("tukey")
        studio.cohort_posthoc_combo.setCurrentIndex(tukey_idx)
        assert studio.cohort_posthoc_table.rowCount() == 3
        assert len(studio._last_cohort_posthoc) == 3
        assert all(r["method"] == "Tukey-Kramer" for r in studio._last_cohort_posthoc)

        off_idx = studio.cohort_posthoc_combo.findData("none")
        studio.cohort_posthoc_combo.setCurrentIndex(off_idx)
        assert studio.cohort_posthoc_table.rowCount() == 0
        assert studio._last_cohort_posthoc == []

        dunn_idx = studio.cohort_posthoc_combo.findData("dunn")
        studio.cohort_posthoc_combo.setCurrentIndex(dunn_idx)
        assert studio.cohort_posthoc_table.rowCount() == 3
        assert all(r["method"] == "Dunn-Holm" for r in studio._last_cohort_posthoc)

        # 1) Comparisons CSV export also emits companion *_posthoc.csv.
        cmp_csv = tmp_path / "cohort_cmp.csv"
        assert studio._export_cohort_comparisons_csv(cmp_csv) == cmp_csv
        posthoc_csv = tmp_path / "cohort_cmp_posthoc.csv"
        assert posthoc_csv.is_file()
        posthoc_text = posthoc_csv.read_text(encoding="utf-8")
        assert "Dunn-Holm" in posthoc_text
        assert "Tukey-Kramer" not in posthoc_text

        # 2) Report bundle includes selected post-hoc in HTML, Markdown, Excel, and CSV.
        bundle_dir = tmp_path / "cohort_bundle"
        artifacts = studio._export_cohort_report_bundle(bundle_dir)
        assert artifacts is not None
        assert "posthoc_csv" in artifacts and artifacts["posthoc_csv"].is_file()
        md_text = artifacts["markdown"].read_text(encoding="utf-8")
        assert "Pairwise Post-Hoc Comparisons" in md_text
        posthoc_section = md_text.lower().split("pairwise post-hoc comparisons")[1]
        assert "dunn_holm" in posthoc_section
        assert "tukey_kramer" not in posthoc_section

        # 3) Excel workbook export reflects selected post-hoc rows (Dunn only).
        xlsx_path = tmp_path / "cohort_out.xlsx"
        assert studio._export_cohort_xlsx_workbook(xlsx_path) == xlsx_path
        with zipfile.ZipFile(xlsx_path, "r") as zf:
            wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
            assert "Post-Hoc Comparisons" in wb_xml
            all_sheets = "\n".join(
                zf.read(name).decode("utf-8")
                for name in zf.namelist()
                if name.startswith("xl/worksheets/sheet")
            )
            assert "dunn" in all_sheets.lower()
            assert "tukey_kramer" not in all_sheets.lower()
    finally:
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 6. ZonePanelShapesMixin.toggle_all_zones_visibility sync
# ---------------------------------------------------------------------------


def test_toggle_all_zones_visibility_syncs_canvas_labellist_and_selection() -> None:
    _ensure_qapp()

    class _LabelItem(QtWidgets.QListWidgetItem):
        def __init__(self, shape: Shape) -> None:
            super().__init__(shape.label)
            self._shape = shape
            self.setFlags(self.flags() | QtCore.Qt.ItemIsUserCheckable)
            self.setCheckState(QtCore.Qt.Checked)

        def shape(self) -> Shape:
            return self._shape

    class _LabelList(QtWidgets.QListWidget):
        VISIBILITY_STATE_ROLE = QtCore.Qt.UserRole + 7

        def findItemByShape(self, shape: Shape):
            for i in range(self.count()):
                item = self.item(i)
                if item.shape() is shape:
                    return item
            return None

    class _OwnerWindow(QtWidgets.QWidget, ShapeEditingMixin):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = Canvas()
            self.labelList = _LabelList(self)
            self.video_file = None
            self.filename = ""
            self._display_zones_on_all_frames = True

        def _label_list_item_for_shape(self, shape: Shape):
            return self.labelList.findItemByShape(shape)

    owner = _OwnerWindow()
    zone = Shape(
        label="left_chamber",
        shape_type="rectangle",
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    zone.addPoint(QtCore.QPointF(0.0, 0.0))
    zone.addPoint(QtCore.QPointF(40.0, 40.0))
    animal = Shape(label="mouse_1", shape_type="rectangle", flags={})
    animal.addPoint(QtCore.QPointF(50.0, 50.0))
    animal.addPoint(QtCore.QPointF(70.0, 70.0))

    owner.canvas.loadShapes([zone, animal], replace=True)
    zone_item = _LabelItem(zone)
    animal_item = _LabelItem(animal)
    owner.labelList.addItem(zone_item)
    owner.labelList.addItem(animal_item)
    owner.canvas.selectShapes([zone, animal])

    panel = ZonePanelWidget(owner)
    panel._selected_shape = zone
    try:
        assert panel.toggle_all_zones_visibility() is False
        assert zone.visible is False
        assert owner.canvas.visible[id(zone)] is False
        assert zone_item.checkState() == QtCore.Qt.Unchecked
        assert zone not in owner.canvas.selectedShapes
        assert animal in owner.canvas.selectedShapes
        assert panel._selected_shape is None
        assert animal.visible is True
        assert animal_item.checkState() == QtCore.Qt.Checked

        # Toggling back restores Canvas.visible and labelList checkbox.
        assert panel.toggle_all_zones_visibility() is True
        assert zone.visible is True
        assert owner.canvas.visible[id(zone)] is True
        assert zone_item.checkState() == QtCore.Qt.Checked

        # Fallback path without owner._sync_shape_visibility_without_signal.
        owner.canvas.selectShapes([zone])
        panel._owner_window = SimpleNamespace(canvas=owner.canvas)
        panel.setParent(None)
        assert panel.toggle_all_zones_visibility() is False
        assert owner.canvas.visible[id(zone)] is False
        assert zone not in owner.canvas.selectedShapes
    finally:
        panel.deleteLater()
        owner.canvas.deleteLater()
        owner.deleteLater()


# ---------------------------------------------------------------------------
# 7. Unwired AnnolidWindow methods & properties
# ---------------------------------------------------------------------------


def test_unwired_annolid_window_methods_and_properties() -> None:
    _ensure_qapp()

    # 7a) ProjectWorkflowMixin._dispatch_workflow_step("collect") -> openDir()
    called_open_dir: list[bool] = []

    class _ProjHost(ProjectWorkflowMixin):
        project_controller = None

        def openDir(self) -> None:
            called_open_dir.append(True)

    _ProjHost()._dispatch_workflow_step("collect")
    assert called_open_dir == [True]

    # 7b) MediaWorkflowMixin.open_research_paper_dock() -> ensure_pdf_manager()
    events: list[str] = []

    class _FakePdfManager:
        def ensure_pdf_reader_dock(self) -> None:
            events.append("reader_dock")

        def ensure_pdf_controls_dock(self) -> None:
            events.append("controls_dock")

        def pdf_widget(self):
            return object()

    class _MediaHost(MediaWorkflowMixin):
        pdf_manager = None

        def ensure_pdf_manager(self):
            events.append("ensure_pdf_manager")
            self.pdf_manager = _FakePdfManager()
            return self.pdf_manager

        def _set_active_view(self, mode: str) -> None:
            events.append(f"view:{mode}")

        def open_ai_chat_dock(self) -> None:
            events.append("ai_chat_fallback")

    _MediaHost().open_research_paper_dock()
    assert events == ["ensure_pdf_manager", "reader_dock", "controls_dock", "view:pdf"]

    # 7c) PoseWorkbenchDialog reads owner.frame_number (not nonexistent current_frame_number)
    owner = SimpleNamespace(frame_number=77, pose_schema_path=None)
    pw_dlg = PoseWorkbenchDialog(owner_window=owner)
    try:
        assert pw_dlg.workbench.swap_start_spin.value() == 77
    finally:
        pw_dlg.deleteLater()

    # 7d) AnnolidWindow.pose_schema_path property getter & setter
    assert isinstance(AnnolidWindow.pose_schema_path, property)
    stub_win = SimpleNamespace(_pose_schema_path=None)
    assert AnnolidWindow.pose_schema_path.fget(stub_win) is None
    AnnolidWindow.pose_schema_path.fset(stub_win, Path("/tmp/schema.json"))
    assert stub_win._pose_schema_path == "/tmp/schema.json"
    assert AnnolidWindow.pose_schema_path.fget(stub_win) == "/tmp/schema.json"
    AnnolidWindow.pose_schema_path.fset(stub_win, None)
    assert stub_win._pose_schema_path is None


# ---------------------------------------------------------------------------
# 8. SegmentEditorDialog layout, worker signal disconnect, invalid context
# ---------------------------------------------------------------------------


def test_segment_editor_status_label_worker_disconnect_and_invalid_context(
    tmp_path: Path,
) -> None:
    _ensure_qapp()

    # Invalid context must not crash on construction, live updates, or lifecycle hooks.
    invalid_dlg = SegmentEditorDialog(
        active_video_path=tmp_path / "empty.mp4",
        active_video_fps=0.0,
        active_video_total_frames=0,
        current_annolid_frame=0,
    )
    try:
        assert invalid_dlg.get_defined_segments() == []
        invalid_dlg.update_live_annolid_frame_info(12)
        invalid_dlg.done(0)
        invalid_dlg.closeEvent(QtGui.QCloseEvent())
    finally:
        invalid_dlg.deleteLater()

    # Valid context: internal_status_label is placed in layout & worker signals disconnect on done/close.
    valid_dlg = SegmentEditorDialog(
        active_video_path=tmp_path / "valid.mp4",
        active_video_fps=30.0,
        active_video_total_frames=300,
        current_annolid_frame=5,
    )
    try:
        layout = valid_dlg.layout()
        assert layout is not None
        assert layout.indexOf(valid_dlg.internal_status_label) >= 0

        class _FakeWorker(QtCore.QObject):
            finished = QtCore.Signal(str)
            error = QtCore.Signal(str)

        worker = _FakeWorker()
        valid_dlg._active_worker = worker  # type: ignore[assignment]
        worker.finished.connect(valid_dlg._on_dialog_worker_finished)
        worker.error.connect(valid_dlg._on_dialog_worker_error)

        valid_dlg.internal_status_label.setText("initial")
        valid_dlg.done(QtWidgets.QDialog.Rejected)
        assert valid_dlg._active_worker is None
        worker.finished.emit("late finish")
        worker.error.emit("late error")
        assert valid_dlg.internal_status_label.text() == "initial"
    finally:
        valid_dlg.deleteLater()


# ---------------------------------------------------------------------------
# 9. TrackingController._handle_track_all_video_started path matching
# ---------------------------------------------------------------------------


def test_track_all_video_started_matches_symlink_and_path_types(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    real_dir = tmp_path / "real_videos"
    real_dir.mkdir()
    video_real = real_dir / "session.mp4"
    video_real.write_bytes(b"mp4")
    results_real = real_dir / "session"
    results_real.mkdir()

    alias_dir = tmp_path / "alias_videos"
    alias_dir.symlink_to(real_dir, target_is_directory=True)
    video_alias = str(alias_dir / "session.mp4")
    results_alias = str(alias_dir / "session")

    watched: list[str] = []
    progress_inits: list[str] = []

    class _FakeWindow(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self.video_file: str | None = None
            self.video_results_folder: Path | None = None
            self.progress_bar = object()

        def closeFile(self, **_kwargs) -> None:
            self.video_file = None
            self.video_results_folder = None

        def openVideo(self, **_kwargs) -> None:
            # Simulate resolving to canonical path while worker emits alias path.
            self.video_file = str(video_real.resolve())
            self.video_results_folder = results_real.resolve()

        def _setup_prediction_folder_watcher(self, folder: str) -> None:
            watched.append(folder)

        def _initialize_progress_bar(self, owner: str = "") -> None:
            progress_inits.append(owner)

    win = _FakeWindow()
    controller = TrackingController(win)  # type: ignore[arg-type]
    controller._handle_track_all_video_started(video_alias, results_alias)

    assert watched == [results_alias]
    assert progress_inits == ["prediction"]


# ---------------------------------------------------------------------------
# 10. Tiled pyramid level selection & 16-bit global display range
# ---------------------------------------------------------------------------


def test_select_pyramid_level_with_non_power_of_two_downsamples() -> None:
    # Backward-compatible power-of-2 fallback when level_downsamples is omitted.
    assert select_pyramid_level(level_count=4, effective_scale=1.0) == 0
    assert select_pyramid_level(level_count=4, effective_scale=0.12) == 3

    # Non-power-of-2 pyramid [1.0, 4.0, 16.0]: pick coarsest level <= 1 / scale.
    downsamples = [1.0, 4.0, 16.0]
    assert (
        select_pyramid_level(
            level_count=3, effective_scale=1.0, level_downsamples=downsamples
        )
        == 0
    )
    assert (
        select_pyramid_level(
            level_count=3, effective_scale=0.5, level_downsamples=downsamples
        )
        == 0
    )
    assert (
        select_pyramid_level(
            level_count=3, effective_scale=0.25, level_downsamples=downsamples
        )
        == 1
    )
    assert (
        select_pyramid_level(
            level_count=3, effective_scale=0.1, level_downsamples=downsamples
        )
        == 1
    )
    assert (
        select_pyramid_level(
            level_count=3, effective_scale=0.0625, level_downsamples=downsamples
        )
        == 2
    )


def test_tiled_viewport_non_power_of_two_levels_and_16bit_global_display_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()

    class _Fake16BitNonPow2Backend:
        name = "fake_16bit"

        def __init__(self, *, thumbnail_uint8: bool = False) -> None:
            self._page = 0
            self._thumbnail_uint8 = thumbnail_uint8
            self.thumb_calls = 0
            self._level_shapes = [(4096, 4096), (1024, 1024), (256, 256)]

        def get_level_count(self) -> int:
            return len(self._level_shapes)

        def get_level_shape(self, level: int) -> tuple[int, int]:
            return self._level_shapes[int(level)]

        def get_page_count(self) -> int:
            return 2

        def get_current_page(self) -> int:
            return self._page

        def set_page(self, page: int) -> None:
            self._page = int(page)

        def _synthetic_plane(self, w: int, h: int) -> np.ndarray:
            arr = np.empty((h, w), dtype=np.uint16)
            mid = w // 2
            if self._page == 0:
                arr[:, :mid] = 1000
                arr[:, mid:] = 20000
                arr[0, 0] = 900
                arr[-1, -1] = 21000
            else:
                arr[:, :mid] = 5000
                arr[:, mid:] = 50000
                arr[0, 0] = 4500
                arr[-1, -1] = 52000
            return arr

        def get_thumbnail(self, max_size: int = 2048) -> np.ndarray:
            _ = max_size
            self.thumb_calls += 1
            plane = self._synthetic_plane(128, 128)
            if self._thumbnail_uint8:
                return (plane.astype(np.float32) / 256.0).astype(np.uint8)
            return plane

        def read_region(
            self, x: int, y: int, width: int, height: int, level: int = 0
        ) -> np.ndarray:
            lvl_w, lvl_h = self.get_level_shape(level)
            x0 = max(0, int(x))
            y0 = max(0, int(y))
            rw = max(1, min(lvl_w - x0, int(width)))
            rh = max(1, min(lvl_h - y0, int(height)))
            # Build exact slice so left half is dark, right half is bright.
            plane = np.empty((rh, rw), dtype=np.uint16)
            mid = lvl_w // 2
            for col in range(rw):
                gx = x0 + col
                if self._page == 0:
                    plane[:, col] = 1000 if gx < mid else 20000
                else:
                    plane[:, col] = 5000 if gx < mid else 50000
            # Give each tile slight internal variation so per-tile min/max would stretch to 0..255!
            plane[0, 0] = int(plane[0, 0]) - 50
            plane[-1, -1] = int(plane[-1, -1]) + 50
            return plane

    backend = _Fake16BitNonPow2Backend(thumbnail_uint8=False)
    view = TiledImageView(tile_size=256)
    view.resize(512, 512)
    try:
        view.set_backend(backend)

        # 1) Non-power-of-2 pyramid level selection passes real per-level downsamples [1, 4, 16].
        view.set_zoom_percent(50)
        assert view._select_level() == 0
        view.set_zoom_percent(25)
        assert view._select_level() == 1
        view.set_zoom_percent(6)
        assert view._select_level() == 2

        # 2) Global display range prevents per-tile checkerboard contrast on 16-bit tiles.
        left_tile = view._load_raster_tile(TileKey(level=2, tx=0, ty=0))
        # Read a pure-left and pure-right tile at level 1 (1024x1024 -> 4x4 tiles of 256).
        dark_tile = view._load_raster_tile(TileKey(level=1, tx=0, ty=0))
        bright_tile = view._load_raster_tile(TileKey(level=1, tx=2, ty=0))
        assert not left_tile.isNull()
        dark_px = QtGui.QColor(dark_tile.pixel(128, 128)).red()
        bright_px = QtGui.QColor(bright_tile.pixel(128, 128)).red()
        assert dark_px < 30
        assert bright_px > 220

        # Cached display range avoids recomputing thumbnail per tile on the same page.
        thumb_calls_after_page0 = backend.thumb_calls
        _ = view._load_raster_tile(TileKey(level=1, tx=1, ty=0))
        assert backend.thumb_calls == thumb_calls_after_page0

        # 3) Switching page computes a distinct per-page display range.
        range_p0 = view._get_or_compute_display_range(backend)
        backend.set_page(1)
        range_p1 = view._get_or_compute_display_range(backend)
        assert range_p0 is not None and range_p1 is not None
        assert range_p1[1] > range_p0[1] * 2.0

        # 4) Verify vmin/vmax kwargs are forwarded when array_to_qimage accepts them (WS6 contract).
        forwarded: list[tuple[float | None, float | None]] = []

        def _ws6_array_to_qimage(arr, *, vmin=None, vmax=None):
            forwarded.append((vmin, vmax))
            return QtGui.QImage(
                arr.shape[1], arr.shape[0], QtGui.QImage.Format_Grayscale8
            )

        monkeypatch.setattr(
            "annolid.gui.widgets.tiled_viewport_tiles.array_to_qimage",
            _ws6_array_to_qimage,
        )
        _ = view._load_raster_tile(TileKey(level=1, tx=0, ty=0))
        assert forwarded == [range_p1]

        # 5) Backends whose get_thumbnail normalizes to uint8 (like TiffFileBackend) still
        # compute a raw 16-bit display range from the coarse pyramid level (NOT 0..255!).
        uint8_thumb_backend = _Fake16BitNonPow2Backend(thumbnail_uint8=True)
        coarse_range = view._get_or_compute_display_range(uint8_thumb_backend)
        assert coarse_range is not None
        assert coarse_range[0] >= 900.0
        assert coarse_range[1] >= 19000.0
    finally:
        view.close()
        view.deleteLater()
