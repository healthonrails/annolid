"""Headless Qt GUI regression tests for SLEAP-inspired Annolid features."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    set_keypoint_visibility_on_shape_object,
)
from annolid.annotation.negative_frames import NEGATIVE_FRAME_FLAG
from annolid.annotation.pose_schema import PoseSchema
from annolid.gui.mixins.navigation_workflow_mixin import NavigationWorkflowMixin
from annolid.gui.mixins.persistence_lifecycle_mixin import PersistenceLifecycleMixin
from annolid.gui.mixins.shape_editing_mixin import ShapeEditingMixin
from annolid.gui.shape import Shape
from annolid.gui.widgets.canvas import Canvas
from annolid.gui.widgets.frame_selection_queue_widget import FrameSelectionQueueWidget
from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchWidget
from annolid.gui.widgets.video_slider import VideoSlider, VideoSliderMark
from annolid.utils.annotation_store import AnnotationStore


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_point_shape(
    label: str,
    x: float,
    y: float,
    *,
    group_id: int | None = None,
    occluded: bool = False,
) -> Shape:
    s = Shape(label=label, shape_type="point", group_id=group_id)
    s.addPoint(QtCore.QPointF(float(x), float(y)))
    set_keypoint_visibility_on_shape_object(
        s,
        KeypointVisibility.OCCLUDED if occluded else KeypointVisibility.VISIBLE,
    )
    return s


# ----------------------------------------------------------------------
# 1. Canvas: occluded toggle, transient focus modes, negative frame, live trails
# ----------------------------------------------------------------------
def test_canvas_occluded_focus_negative_and_live_trails(qapp) -> None:
    canvas = Canvas()
    canvas.resize(320, 240)
    pm = QtGui.QPixmap(160, 120)
    pm.fill(QtGui.QColor(30, 30, 30))
    canvas.loadPixmap(pm, clear_shapes=True)

    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "ear"],
        edges=[("nose", "ear")],
        instances=["m1", "m2"],
    )
    canvas.setPoseSchema(schema)
    canvas.setShowPoseEdges(True)

    m1_nose = _make_point_shape("m1_nose", 30, 30, group_id=1, occluded=False)
    m1_ear = _make_point_shape("m1_ear", 40, 35, group_id=1, occluded=True)
    m2_nose = _make_point_shape("m2_nose", 100, 70, group_id=2, occluded=False)
    m2_ear = _make_point_shape("m2_ear", 110, 75, group_id=2, occluded=True)
    canvas.loadShapes([m1_nose, m1_ear, m2_nose, m2_ear], replace=True)

    # Default state: occluded visible, manual focus mode.
    assert canvas.showOccludedKeypoints() is True
    assert canvas.instanceFocusMode() == "manual"
    assert canvas.isVisible(m1_ear) is True
    assert canvas.isVisible(m2_ear) is True

    # Global Show Occluded Keypoints toggle (Shift+V) hides occluded points on all instances.
    canvas.setShowOccludedKeypoints(False)
    assert canvas.isVisible(m1_nose) is True
    assert canvas.isVisible(m1_ear) is False
    assert canvas.isVisible(m2_ear) is False

    # Restore global occluded, test "selected_only" focus mode.
    canvas.setShowOccludedKeypoints(True)
    canvas.setInstanceFocusMode("selected_only")
    # With no selection, falls back to first instance (m1) so canvas isn't blank.
    assert canvas.isVisible(m1_nose) is True
    assert canvas.isVisible(m2_nose) is False
    # Select m2 -> m2 becomes focused, m1 hidden.
    canvas.selectShapes([m2_nose])
    assert canvas.isVisible(m1_nose) is False
    assert canvas.isVisible(m2_nose) is True
    assert canvas.isVisible(m2_ear) is True

    # Test "all_visible_selected_occluded": all visible shown, occluded only on focused (m2).
    canvas.setInstanceFocusMode("all_visible_selected_occluded")
    assert canvas.isVisible(m1_nose) is True
    assert canvas.isVisible(m1_ear) is False
    assert canvas.isVisible(m2_nose) is True
    assert canvas.isVisible(m2_ear) is True
    # ANDed with global Show Occluded toggle:
    canvas.setShowOccludedKeypoints(False)
    assert canvas.isVisible(m2_ear) is False

    # Negative frame overlay + live pose trails render without raising.
    canvas.setInstanceFocusMode("manual")
    canvas.setShowOccludedKeypoints(True)
    canvas.setShowPoseTrails(True)
    canvas.setPoseTrailLength(5)
    canvas.recordPoseTrailFrame(0)
    m1_nose.points[0] = QtCore.QPointF(38, 34)
    canvas.recordPoseTrailFrame(1)
    canvas.setNegativeFrame(True)
    assert canvas.isNegativeFrame() is True

    target_img = QtGui.QImage(320, 240, QtGui.QImage.Format_ARGB32)
    target_img.fill(0)
    canvas.render(target_img)

    canvas.resetState()
    assert canvas.isNegativeFrame() is False
    assert canvas._pose_trail_history == {}


# ----------------------------------------------------------------------
# 2. VideoSlider negative_frame mark & Wayland QToolTip parent fix
# ----------------------------------------------------------------------
def test_video_slider_negative_mark_and_tooltip_parent(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    slider = VideoSlider(min=0, max=100, val=10)
    slider.resize(300, 40)

    mark = VideoSliderMark(mark_type="negative_frame", val=25)
    assert mark.color == (37, 99, 235)
    assert mark.visual_width == 2
    slider.addMark(mark)
    assert len(slider.getMarks(mark_type="negative_frame")) == 1

    captured: list[tuple] = []

    def _fake_show_text(*args, **kwargs):
        captured.append(args)

    monkeypatch.setattr(QtWidgets.QToolTip, "showText", staticmethod(_fake_show_text))
    slider.setTooltipCallable(lambda f: f"Frame {f}")

    ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseMove,
        QtCore.QPointF(50.0, 15.0),
        QtCore.Qt.NoButton,
        QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier,
    )
    slider.mouseMoveEvent(ev)
    assert captured
    # Third positional argument MUST be the slider widget (Wayland popup parent).
    assert len(captured[0]) >= 3
    assert captured[0][2] is slider


# ----------------------------------------------------------------------
# 3. FrameSelectionQueueWidget negative frame support
# ----------------------------------------------------------------------
def test_frame_selection_queue_widget_negative_frames(qapp, tmp_path: Path) -> None:
    from annolid.services.frame_selection import FrameSelectionResult

    vid_dir = tmp_path / "clip1"
    vid_dir.mkdir()
    (vid_dir / "clip1_000000004.json").write_text(
        json.dumps({"flags": {NEGATIVE_FRAME_FLAG: True}, "shapes": []}),
        encoding="utf-8",
    )

    result = FrameSelectionResult.from_dict(
        {
            "video_path": str(tmp_path / "clip1.mp4"),
            "task": "pose",
            "algo": "hybrid",
            "total_video_frames": 20,
            "fps": 30.0,
            "selected_indices": [1, 4, 8],
        }
    )
    widget = FrameSelectionQueueWidget()
    widget.set_selection_result(result, persist=False, load_thumbnails=False)
    assert 4 in widget._labeled_frames
    assert 4 in widget._negative_frames
    assert "negative" in widget.frame_list.item(1).text().lower()
    assert "Negative" in widget.tooltip_for_frame(4)

    # Live update via mark_frame_labeled
    widget.mark_frame_labeled(8, labeled=True, negative=True)
    assert 8 in widget._labeled_frames
    assert 8 in widget._negative_frames
    assert "negative" in widget.frame_list.item(2).text().lower()


# ----------------------------------------------------------------------
# 4. PoseWorkbenchWidget Tab 6 (Label QC) + Canvas Controls sync
# ----------------------------------------------------------------------
def test_pose_workbench_qc_tab_and_canvas_controls(qapp, tmp_path: Path) -> None:
    canvas = Canvas()
    owner = SimpleNamespace(canvas=canvas, video_file=None, current_frame_number=0)
    wb = PoseWorkbenchWidget(owner_window=owner, initial_tab="qc")
    assert wb.tabs.currentIndex() == wb._TAB_KEYS.index("qc")

    # Canvas Pose Display Controls bar syncs live to Canvas.
    wb.canvas_show_occluded_cb.setChecked(False)
    assert canvas.showOccludedKeypoints() is False
    idx_sel = wb.canvas_focus_combo.findData("selected_only")
    wb.canvas_focus_combo.setCurrentIndex(idx_sel)
    assert canvas.instanceFocusMode() == "selected_only"
    wb.canvas_trails_cb.setChecked(True)
    wb.canvas_trail_len_spin.setValue(25)
    assert canvas.showPoseTrails() is True
    assert canvas.poseTrailLength() == 25

    # Synthetic QC report population, filtering, reviewed tracking, double-click jump, queue export.
    from annolid.postprocessing.pose_label_qc import PoseLabelQCFlag, PoseLabelQCReport

    fl1 = PoseLabelQCFlag(
        frame_index=12,
        instance_name="mouse_1",
        issue_type="lr_flip",
        issue_label="Left / right swapped",
        score=8.5,
        details="2/2 pairs inverted",
    )
    fl2 = PoseLabelQCFlag(
        frame_index=45,
        instance_name="mouse_2",
        issue_type="chimera",
        issue_label="Mixed animal parts (chimera)",
        score=4.2,
        details="Bridge bone stretched",
    )
    report = PoseLabelQCReport(
        source=str(tmp_path),
        frames_scanned=50,
        instances_scanned=100,
        skipped_predicted_instances=0,
        occluded_keypoints_excluded=2,
        keypoints=("nose", "left_ear", "right_ear"),
        edges=(("nose", "left_ear"), ("nose", "right_ear")),
        symmetry_pairs=(("left_ear", "right_ear"),),
        ordered_chains=(),
        flags=(fl1, fl2),
        issue_counts={"lr_flip": 1, "chimera": 1},
    )
    wb._populate_qc_result(report)
    assert wb.qc_table.rowCount() == 2
    assert wb.qc_reviewed_label.text() == "0 / 2 reviewed"

    # Double-click row 0 -> emits jumpToFrameRequested(12) and marks reviewed.
    jumped: list[int] = []
    wb.jumpToFrameRequested.connect(jumped.append)
    wb._on_qc_table_double_clicked(0, 1)
    assert jumped == [12]
    assert wb.qc_reviewed_label.text() == "1 / 2 reviewed"

    # Hide reviewed -> only frame 45 remains visible; filter survives reviewed identity key.
    wb.qc_hide_reviewed_cb.setChecked(True)
    assert wb.qc_table.rowCount() == 1
    assert wb.qc_table.item(0, 1).text() == "45"

    # Send flagged to queue emits only remaining visible flagged frame (45).
    queued: list[tuple] = []
    wb.queueFramesRequested.connect(lambda f, v, r: queued.append((f, v, r)))
    wb._send_qc_to_queue()
    assert len(queued) == 1
    assert queued[0][0] == [45]


# ----------------------------------------------------------------------
# 5. Mixin-level tests: Labeled Frame Nav, Delete Outside Range, Toggle Negative, Merge Pose
# ----------------------------------------------------------------------
def test_navigation_jump_labeled_frames_video_mode(qapp, tmp_path: Path) -> None:
    vid_dir = tmp_path / "video_run"
    vid_dir.mkdir()
    # Frame 3: manual labeled shape; Frame 10: negative frame; Frame 17: manual seed
    (vid_dir / "video_run_000000003.json").write_text(
        json.dumps(
            {
                "flags": {},
                "shapes": [{"label": "m", "shape_type": "point", "points": [[1, 1]]}],
            }
        ),
        encoding="utf-8",
    )
    (vid_dir / "video_run_000000010.json").write_text(
        json.dumps({"flags": {NEGATIVE_FRAME_FLAG: True}, "shapes": []}),
        encoding="utf-8",
    )
    (vid_dir / "video_run_000000017.json").write_text(
        json.dumps(
            {
                "flags": {},
                "shapes": [{"label": "m", "shape_type": "point", "points": [[2, 2]]}],
            }
        ),
        encoding="utf-8",
    )

    class _NavHost(NavigationWorkflowMixin):
        def __init__(self) -> None:
            self.video_loader = object()
            self.video_results_folder = str(vid_dir)
            self.num_frames = 30
            self.frame_number = 0
            self.filename = None

        def set_frame_number(self, f: int) -> None:
            self.frame_number = int(f)

        def tr(self, s: str) -> str:
            return s

    host = _NavHost()
    assert host.jumpToNextLabeledFrame() is True
    assert host.frame_number == 3
    assert host.jumpToNextLabeledFrame() is True
    assert host.frame_number == 10  # Negative frame included!
    assert host.jumpToNextLabeledFrame() is True
    assert host.frame_number == 17
    assert host.jumpToNextLabeledFrame() is False  # Already at last
    assert host.jumpToPrevLabeledFrame() is True
    assert host.frame_number == 10


def test_persistence_delete_predictions_outside_range_and_toggle_negative(
    qapp, tmp_path: Path
) -> None:
    vid_dir = tmp_path / "pred_run"
    vid_dir.mkdir()

    # Frame 1: manual seed (has PNG + JSON) -> MUST be protected!
    (vid_dir / "pred_run_000000001.png").write_bytes(b"png")
    (vid_dir / "pred_run_000000001.json").write_text(
        json.dumps({"shapes": [{"label": "m", "points": [[1, 1]]}], "flags": {}}),
        encoding="utf-8",
    )
    # Frame 2: prediction JSON outside range -> deleted
    (vid_dir / "pred_run_000000002.json").write_text(
        json.dumps({"shapes": [{"label": "m", "points": [[2, 2]]}], "flags": {}}),
        encoding="utf-8",
    )
    # Frame 5: prediction JSON inside keep range [4, 7] -> kept
    (vid_dir / "pred_run_000000005.json").write_text(
        json.dumps({"shapes": [{"label": "m", "points": [[5, 5]]}], "flags": {}}),
        encoding="utf-8",
    )
    # Frame 9: negative frame outside range (JSON only) -> MUST be protected!
    (vid_dir / "pred_run_000000009.json").write_text(
        json.dumps({"shapes": [], "flags": {NEGATIVE_FRAME_FLAG: True}}),
        encoding="utf-8",
    )
    # AnnotationStore records for frames 0, 2, 5, 8, 9
    store = AnnotationStore.for_frame_path(vid_dir / "pred_run_000000000.json")
    for f in (0, 2, 5, 8, 9):
        store.put_frame(f, {"imagePath": f"pred_run_{f:09d}.png", "shapes": []})

    class _PersistHost(PersistenceLifecycleMixin):
        def __init__(self) -> None:
            self.video_results_folder = str(vid_dir)
            self.video_loader = None
            self.seekbar = None
            self.frame_number = 5
            self.filename = "frame_005.png"
            self.caption_widget = None
            self.canvas = Canvas()
            self.dirty_calls = 0

        def setDirty(self) -> None:
            self.dirty_calls += 1

        def tr(self, s: str) -> str:
            return s

    host = _PersistHost()
    deleted_files, store_removed = host.deletePredictionsOutsideRange(4, 7)
    assert deleted_files == 1  # only frame 2 json deleted
    assert store_removed == 3  # store frames 0, 2, 8 removed; 5 & protected 9 kept
    assert (vid_dir / "pred_run_000000001.json").exists()
    assert not (vid_dir / "pred_run_000000002.json").exists()
    assert (vid_dir / "pred_run_000000005.json").exists()
    assert (vid_dir / "pred_run_000000009.json").exists()
    assert set(store.iter_frame_numbers_fast()) == {5, 9}

    # Toggle Negative Frame clears non-zone shapes, keeps zone shapes, updates title.
    zone = Shape(label="arena", shape_type="polygon")
    zone.flags = {"zone": True}
    zone.addPoint(QtCore.QPointF(0, 0))
    zone.addPoint(QtCore.QPointF(50, 0))
    zone.addPoint(QtCore.QPointF(50, 50))
    pt = _make_point_shape("mouse_nose", 10, 10)
    host.canvas.loadShapes([zone, pt], replace=True)

    enabled = host.toggleNegativeFrame(confirm_clear_shapes=False)
    assert enabled is True
    assert host.canvas.isNegativeFrame() is True
    assert len(host.canvas.shapes) == 1
    assert host.canvas.shapes[0].label == "arena"
    assert "[NEGATIVE FRAME]" in host.getTitle(clean=True)


def test_shape_editing_merge_pose_instances_and_view_only(qapp) -> None:
    schema = PoseSchema(
        version="1.0",
        keypoints=["nose", "tail"],
        edges=[("nose", "tail")],
        instances=["m1", "m2"],
    )

    class _EditHost(ShapeEditingMixin):
        def __init__(self) -> None:
            self.canvas = Canvas()
            self.canvas.setPoseSchema(schema)
            self.dirty_calls = 0

        def _active_shape_editor(self):
            return self.canvas

        def loadShapes(self, shapes, replace=True):
            self.canvas.loadShapes(shapes, replace=replace)

        def setDirty(self):
            self.dirty_calls += 1

        def tr(self, s: str) -> str:
            return s

    host = _EditHost()
    p1 = _make_point_shape("m1_nose", 10, 10, group_id=1)
    p2 = _make_point_shape("m2_tail", 50, 50, group_id=2)
    host.canvas.loadShapes([p1, p2], replace=True)
    host.canvas.selectShapes([p1, p2])

    assert host.canMergeSelectedShapes() is True
    assert host.mergeSelectedShapes() is True
    assert host.dirty_calls == 1
    assert {s.label for s in host.canvas.shapes} == {"m1_nose", "m1_tail"}
    assert all(s.group_id == 1 for s in host.canvas.shapes)

    # viewOnlyShapes isolates target shape and resets instanceFocusMode to manual.
    host.canvas.setInstanceFocusMode("selected_only")
    target = host.canvas.shapes[0]
    host.viewOnlyShapes([target])
    assert host.canvas.instanceFocusMode() == "manual"
    assert host.canvas.isVisible(host.canvas.shapes[0]) is True
    assert host.canvas.isVisible(host.canvas.shapes[1]) is False
