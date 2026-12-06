"""Comprehensive regression tests for Zone Studio & Zone Analysis Studio refactors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.mixins.shape_editing_mixin import ShapeEditingMixin
from annolid.gui.shape import Shape
from annolid.gui.widgets.label_dialog import AnnolidLabelDialog
from annolid.gui.widgets.place_preference_dialog import (
    TrackingAnalyzerDialog,
    _execute_zone_export_job,
)
from annolid.gui.widgets.zone_dock import ZoneDockWidget
from annolid.gui.widgets.zone_manager_utils import (
    write_zone_json,
    zone_kind_palette,
)
from annolid.gui.widgets.zone_panel import ZonePanelWidget
from annolid.gui.widgets.zone_policy_utils import (
    build_policy_payload,
    flatten_policy_payload,
    policy_mode_description,
)
from annolid.gui.widgets.zone_studio_metrics import (
    audit_zone_shapes,
    compute_shape_geometry_stats,
)
from annolid.postprocessing.tracking_results_analyzer import TrackingResultsAnalyzer
from annolid.postprocessing.zone_schema import build_zone_shape
from annolid.services.zone_analytics import run_zone_analysis


def _ensure_qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class _SpyCanvas(QtCore.QObject):
    newShape = QtCore.Signal()
    selectionChanged = QtCore.Signal(list)
    shapeMoved = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.pixmap = QtGui.QPixmap(200, 160)
        self.pixmap.fill(QtGui.QColor("white"))
        self.shapes: list[Shape] = []
        self.selectedShapes: list[Shape] = []
        self.select_calls: list[list[Shape]] = []
        self.shapesBackups: list[list[Shape]] = []
        self.editing = True
        self.createMode = "rectangle"

    def setEditing(self, value: bool) -> None:
        self.editing = bool(value)

    def loadShapes(self, shapes, replace: bool = True) -> None:
        if replace:
            self.shapes = list(shapes)
        else:
            self.shapes.extend(shapes)

    def selectShapes(self, shapes) -> None:
        self.selectedShapes = list(shapes)
        self.select_calls.append(list(shapes))

    def deleteSelected(self):
        removed = list(self.selectedShapes)
        self.shapes = [s for s in self.shapes if s not in removed]
        self.selectedShapes = []
        return removed

    def setLastLabel(self, text, flags):
        shape = self.shapes[-1]
        shape.label = text
        shape.flags = dict(flags)
        return [shape]

    def undoLastLine(self) -> None:
        if self.shapes:
            self.shapes.pop()

    def isNegativeFrame(self) -> bool:
        return False

    def storeShapes(self) -> None:
        return None

    def setFocus(self) -> None:
        return None

    def update(self) -> None:
        return None


class _MockWindow(QtWidgets.QWidget, ShapeEditingMixin):
    def __init__(self) -> None:
        super().__init__()
        self.canvas = _SpyCanvas()
        self.video_file: str | None = None
        self.filename = ""
        self.frame_number = 0
        self.num_frames = 10
        self._display_zones_on_all_frames = True
        self._config = {
            "display_label_popup": True,
            "validate_label": "none",
        }
        self.labelDialog = AnnolidLabelDialog(parent=self, config={})
        self.uniqLabelList = QtWidgets.QListWidget(self)
        self.labelList = QtWidgets.QListWidget(self)
        self.actions = SimpleNamespace(
            editMode=SimpleNamespace(setEnabled=lambda *_: None),
            undoLastPoint=SimpleNamespace(setEnabled=lambda *_: None),
            undo=SimpleNamespace(setEnabled=lambda *_: None),
        )
        self.removed_labels: list[Shape] = []
        self.added_labels: list[Shape] = []
        self._dirty_count = 0

    def _try_apply_keypoint_sequence_labeling(self) -> bool:
        return False

    def _collect_preselected_polygons(self, _editor):
        return []

    def _resolve_created_point_polygon_association(
        self, _shape, *, editor, preselected_polygons
    ) -> None:
        _ = editor, preselected_polygons

    def validateLabel(self, _label: str) -> bool:
        return True

    def addLabel(self, shape: Shape) -> None:
        self.added_labels.append(shape)

    def remLabels(self, shapes) -> None:
        self.removed_labels.extend(shapes)

    def setDirty(self) -> None:
        self._dirty_count += 1


def _make_rect_shape(
    label: str,
    x1: float = 0.0,
    y1: float = 0.0,
    x2: float = 20.0,
    y2: float = 10.0,
    *,
    flags: dict | None = None,
    description: str = "",
) -> Shape:
    shape = Shape(
        label=label,
        shape_type="rectangle",
        flags=dict(flags or {}),
        description=description,
    )
    shape.addPoint(QtCore.QPointF(x1, y1))
    shape.addPoint(QtCore.QPointF(x2, y2))
    return shape


# --------------------------------------------------------------------------- #
# 1. Zone Studio defaults survival & newShape lifecycle
# --------------------------------------------------------------------------- #


def test_zone_authoring_defaults_survive_label_dialog_and_advance_label(
    monkeypatch,
) -> None:
    _ensure_qapp()
    window = _MockWindow()
    panel = ZonePanelWidget(window)

    panel._set_combo_text(panel.default_zone_kind_combo, "doorway")
    panel._set_combo_text(panel.default_phase_combo, "phase_2")
    panel._set_combo_text(panel.default_occupant_combo, "stim")
    panel._set_combo_text(panel.default_access_combo, "blocked")
    panel.default_zone_group_edit.setText("door_group")
    panel.default_tags_edit.setText("mesh, social")
    panel.default_barrier_checkbox.setChecked(True)
    panel._publish_zone_defaults()

    # Simulate user drawing a shape and accepting labelDialog without renaming
    drawn = _make_rect_shape("", 10, 10, 50, 50)
    window.canvas.shapes.append(drawn)
    monkeypatch.setattr(window.labelDialog, "exec_", lambda: QtWidgets.QDialog.Accepted)

    window.newShape()
    panel._handle_new_shape()

    assert drawn.label == "doorway_1"
    assert drawn.flags["semantic_type"] == "zone"
    assert drawn.flags["zone_kind"] == "doorway"
    assert drawn.flags["phase"] == "phase_2"
    assert drawn.flags["occupant_role"] == "stim"
    assert drawn.flags["access_state"] == "blocked"
    assert drawn.flags["zone_group"] == "door_group"
    assert drawn.flags["tags"] == ["mesh", "social"]
    assert drawn.flags["barrier_adjacent"] is True
    assert panel._dirty is True
    # Palette color applied automatically and next default label incremented
    expected_stroke, _ = zone_kind_palette("doorway")
    assert drawn.line_color.name() == expected_stroke.name()
    assert window._zone_authoring_defaults["text"] == "doorway_2"


def test_zone_authoring_defaults_respect_unchecking_zone_checkbox(monkeypatch) -> None:
    _ensure_qapp()
    window = _MockWindow()
    panel = ZonePanelWidget(window)
    panel._set_combo_text(panel.default_zone_kind_combo, "chamber")
    panel._publish_zone_defaults()

    drawn = _make_rect_shape("", 5, 5, 25, 25)
    window.canvas.shapes.append(drawn)

    def _accept_unchecked():
        window.labelDialog.edit.setText("mouse_1")
        window.labelDialog._zone_checkbox.setChecked(False)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(window.labelDialog, "exec_", _accept_unchecked)

    window.newShape()
    panel._handle_new_shape()

    assert drawn.label == "mouse_1"
    assert drawn.flags.get("semantic_type") != "zone"
    assert "zone_kind" not in drawn.flags
    assert panel._dirty is False


def test_canceled_new_shape_does_not_reselect_or_dirty_zone_panel(monkeypatch) -> None:
    _ensure_qapp()
    window = _MockWindow()
    existing = _make_rect_shape(
        "existing_zone",
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    window.canvas.shapes = [existing]
    panel = ZonePanelWidget(window)
    panel._dirty = False

    # User starts a shape then cancels labelDialog -> undoLastLine pops it
    window.canvas.shapes.append(_make_rect_shape("", 40, 40, 60, 60))
    monkeypatch.setattr(window.labelDialog, "exec_", lambda: QtWidgets.QDialog.Rejected)
    window.newShape()
    panel._handle_new_shape()

    assert len(window.canvas.shapes) == 1
    assert panel._dirty is False


# --------------------------------------------------------------------------- #
# 2. Custom color persistence, tag clearing, unmark, promote, visibility
# --------------------------------------------------------------------------- #


def test_custom_zone_color_persists_across_details_and_json_roundtrip(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    window = _MockWindow()
    zone = _make_rect_shape(
        "arena_left",
        0,
        0,
        40,
        30,
        flags={"semantic_type": "zone", "zone_kind": "chamber", "tags": ["old_tag"]},
    )
    window.canvas.shapes = [zone]
    panel = ZonePanelWidget(window)
    panel._selected_shape = zone
    panel._sync_selected_fields()

    monkeypatch.setattr(
        QtWidgets.QColorDialog,
        "getColor",
        lambda *_args, **_kwargs: QtGui.QColor("#ff3366"),
    )
    panel._recolor_selected_shape()
    assert zone.flags["zone_color"] == "#ff3366"
    assert zone.line_color.name() == "#ff3366"

    # Applying zone details (and clearing tags) preserves custom color and removes tags
    panel.tags_edit.setText("")
    panel.neutral_zone_checkbox.setChecked(True)
    panel.include_in_social_checkbox.setChecked(True)
    panel._apply_selected_zone_details()
    assert zone.flags["zone_color"] == "#ff3366"
    assert zone.line_color.name() == "#ff3366"
    assert "tags" not in zone.flags
    assert zone.flags["neutral_zone"] is True
    assert zone.flags["include_in_social"] is True

    # Save & reload preserves custom color
    zone_path = tmp_path / "custom_color_zones.json"
    panel._zone_file_path = zone_path
    assert panel.save_zone_file() is True

    window.canvas.shapes = []
    panel.load_zone_file(str(zone_path), replace=True)
    reloaded = window.canvas.shapes[0]
    assert reloaded.flags["zone_color"] == "#ff3366"
    assert reloaded.line_color.name() == "#ff3366"

    # Reset Color restores default kind palette
    panel._selected_shape = reloaded
    panel._sync_selected_fields()
    assert panel.reset_color_button.isEnabled() is True
    panel._reset_selected_shape_color()
    assert "zone_color" not in reloaded.flags
    expected_stroke, _ = zone_kind_palette("chamber")
    assert reloaded.line_color.name() == expected_stroke.name()


def test_promote_keyword_zones_unmark_and_visibility_toggle() -> None:
    _ensure_qapp()
    window = _MockWindow()
    kw_zone = _make_rect_shape("north_chamber", 0, 0, 30, 30, flags={})
    animal = _make_rect_shape("mouse_1", 40, 40, 60, 60, flags={})
    window.canvas.shapes = [kw_zone, animal]

    panel = ZonePanelWidget(window)
    assert panel.promote_keyword_zones_button.isEnabled() is True
    assert panel.promote_all_keyword_zones() == 1
    assert kw_zone.flags["semantic_type"] == "zone"
    assert kw_zone.flags["zone_kind"] == "chamber"
    assert panel.promote_keyword_zones_button.isEnabled() is False

    # Visibility toggle affects only zones
    assert panel.toggle_all_zones_visibility() is False
    assert kw_zone.visible is False
    assert animal.visible is True
    assert panel.toggle_all_zones_visibility() is True
    assert kw_zone.visible is True

    # Unmark keeps shape on canvas as non-zone even though label contains 'chamber'
    panel._selected_shape = kw_zone
    panel._sync_selected_fields()
    panel._unmark_selected_shape_as_zone()
    assert kw_zone in window.canvas.shapes
    assert kw_zone.flags["semantic_type"] == "shape"
    assert panel.shape_list.count() == 0
    assert panel.zone_count_value.text() == "0"


def test_selection_sync_non_zone_move_and_swatch_icon_contrast() -> None:
    _ensure_qapp()
    window = _MockWindow()
    zone = _make_rect_shape(
        "left_zone",
        0,
        0,
        20,
        20,
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    animal = _make_rect_shape("mouse_1", 50, 50, 70, 70, flags={})
    window.canvas.shapes = [zone, animal]
    panel = ZonePanelWidget(window)
    panel._dirty = False

    # Swatch icon used instead of light background override
    item = panel.shape_list.item(0)
    assert not item.icon().isNull()
    assert item.background().style() == QtCore.Qt.NoBrush

    # Selecting canvas shape does not trigger re-entrant canvas.selectShapes ping-pong
    window.canvas.select_calls.clear()
    panel._handle_canvas_selection([zone])
    assert window.canvas.select_calls == []

    # Selecting non-zone clears shape_list selection
    panel._handle_canvas_selection([animal])
    assert panel.shape_list.selectedItems() == []

    # Moving a non-zone shape does NOT falsely mark Zone Studio dirty
    window.canvas.selectedShapes = [animal]
    panel._mark_dirty_and_refresh()
    assert panel._dirty is False

    # Moving a zone shape DOES mark Zone Studio dirty
    window.canvas.selectedShapes = [zone]
    panel._mark_dirty_and_refresh()
    assert panel._dirty is True

    # Deleting selected zone calls owner.remLabels
    panel._selected_shape = zone
    panel._delete_selected_shape()
    assert zone in window.removed_labels


# --------------------------------------------------------------------------- #
# 3. Zone health audit & Policy builder editing / validation
# --------------------------------------------------------------------------- #


def test_zone_health_audit_and_policy_editing_workflow(tmp_path: Path) -> None:
    _ensure_qapp()
    window = _MockWindow()
    window.video_file = str(tmp_path / "vid_a.mp4")
    z1 = _make_rect_shape(
        "dup_chamber",
        0,
        0,
        20,
        20,
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    z2 = _make_rect_shape(
        "dup_chamber",
        20,
        0,
        40,
        20,
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    z_zero = _make_rect_shape(
        "flat_zone", 5, 5, 5, 5, flags={"semantic_type": "zone", "zone_kind": "chamber"}
    )
    window.canvas.shapes = [z1, z2, z_zero]

    audit = audit_zone_shapes(
        window.canvas.shapes,
        policy_rules=[{"zones": ["ghost_zone"]}],
    )
    assert "dup_chamber" in audit.duplicate_labels
    assert "flat_zone" in audit.invalid_geometry_labels
    assert "ghost_zone" in audit.unknown_policy_zones
    assert audit.warning_count >= 3

    # Geometry stats
    stats = compute_shape_geometry_stats(z1)
    assert stats.area_px2 == pytest.approx(400.0)
    assert stats.perimeter_px == pytest.approx(80.0)
    assert stats.centroid_xy == pytest.approx((10.0, 10.0))

    # Policy picker + edit in place + round-trip helpers
    panel = ZonePanelWidget(window)
    assert (
        panel.validation_banner_label.isVisible() is False
        or "Checks" in panel.validation_banner_label.text()
    )
    assert "Checks (" in panel.validation_banner_label.text()
    assert policy_mode_description("force_one")
    panel.policy_instance_edit.setText("stim_D")
    panel._set_combo_text(panel.policy_group_combo, "chamber")
    panel._set_combo_text(panel.policy_mode_combo, "force_one")
    panel._set_combo_text(panel.policy_zone_picker_combo, "dup_chamber")
    panel._append_picker_zone_to_rule()
    assert panel.policy_zones_edit.text() == "dup_chamber"

    panel.add_zone_policy_rule()
    assert panel.policy_rule_table.rowCount() == 1

    # Select row -> edit -> update in place
    panel.policy_rule_table.selectRow(0)
    assert panel.update_policy_rule_button.isEnabled() is True
    panel._set_combo_text(panel.policy_mode_combo, "deny")
    panel.policy_start_frame_spin.setValue(10)
    panel.policy_end_frame_spin.setValue(50)
    panel.update_selected_zone_policy_rule()

    assert panel.policy_rule_table.rowCount() == 1
    updated = panel.policy_rule_table.item(0, 0).data(QtCore.Qt.UserRole)
    assert updated["mode"] == "deny"
    assert updated["start_frame"] == 10
    assert updated["end_frame"] == 50

    payload = build_policy_payload([updated])
    assert flatten_policy_payload(payload)[0]["mode"] == "deny"

    # Switching video when policy is clean clears old rules
    panel._policy_dirty = False
    window.video_file = str(tmp_path / "vid_b.mp4")
    panel.refresh_from_current_canvas()
    assert panel.policy_rule_table.rowCount() == 0


def test_zone_dock_toggles_dock_active_flag() -> None:
    _ensure_qapp()
    window = _MockWindow()
    dock = ZoneDockWidget(window)
    assert dock.zone_panel._dock_active is False
    dock._on_visibility_changed(True)
    assert dock.zone_panel._dock_active is True
    dock._on_visibility_changed(False)
    assert dock.zone_panel._dock_active is False


# --------------------------------------------------------------------------- #
# 4. Zone Analysis Studio & Backend Service fixes
# --------------------------------------------------------------------------- #


def test_zone_analysis_dialog_switches_video_without_stale_zone_hijack(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    vid_a = tmp_path / "vid_a.mp4"
    vid_b = tmp_path / "vid_b.mp4"
    vid_a.write_bytes(b"a")
    vid_b.write_bytes(b"b")
    zone_a = tmp_path / "vid_a_zones.json"
    zone_b = tmp_path / "vid_b_zones.json"
    policy_b = tmp_path / "vid_b_zones_policy.json"
    zone_payload = json.dumps(
        {
            "shapes": [
                build_zone_shape(
                    "left_chamber", [[0, 0], [50, 50]], shape_type="rectangle"
                )
            ]
        }
    )
    zone_a.write_text(zone_payload, encoding="utf-8")
    zone_b.write_text(zone_payload, encoding="utf-8")
    policy_b.write_text('{"version": 1, "instance_policies": []}', encoding="utf-8")

    dialog = TrackingAnalyzerDialog(video_path=str(vid_a))
    assert dialog.zone_path_edit.text() == str(zone_a)
    assert dialog.use_session_button.isEnabled() is False

    # Switch to vid_b: must pick vid_b_zones.json, NOT stale vid_a_zones.json!
    dialog._set_line_edit_programmatic(dialog.video_path_edit, str(vid_b))
    dialog._refresh_input_defaults_from_video()
    assert dialog.zone_path_edit.text() == str(zone_b)
    assert dialog.zone_policy_path_edit.text() == str(policy_b)
    assert "1 zone(s) ready" in dialog.zone_summary_label.text()


def test_zone_analysis_dialog_events_csv_overlap_and_markdown_preview(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    video_path = tmp_path / "epm.mp4"
    video_path.write_bytes(b"fake")
    tracked_csv = tmp_path / "epm_tracked.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "mouse",
                "cx": 50,
                "cy": 20,
                "x1": 40,
                "y1": 35,
                "x2": 60,
                "y2": 55,
            },
            {
                "frame_number": 1,
                "instance_name": "mouse",
                "cx": 50,
                "cy": 20,
                "x1": 45,
                "y1": 10,
                "x2": 55,
                "y2": 30,
            },
        ]
    ).to_csv(tracked_csv, index=False)

    zone_path = tmp_path / "epm_zones.json"
    write_zone_json(
        zone_path,
        shapes=[
            build_zone_shape(
                "open_arm_north", [[40, 0], [60, 40]], shape_type="rectangle"
            ),
            build_zone_shape(
                "center_platform", [[40, 40], [60, 60]], shape_type="rectangle"
            ),
        ],
        image_path=str(video_path),
        image_width=100,
        image_height=100,
    )

    dialog = TrackingAnalyzerDialog(
        video_path=str(video_path), zone_path=str(zone_path), fps=10.0
    )
    dialog.min_body_overlap_spin.setValue(0.5)
    dialog.export_events_csv_checkbox.setChecked(True)
    # Select Assay Summary + EPM profile
    epm_idx = dialog.profile_combo.findData("elevated_plus_maze")
    assert epm_idx >= 0
    dialog.profile_combo.setCurrentIndex(epm_idx)
    dialog._set_output_mode("assay_summary")

    job = dialog._build_export_job(export_method_name="save_assay_summary_report")
    assert job["min_body_overlap_fraction"] == pytest.approx(0.5)
    assert job["export_events_csv"] is True

    primary_path, events_path, was_canceled = _execute_zone_export_job(job)
    assert was_canceled is False
    assert primary_path and Path(primary_path).is_file()
    assert events_path and Path(events_path).is_file()

    # Check report phrasing & overlap effect (frame 0 is only 25% in open_arm_north -> excluded!)
    md_text = Path(primary_path).read_text(encoding="utf-8")
    assert "All (no access-state filter)" in md_text
    csv_df = pd.read_csv(Path(primary_path).with_suffix(".csv"), index_col=0)
    assert csv_df.loc["mouse", "occupancy_frames__open_arm_north"] == 1

    # Preview renders BOTH CSV table and Markdown report without requiring pandas
    dialog._record_last_output(primary_path)
    assert dialog.results_preview_table.rowCount() == 1
    assert "# Elevated Plus Maze" in dialog.report_preview_text.toPlainText()


def test_tracking_analyzer_exact_stem_zone_priority_and_empty_social_error(
    tmp_path: Path,
) -> None:
    vid_b = tmp_path / "b_session.mp4"
    vid_b.write_bytes(b"fake")
    # Alphabetically earlier unrelated zones file
    (tmp_path / "a_other_zones.json").write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "wrong_zone", [[0, 0], [10, 10]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    exact_zones = tmp_path / "b_session_zones.json"
    exact_zones.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "exact_chamber",
                        [[0, 0], [50, 50]],
                        shape_type="rectangle",
                        zone_kind="chamber",
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"frame_number": 0, "instance_name": "m1", "cx": 25, "cy": 25}]
    ).to_csv(tmp_path / "b_session_tracked.csv", index=False)

    analyzer = TrackingResultsAnalyzer(vid_b, fps=10.0)
    assert analyzer.zone_file == exact_zones
    assert [s.display_label for s in analyzer.zone_specs] == ["exact_chamber"]

    # Social summary with zero social zones raises ValueError instead of returning "None"
    with pytest.raises(ValueError, match="Social summary export produced no output"):
        run_zone_analysis(
            vid_b,
            zone_file=exact_zones,
            fps=10.0,
            mode="social_summary",
            output_dir=tmp_path / "out",
        )


# --------------------------------------------------------------------------- #
# 5. Residual edge-case & real async QThread regressions
# --------------------------------------------------------------------------- #


def _wait_for_export_done(
    dialog: TrackingAnalyzerDialog, *, timeout_s: float = 10.0
) -> None:
    import time

    app = _ensure_qapp()
    deadline = time.monotonic() + timeout_s
    while dialog._export_thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    # Process one extra cycle for queued signal/deleteLater cleanup
    for _ in range(5):
        app.processEvents()


def test_zone_analysis_dialog_clears_stale_zone_and_policy_when_new_video_has_none(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    vid_a = tmp_path / "vid_a.mp4"
    vid_b = tmp_path / "vid_b.mp4"
    vid_a.write_bytes(b"a")
    vid_b.write_bytes(b"b")
    zone_a = tmp_path / "vid_a_zones.json"
    policy_a = tmp_path / "vid_a_zones_policy.json"
    zone_a.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "chamber_a", [[0, 0], [40, 40]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    policy_a.write_text('{"version": 1, "instance_policies": []}', encoding="utf-8")

    dialog = TrackingAnalyzerDialog(video_path=str(vid_a))
    assert dialog.zone_path_edit.text() == str(zone_a)
    assert dialog.zone_policy_path_edit.text() == str(policy_a)

    # Switch to vid_b which has neither zone nor policy JSON -> must clear stale paths
    dialog._set_line_edit_programmatic(dialog.video_path_edit, str(vid_b))
    dialog._refresh_input_defaults_from_video()
    assert dialog.zone_path_edit.text() == ""
    assert dialog.zone_policy_path_edit.text() == ""


def test_zone_analysis_dialog_async_qthread_success_and_failure_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    video_path = tmp_path / "async_trial.mp4"
    video_path.write_bytes(b"fake")
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse", "cx": 20, "cy": 20},
            {"frame_number": 1, "instance_name": "mouse", "cx": 25, "cy": 25},
        ]
    ).to_csv(tmp_path / "async_trial_tracked.csv", index=False)
    zone_path = tmp_path / "async_trial_zones.json"
    write_zone_json(
        zone_path,
        shapes=[
            build_zone_shape(
                "chamber_1",
                [[0, 0], [50, 50]],
                shape_type="rectangle",
                zone_kind="chamber",
            )
        ],
        image_path=str(video_path),
        image_width=100,
        image_height=100,
    )

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((str(title), str(text))),
    )

    dialog = TrackingAnalyzerDialog(
        video_path=str(video_path), zone_path=str(zone_path), fps=10.0
    )
    dialog.export_events_csv_checkbox.setChecked(True)
    dialog._set_output_mode("zone_metrics")

    # 1) Async success via real QThread
    dialog._run_selected_export()
    _wait_for_export_done(dialog)
    assert dialog._export_thread is None
    assert dialog._last_output_path and Path(dialog._last_output_path).is_file()
    assert "+ events CSV" in dialog.status_label.text()
    assert dialog.results_preview_table.rowCount() >= 1
    assert dialog.run_export_button.isEnabled() is True
    assert warnings == []

    # 2) Async failure via real QThread (social summary with zero social zones)
    dialog._set_output_mode("social_summary")
    dialog._run_selected_export()
    _wait_for_export_done(dialog)
    assert dialog._export_thread is None
    assert len(warnings) == 1
    assert "failed" in dialog.status_label.text().lower()
    assert dialog.run_export_button.isEnabled() is True

    # Dialog closes cleanly once worker thread has completed
    close_event = QtGui.QCloseEvent()
    dialog.closeEvent(close_event)
    assert close_event.isAccepted() is True


def test_run_analysis_without_gui_failure_does_not_open_modal_dialog(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()

    def _forbid_modal(*_args, **_kwargs):
        raise AssertionError("Modal QMessageBox must not open in headless mode")

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _forbid_modal)
    dialog = TrackingAnalyzerDialog()
    result = dialog.run_analysis_without_gui(str(tmp_path / "missing_video.mp4"))
    assert result is None
    assert "failed" in dialog.status_label.text().lower()


def test_zone_panel_preserves_dirty_policy_on_video_switch_and_retargets_clean_policy(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    window = _MockWindow()
    window.video_file = str(tmp_path / "vid_a.mp4")
    zone = _make_rect_shape(
        "chamber_a",
        0,
        0,
        20,
        20,
        flags={"semantic_type": "zone", "zone_kind": "chamber"},
    )
    window.canvas.shapes = [zone]
    panel = ZonePanelWidget(window)
    original_policy_path = panel._zone_policy_file_path
    assert original_policy_path == tmp_path / "vid_a_zones_policy.json"

    panel.policy_instance_edit.setText("stim_A")
    panel._set_combo_text(panel.policy_group_combo, "chamber")
    panel._set_combo_text(panel.policy_mode_combo, "force_one")
    panel.policy_zones_edit.setText("chamber_a")
    panel.add_zone_policy_rule()
    assert panel._policy_dirty is True

    # Switch video while policy has unsaved edits -> target & rules preserved!
    window.video_file = str(tmp_path / "vid_b.mp4")
    panel.refresh_from_current_canvas()
    assert panel._zone_policy_file_path == original_policy_path
    assert panel.policy_rule_table.rowCount() == 1
    assert "unsaved zone policy edits" in panel.status_label.text().lower()

    # When policy is clean, loading an explicit zone JSON retargets sibling policy path
    custom_zones = tmp_path / "custom_arena_zones.json"
    write_zone_json(
        custom_zones,
        shapes=[
            build_zone_shape("arena_left", [[0, 0], [30, 30]], shape_type="rectangle")
        ],
        image_path=str(tmp_path / "vid_b.mp4"),
        image_width=100,
        image_height=100,
    )
    panel._policy_dirty = False
    panel.load_zone_file(str(custom_zones), replace=True)
    assert panel._zone_policy_file_path == tmp_path / "custom_arena_zones_policy.json"


def test_zone_panel_duplicate_label_keyword_summary_and_interactive_save_fallback(
    monkeypatch,
) -> None:
    _ensure_qapp()
    window = _MockWindow()
    explicit = _make_rect_shape(
        "chamber_1",
        0,
        0,
        20,
        20,
        flags={
            "semantic_type": "zone",
            "zone_kind": "chamber",
            "zone_label": "chamber_1",
        },
    )
    keyword_only = _make_rect_shape("left_chamber", 30, 0, 50, 20, flags={})
    window.canvas.shapes = [explicit, keyword_only]

    panel = ZonePanelWidget(window)
    # 1) Duplicate keeps flags["zone_label"] in sync with new label
    panel._selected_shape = explicit
    panel._sync_selected_fields()
    panel._duplicate_selected_shape()
    duplicated = panel._selected_shape
    assert duplicated is not None
    assert duplicated is not explicit
    assert duplicated.label != explicit.label
    assert duplicated.flags["zone_label"] == duplicated.label

    # 2) Keyword-only zone summary matches inferred kind shown in combo
    panel._selected_shape = keyword_only
    panel._sync_selected_fields()
    assert panel.zone_kind_combo.currentText() == "chamber"
    assert "kind=chamber" in panel.selected_summary_label.text()

    # 3) Interactive Save falls back to Save As when no target path is set
    panel._zone_file_path = None
    panel._zone_policy_file_path = None
    calls: list[str] = []
    monkeypatch.setattr(panel, "save_zone_file_as", lambda: calls.append("zone_as"))
    monkeypatch.setattr(
        panel, "save_zone_policy_file_as", lambda: calls.append("policy_as")
    )
    panel._save_zone_interactive()
    panel._save_policy_interactive()
    assert calls == ["zone_as", "policy_as"]

    # Direct programmatic save still warns and returns False without Save As
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: None)
    assert panel.save_zone_file() is False
    assert calls == ["zone_as", "policy_as"]


def test_zone_analysis_dialog_expands_tilde_and_caps_large_zone_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import annolid.gui.widgets.place_preference_dialog as ppd

    _ensure_qapp()
    monkeypatch.setenv("HOME", str(tmp_path))
    vid = tmp_path / "tilde_vid.mp4"
    vid.write_bytes(b"fake")
    zones = tmp_path / "tilde_vid_zones.json"
    zones.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "chamber_1", [[0, 0], [30, 30]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    dialog = TrackingAnalyzerDialog()
    _, detected_zone = dialog.extract_fps_and_find_zone_file("~/tilde_vid.mp4")
    assert detected_zone == str(zones)

    monkeypatch.setattr(ppd, "_MAX_ZONE_SUMMARY_BYTES", 10)
    dialog.zone_path_edit.setText(str(zones))
    assert "too large" in dialog.zone_summary_label.text().lower()


def test_zone_studio_and_analysis_dialog_adapt_stylesheets_for_light_and_dark_themes() -> (
    None
):
    from annolid.gui.theme import active_theme_name, apply_theme

    app = _ensure_qapp()
    previous_theme = active_theme_name()
    try:
        apply_theme(app, "light", refresh=False)
        window = _MockWindow()
        panel = ZonePanelWidget(window)
        dialog = TrackingAnalyzerDialog(parent=window)
        assert panel.minimumSizeHint().width() <= 380
        assert "#FFFFFF" in panel.styleSheet()
        assert "#FFFFFF" in dialog.styleSheet()

        apply_theme(app, "dark", refresh=False)
        panel._apply_theme_stylesheet()
        dialog._apply_theme_stylesheet()
        assert "#181D25" in panel.styleSheet()
        assert "#181D25" in dialog.styleSheet()
    finally:
        apply_theme(app, previous_theme, refresh=False)
