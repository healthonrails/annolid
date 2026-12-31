"""Behavioral tests for MainWindow widgets/mixins, annotation shape loader, and zone/brain3D mixins."""

from __future__ import annotations


import inspect

import json

import logging

import os


from pathlib import Path

from types import SimpleNamespace

from typing import Any

import pytest

from qtpy import QtCore, QtGui, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_window_widgets_smoke_label_lists_and_toolbar(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = qapp
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.shape import Shape
    from annolid.gui.window_widgets import (
        AnnolidLabelListItem,
        AnnolidLabelListWidget,
        AnnolidToolBar,
        AnnolidToolButton,
        AnnolidUniqLabelListWidget,
        format_tool_button_text,
    )
    from annolid.utils.logger import logger as annolid_logger

    assert format_tool_button_text("&Open Video") == "Open\nVideo"
    assert format_tool_button_text("Save/Export…") == "Save\nExport"
    assert format_tool_button_text("Single") == "Single"
    assert format_tool_button_text("Already\nStacked") == "Already\nStacked"

    # AnnolidLabelListWidget: iteration, checkState signal, bulk multi-select toggle.
    label_list = AnnolidLabelListWidget()
    s1 = Shape(label="mouse_1", shape_type="polygon")
    s2 = Shape(label="mouse_2", shape_type="polygon")
    item1 = AnnolidLabelListItem("mouse_1", s1)
    item2 = AnnolidLabelListItem("mouse_2", s2)
    for item in (item1, item2):
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.Checked)
        label_list.addItem(item)

    assert list(label_list) == [item1, item2]
    assert item1.shape() is s1

    visibility_events: list[tuple[object, bool]] = []
    label_list.shapeVisibilityChanged.connect(
        lambda shape, vis: visibility_events.append((shape, vis))
    )
    item1.setSelected(True)
    item2.setSelected(True)
    item1.setCheckState(QtCore.Qt.Unchecked)
    assert (s1, False) in visibility_events
    assert (s2, False) in visibility_events
    assert item2.checkState() == QtCore.Qt.Unchecked

    # Changing display text does not emit a spurious visibility event.
    prev_len = len(visibility_events)
    item1.setText("mouse_1 (edited)")
    assert len(visibility_events) == prev_len

    # AnnolidUniqLabelListWidget: create/find/setItemLabel and debug log on bad RGB.
    uniq = AnnolidUniqLabelListWidget()
    u_item = uniq.createItemFromLabel("grooming")
    uniq.addItem(u_item)
    assert uniq.findItemByLabel("grooming") is u_item
    assert uniq.findItemByLabel("missing") is None
    uniq.setItemLabel(u_item, "grooming (3)", (12, 34, 56))
    assert u_item.text() == "grooming (3)"
    assert u_item.data(QtCore.Qt.UserRole) == "grooming"
    assert uniq.findItemByLabel("grooming") is u_item

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            uniq.setItemLabel(u_item, "grooming (4)", "not-an-rgb-tuple")
    finally:
        annolid_logger.propagate = prev_propagate
    assert u_item.text() == "grooming (4)"
    assert any(
        "Failed updating label list item foreground color" in rec.getMessage()
        for rec in caplog.records
    )

    # AnnolidToolBar + AnnolidToolButton stacked action wiring.
    sig = inspect.signature(AnnolidToolBar.add_stacked_action)
    assert sig.parameters["icon_size"].default is None

    toolbar = AnnolidToolBar("TestTools")
    action = QtWidgets.QAction("&Open Video", toolbar)
    action.setIcon(QtGui.QIcon())
    widget_action = toolbar.add_stacked_action(
        action, "Open\nVideo", width=80, min_height=70
    )
    assert widget_action is not None
    assert action.text() == "&Open Video"
    assert action.iconText() == "Open\nVideo"
    buttons = toolbar.findChildren(AnnolidToolButton)
    assert len(buttons) == 1
    assert buttons[0].defaultAction() is action
    assert buttons[0].sizeHint().height() > 0

    label_list.close()
    uniq.close()
    toolbar.close()


def test_window_base_composed_mixins_and_contracts(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = qapp
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.shape import Shape
    from annolid.gui.window_base import AnnolidLabelListItem, AnnolidWindowBase

    window = AnnolidWindowBase(config={"validate_label": "exact", "labels": ["mouse"]})
    try:
        # Layout mixin initialized actions, shortcuts, docks, zoom widget.
        assert window.actions.save.shortcut().toString()
        assert window.zoomWidget.value() == 100
        assert window.validateLabel("mouse") is True
        assert window.validateLabel("cat") is False
        assert window.validateLabel("   ") is False

        # State mixin remLabels uses object identity & shapeSelectionChanged syncs actions.
        s1 = Shape(label="mouse", shape_type="polygon")
        s2 = Shape(label="mouse", shape_type="polygon")
        window.labelList.addItem(AnnolidLabelListItem("mouse", s1))
        window.labelList.addItem(AnnolidLabelListItem("mouse", s2))
        window.shapeSelectionChanged([s1])
        assert window.actions.editLabel.isEnabled() is True
        assert window.actions.deleteShapes.isEnabled() is True
        window.remLabels([s1])
        assert window.labelList.count() == 1
        assert window.labelList.item(0).shape() is s2

        # Discard single-prompt invariant on mayContinue().
        window.dirty = True
        window.actions.save.setEnabled(True)
        prompts = {"count": 0}

        def _discard(*_a, **_kw):
            prompts["count"] += 1
            return QtWidgets.QMessageBox.Discard

        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _discard)
        assert window.mayContinue() is True
        assert window.dirty is False
        assert window.actions.save.isEnabled() is False
        assert window.mayContinue() is True
        assert prompts["count"] == 1
        assert window.closeFile() is None
    finally:
        window.close()


def test_annotation_shape_loader_helpers_hydration_and_tracking(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.gui.mixins import annotation_shape_loader as loader
    from annolid.utils.logger import logger as annolid_logger

    # Materialize shapes with point_labels, shared topology IDs, flags, and empty skip.
    shapes = loader.materialize_label_shapes(
        [
            {
                "label": "mouse_1",
                "points": [[1.0, 2.0], [10.0, 2.0], [10.0, 12.0]],
                "shape_type": "polygon",
                "point_labels": [1, 0],
                "shared_vertex_ids": ["v0", "v1"],
                "shared_edge_ids": ["e0"],
                "flags": {"occluded": True},
                "other_data": {"region_id": "r1"},
                "locked": True,
                "visible": False,
            },
            {
                "label": "empty_shape",
                "points": [],
                "shape_type": "polygon",
            },
        ],
        label_flags={"^mouse": ["grooming", "occluded"]},
    )
    assert len(shapes) == 1
    poly = shapes[0]
    assert poly.label == "mouse_1"
    assert poly.is_locked() is True
    assert poly.visible is False
    assert poly.flags == {"grooming": False, "occluded": True}
    assert poly.other_data == {"region_id": "r1"}
    assert poly.shared_vertex_ids == ["v0", "v1", ""]
    assert poly.shared_edge_ids == ["e0", "", ""]
    assert getattr(poly, "_has_explicit_point_labels", False) is True

    # AnnotationStore NDJSON payload hydration skips malformed shapes and keeps extra keys.
    candidate = tmp_path / "trial_000000007.json"
    record = {
        "frame": 7,
        "version": "1.6.4",
        "imagePath": "trial_000000007.png",
        "imageWidth": 320,
        "imageHeight": 240,
        "caption": "grooming bout",
        "flags": {"grooming": True},
        "otherData": {"source": "store"},
        "custom_extra": 42,
        "shapes": [
            {
                "label": "mouse_1",
                "points": [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]],
                "shape_type": "polygon",
                "flags": {},
            },
            "not-a-dict",
        ],
    }
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            lf = loader.build_store_backed_label_file(record, candidate, frame_number=7)
    finally:
        annolid_logger.propagate = prev_propagate

    assert len(lf.shapes) == 1
    assert lf.shapes[0]["label"] == "mouse_1"
    assert lf.flags == {"grooming": True}
    assert lf.otherData == {"source": "store", "custom_extra": 42}
    assert lf.get_caption() == "grooming bout"

    # Tracking row normalization & fast bbox shape helper.
    row_no_bbox = loader.normalize_tracking_row({"frame_number": 0, "groom": 1.0})
    assert row_no_bbox["instance_name"] == "groom"
    rect = loader.build_fast_tracking_bbox_shape(
        {"instance_name": "mouse", "tracking_id": 3, "x1": 1, "y1": 2, "x2": 9, "y2": 8}
    )
    assert rect is not None
    assert rect.label == "mouse_3"
    assert rect.shape_type == "rectangle"
    assert (
        loader.build_fast_tracking_bbox_shape({"x1": -1, "y1": 0, "x2": 5, "y2": 5})
        is None
    )

    # Sparse frame search & canonical generated path helpers.
    assert loader.nearest_frame_at_or_before(10, [0, 5, 10, 20]) == 10
    assert loader.nearest_frame_at_or_before(9, [0, 5, 10, 20]) == 5
    assert loader.nearest_frame_at_or_before(2, [5, 10]) is None
    assert loader.generated_store_candidate_path(tmp_path / "clip", 12) == (
        tmp_path / "clip" / "clip_000000012.json"
    )


def test_zone_overlay_and_brain3d_extracted_mixins_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.mixins.annotation_brain3d_mixin import AnnotationBrain3DMixin
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.shape import Shape
    from annolid.postprocessing.zone_schema import build_zone_shape

    class _Host(AnnotationLoadingMixin):
        def __init__(self) -> None:
            self._config: dict[str, Any] = {"label_flags": {}}
            self.canvas = SimpleNamespace(shapes=[])
            self.zone_path = None
            self.video_file = None
            self.filename = None
            self.otherData: dict[str, Any] = {}
            self.frame_number = 0

    host = _Host()
    frame_png = tmp_path / "vid_000000000.png"
    frame_png.write_bytes(b"")
    frame_json = frame_png.with_suffix(".json")
    frame_json.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "north_zone",
                        [[0, 0], [20, 0], [20, 20], [0, 20]],
                        zone_kind="chamber",
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    zones = host._persistent_zone_shapes_for_frame(frame_png)
    assert [z.label for z in zones] == ["north_zone"]

    # Cache invalidation detects updated zone JSON even within same directory.
    frame_json.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "south_zone",
                        [[2, 2], [18, 2], [18, 18], [2, 18]],
                        zone_kind="chamber",
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    host._invalidate_zone_overlay_cache(tmp_path)
    zones_after = host._persistent_zone_shapes_for_frame(frame_png)
    assert [z.label for z in zones_after] == ["south_zone"]

    # Brain 3D mixin helpers work cleanly both standalone and via AnnotationLoadingMixin.
    poly = Shape(label="hippocampus", shape_type="polygon")
    for x, y in ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0)):
        poly.addPoint(QtCore.QPointF(x, y))
    poly.close()
    poly.other_data = {"polygon_edit": {"region_id": "hippocampus|1|"}}
    assert (
        AnnotationBrain3DMixin._brain3d_region_id_from_shape(poly) == "hippocampus|1|"
    )
    sig1 = AnnotationBrain3DMixin._brain3d_polygon_signature([poly])
    assert isinstance(sig1, str) and len(sig1) == 64
    cfg = host._brain3d_config_from_overrides(
        {"point_count": 32, "coronal_plane_count": 5}
    )
    assert cfg.point_count == 32
    assert cfg.coronal_plane_count == 5
