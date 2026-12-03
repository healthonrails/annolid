"""Wave 7B regression tests: window_base and annotation_loading_mixin decomposition."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qtpy import QtCore, QtGui, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = REPO_ROOT / "annolid" / "gui"
MIXINS_DIR = GUI_DIR / "mixins"

WAVE7B_TARGET_FILES: tuple[Path, ...] = (
    GUI_DIR / "window_base.py",
    GUI_DIR / "window_widgets.py",
    GUI_DIR / "window_layout_mixin.py",
    GUI_DIR / "window_state_mixin.py",
    MIXINS_DIR / "annotation_loading_mixin.py",
    MIXINS_DIR / "annotation_zone_overlay_mixin.py",
    MIXINS_DIR / "annotation_brain3d_mixin.py",
    MIXINS_DIR / "annotation_shape_loader.py",
)

FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES: tuple[str, ...] = (
    "pandas",
    "matplotlib",
    "annolid.core.agent",
    "torch",
    "torchvision",
    "ultralytics",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "onnxruntime",
    "transformers",
    "diffusers",
    "lancedb",
    "fitz",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "sounddevice",
    "librosa",
    "pyvips",
    "openslide",
    "ffpyplayer",
)


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> list[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )
    return literals


# ---------------------------------------------------------------------------
# 1. Decomposition invariants: __all__, re-export parity, LOC budgets
# ---------------------------------------------------------------------------


def test_wave7b_sorted_all_reexport_parity_and_loc_reductions() -> None:
    from annolid.gui import (
        window_base,
        window_layout_mixin,
        window_state_mixin,
        window_widgets,
    )
    from annolid.gui.mixins import (
        annotation_brain3d_mixin,
        annotation_loading_mixin,
        annotation_shape_loader,
        annotation_zone_overlay_mixin,
    )

    widget_exports = _assert_sorted_literal_all(
        GUI_DIR / "window_widgets.py", window_widgets
    )
    layout_exports = _assert_sorted_literal_all(
        GUI_DIR / "window_layout_mixin.py", window_layout_mixin
    )
    state_exports = _assert_sorted_literal_all(
        GUI_DIR / "window_state_mixin.py", window_state_mixin
    )
    _assert_sorted_literal_all(GUI_DIR / "window_base.py", window_base)

    for symbol in widget_exports:
        assert getattr(window_base, symbol) is getattr(window_widgets, symbol), (
            f"window_base.{symbol} must re-export window_widgets.{symbol}"
        )
    for symbol in layout_exports:
        assert getattr(window_base, symbol) is getattr(window_layout_mixin, symbol)
    for symbol in state_exports:
        assert getattr(window_base, symbol) is getattr(window_state_mixin, symbol)

    assert window_base.MainWindow is window_base.AnnolidWindowBase
    assert window_base.ToolBar is window_widgets.AnnolidToolBar
    assert window_base.LabelListWidgetItem is window_widgets.AnnolidLabelListItem
    assert issubclass(
        window_base.AnnolidWindowBase, window_layout_mixin.WindowLayoutMixin
    )
    assert issubclass(
        window_base.AnnolidWindowBase, window_state_mixin.WindowStateMixin
    )

    zone_exports = _assert_sorted_literal_all(
        MIXINS_DIR / "annotation_zone_overlay_mixin.py",
        annotation_zone_overlay_mixin,
    )
    brain3d_exports = _assert_sorted_literal_all(
        MIXINS_DIR / "annotation_brain3d_mixin.py",
        annotation_brain3d_mixin,
    )
    shape_loader_exports = _assert_sorted_literal_all(
        MIXINS_DIR / "annotation_shape_loader.py",
        annotation_shape_loader,
    )
    _assert_sorted_literal_all(
        MIXINS_DIR / "annotation_loading_mixin.py",
        annotation_loading_mixin,
    )

    for symbol in zone_exports:
        assert getattr(annotation_loading_mixin, symbol) is getattr(
            annotation_zone_overlay_mixin, symbol
        )
    for symbol in brain3d_exports:
        assert getattr(annotation_loading_mixin, symbol) is getattr(
            annotation_brain3d_mixin, symbol
        )
    for symbol in shape_loader_exports:
        assert getattr(annotation_loading_mixin, symbol) is getattr(
            annotation_shape_loader, symbol
        )
    assert issubclass(
        annotation_loading_mixin.AnnotationLoadingMixin,
        annotation_zone_overlay_mixin.AnnotationZoneOverlayMixin,
    )
    assert issubclass(
        annotation_loading_mixin.AnnotationLoadingMixin,
        annotation_brain3d_mixin.AnnotationBrain3DMixin,
    )

    window_base_loc = len(
        (GUI_DIR / "window_base.py").read_text(encoding="utf-8").splitlines()
    )
    annotation_loading_loc = len(
        (MIXINS_DIR / "annotation_loading_mixin.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert window_base_loc < 2000, (
        f"Expected window_base.py LOC < 2000, got {window_base_loc}"
    )
    assert annotation_loading_loc < 1800, (
        f"Expected annotation_loading_mixin.py LOC < 1800, got {annotation_loading_loc}"
    )


# ---------------------------------------------------------------------------
# 2. Static AST invariants: zero broad silent catches & forbidden eager imports
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_across_wave7b_files() -> None:
    offenders: list[str] = []
    for path in WAVE7B_TARGET_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = (
                node.type is None
                or (
                    isinstance(node.type, ast.Name)
                    and node.type.id in {"Exception", "BaseException"}
                )
                or (
                    isinstance(node.type, ast.Tuple)
                    and any(
                        isinstance(elt, ast.Name)
                        and elt.id in {"Exception", "BaseException"}
                        for elt in node.type.elts
                    )
                )
            )
            is_silent_body = len(node.body) == 1 and (
                isinstance(node.body[0], ast.Pass)
                or (
                    isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is Ellipsis
                )
            )
            if is_broad and is_silent_body:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Found broad silent except-pass: {offenders}"


def test_zero_forbidden_eager_top_level_imports_across_wave7b_files() -> None:
    offenders: list[str] = []
    for path in WAVE7B_TARGET_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES):
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_TOP_LEVEL_IMPORT_PREFIXES):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.module}")
    assert offenders == [], f"Found forbidden eager top-level imports: {offenders}"


# ---------------------------------------------------------------------------
# 3. Lean-install import safety for all touched and newly created modules
# ---------------------------------------------------------------------------


def test_wave7b_modules_import_cleanly_without_optional_extras(tmp_path: Path) -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "pandas", "matplotlib", "torch", "torchvision", "torchaudio",
            "ultralytics", "scipy", "sklearn", "skimage", "h5py",
            "gdown", "tensorboard", "openai", "anthropic",
            "lancedb", "pyarrow", "tantivy", "fitz",
            "pyvips", "openslide", "ffpyplayer", "onnxruntime",
            "transformers", "diffusers", "accelerate", "safetensors",
            "sounddevice", "librosa", "numba", "pocket_tts",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(
                        f"Blocked optional dep: {fullname}", name=fullname
                    )
                return None

        sys.meta_path.insert(0, Blocker())

        targets = [
            "annolid.gui.window_widgets",
            "annolid.gui.window_layout_mixin",
            "annolid.gui.window_state_mixin",
            "annolid.gui.window_base",
            "annolid.gui.mixins.annotation_shape_loader",
            "annolid.gui.mixins.annotation_zone_overlay_mixin",
            "annolid.gui.mixins.annotation_brain3d_mixin",
            "annolid.gui.mixins.annotation_loading_mixin",
        ]
        for mod in targets:
            importlib.import_module(mod)
        print("WAVE7B_LEAN_IMPORT_OK")
        """
    )
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE7B_LEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Headless Qt smoke tests for extracted window widgets & AnnolidWindowBase
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. Extracted annotation_shape_loader, zone overlay, and Brain 3D smoke tests
# ---------------------------------------------------------------------------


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
