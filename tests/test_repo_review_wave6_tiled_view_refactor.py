"""Wave 6B regression tests: TiledImageView decomposition and compatibility invariants."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qtpy import QtCore, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDGETS_DIR = REPO_ROOT / "annolid" / "gui" / "widgets"

TILED_NEW_MODULES: tuple[Path, ...] = (
    WIDGETS_DIR / "tiled_raster_overlay.py",
    WIDGETS_DIR / "tiled_polygon_interaction.py",
    WIDGETS_DIR / "tiled_viewport_tiles.py",
)

TILED_ALL_MODULES: tuple[Path, ...] = (
    WIDGETS_DIR / "tiled_image_view.py",
    WIDGETS_DIR / "tiled_raster_overlay.py",
    WIDGETS_DIR / "tiled_polygon_interaction.py",
    WIDGETS_DIR / "tiled_viewport_tiles.py",
    WIDGETS_DIR / "tiled_overlay_geometry.py",
    WIDGETS_DIR / "tiled_graphics_items.py",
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


def _ensure_qapp() -> QtWidgets.QApplication:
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


class _FakePyramidBackend:
    """In-memory multi-level LargeImageBackend stub for headless Qt tests."""

    name = "fake_pyramid"

    def __init__(
        self,
        width: int = 256,
        height: int = 128,
        *,
        levels: int = 1,
        pages: int = 1,
        fill_value: int = 42,
        label_array: np.ndarray | None = None,
    ) -> None:
        self._width = int(width)
        self._height = int(height)
        self._levels = max(1, int(levels))
        self._pages = max(1, int(pages))
        self._current_page = 0
        self._fill_value = int(fill_value)
        self._label_array = label_array

    def get_level_count(self) -> int:
        return self._levels

    def get_level_shape(self, level: int) -> tuple[int, int]:
        factor = 2 ** max(0, int(level))
        return max(1, self._width // factor), max(1, self._height // factor)

    def get_level_downsample(self, level: int) -> float:
        return float(2 ** max(0, int(level)))

    def get_page_count(self) -> int:
        return self._pages

    def get_current_page(self) -> int:
        return self._current_page

    def set_page(self, page: int) -> None:
        page_idx = int(page)
        if page_idx < 0 or page_idx >= self._pages:
            raise ValueError(f"Page out of range: {page_idx}")
        self._current_page = page_idx

    def get_thumbnail(self, max_size: int = 2048) -> np.ndarray:
        h = min(self._height, max_size)
        w = min(self._width, max_size)
        return np.full((h, w, 3), self._fill_value, dtype=np.uint8)

    def read_region(
        self, x: int, y: int, width: int, height: int, level: int = 0
    ) -> np.ndarray:
        lvl_w, lvl_h = self.get_level_shape(level)
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(lvl_w, x0 + int(width))
        y1 = min(lvl_h, y0 + int(height))
        rw = max(1, x1 - x0)
        rh = max(1, y1 - y0)
        if self._label_array is not None:
            return self._label_array[y0 : y0 + rh, x0 : x0 + rw].copy()
        val = (self._fill_value + self._current_page * 10) % 256
        return np.full((rh, rw, 3), val, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. Structural, LOC, __all__, AST & import boundary invariants
# ---------------------------------------------------------------------------


def test_tiled_image_view_loc_reduction_and_mixin_composition() -> None:
    from annolid.gui.mixins.shared_polygon_edit_mixin import SharedPolygonEditMixin
    from annolid.gui.widgets.canvas_overlays import BehaviorOverlayMixin
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.gui.widgets.tiled_polygon_interaction import (
        TiledPolygonInteractionMixin,
    )
    from annolid.gui.widgets.tiled_raster_overlay import TiledRasterOverlayMixin
    from annolid.gui.widgets.tiled_viewport_tiles import TiledViewportTilesMixin

    tiled_view_path = WIDGETS_DIR / "tiled_image_view.py"
    line_count = len(tiled_view_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 2200, (
        f"Expected tiled_image_view.py < 2200 LOC after refactor, got {line_count}"
    )

    assert issubclass(TiledImageView, TiledRasterOverlayMixin)
    assert issubclass(TiledImageView, TiledPolygonInteractionMixin)
    assert issubclass(TiledImageView, TiledViewportTilesMixin)
    assert issubclass(TiledImageView, BehaviorOverlayMixin)
    assert issubclass(TiledImageView, SharedPolygonEditMixin)
    assert issubclass(TiledImageView, QtWidgets.QGraphicsView)


def test_new_tiled_modules_define_sorted_literal_all_and_reexports() -> None:
    from annolid.gui.widgets import (
        tiled_graphics_items,
        tiled_image_view,
        tiled_overlay_geometry,
        tiled_polygon_interaction,
        tiled_raster_overlay,
        tiled_viewport_tiles,
    )

    module_pairs = (
        (WIDGETS_DIR / "tiled_raster_overlay.py", tiled_raster_overlay),
        (WIDGETS_DIR / "tiled_polygon_interaction.py", tiled_polygon_interaction),
        (WIDGETS_DIR / "tiled_viewport_tiles.py", tiled_viewport_tiles),
        (WIDGETS_DIR / "tiled_overlay_geometry.py", tiled_overlay_geometry),
        (WIDGETS_DIR / "tiled_graphics_items.py", tiled_graphics_items),
    )
    for path, module_obj in module_pairs:
        exported = _assert_sorted_literal_all(path, module_obj)
        assert exported, f"{path} __all__ must not be empty"

    for symbol in (
        "TiledRasterOverlayMixin",
        "TiledPolygonInteractionMixin",
        "TiledViewportTilesMixin",
        "CURSOR_DEFAULT",
        "CURSOR_POINT",
        "CURSOR_DRAW",
        "CURSOR_MOVE",
        "CURSOR_GRAB",
        "TileKey",
        "TileCache",
        "_ShapeGraphicsItem",
        "_RasterOverlayRuntime",
        "_LandmarkPairItem",
        "_LandmarkPairEndpointItem",
        "_opt_float",
        "_opt_int",
    ):
        assert hasattr(tiled_image_view, symbol), (
            f"tiled_image_view must preserve export {symbol!r}"
        )


def test_zero_broad_silent_except_pass_in_tiled_modules() -> None:
    offenders: list[str] = []
    for path in TILED_ALL_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"Exception", "BaseException"}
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
    assert offenders == [], f"Found broad silent except-pass handlers: {offenders}"


def test_zero_forbidden_eager_top_level_imports_in_tiled_modules() -> None:
    offenders: list[str] = []
    for path in TILED_ALL_MODULES:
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
# 2. Public contract, signals & async_load=True preservation
# ---------------------------------------------------------------------------


def test_tiled_image_view_preserves_key_methods_signals_and_async_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    expected_signals = (
        "overlayLandmarkPairSelected",
        "selectionChanged",
        "vertexSelected",
        "shapeMoved",
        "newShape",
        "drawingPolygon",
    )
    for sig_name in expected_signals:
        assert hasattr(TiledImageView, sig_name), f"Missing signal {sig_name!r}"

    assert TiledImageView.CREATE == 0
    assert TiledImageView.EDIT == 1

    expected_methods = (
        "set_host_window",
        "set_backend",
        "clear",
        "content_size",
        "viewport_state",
        "apply_viewport_state",
        "set_zoom_percent",
        "fit_to_window",
        "fit_to_width",
        "fit_to_selection",
        "visible_tile_keys",
        "refresh_visible_tiles",
        "tile_scheduler_stats",
        "debug_status_text",
        "set_label_layer",
        "clear_label_layer",
        "label_value_at",
        "label_overlay_state",
        "set_raster_overlay_layers",
        "clear_raster_overlay_layers",
        "set_raster_overlay_layer_visible",
        "set_raster_overlay_layer_opacity",
        "set_raster_overlay_layer_transform",
        "set_raster_overlay_arrow_mode",
        "raster_overlay_layers_state",
        "set_shapes",
        "setEditing",
        "drawing",
        "editing",
        "finalise",
        "undoLastLine",
        "undoLastPoint",
        "removeSelectedPoint",
        "setShapeVisible",
        "selectAllVisibleShapes",
        "selectNeighborShape",
        "canStartAdjoiningPolygon",
        "canStartSharedBoundaryReshape",
        "startSharedBoundaryReshape",
    )
    for method_name in expected_methods:
        assert callable(getattr(TiledImageView, method_name, None)), (
            f"Missing callable {method_name!r} on TiledImageView"
        )

    view = TiledImageView(tile_size=128)
    try:
        assert view._tile_scheduler._async_load is True
        assert view._label_tile_scheduler._async_load is True
        view.set_backend(_FakePyramidBackend(256, 128))
        assert view._tile_scheduler._async_load is True
        assert view.content_size() == (256, 128)
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 3. Headless offscreen Qt functional tests for each extracted subsystem
# ---------------------------------------------------------------------------


def test_tiled_image_view_raster_and_label_overlay_management(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    base = _FakePyramidBackend(128, 128, pages=2, fill_value=20)
    ov_a = _FakePyramidBackend(128, 128, pages=2, fill_value=100)
    ov_b = _FakePyramidBackend(128, 128, pages=1, fill_value=180)
    label_arr = np.zeros((128, 128), dtype=np.uint16)
    label_arr[16:48, 24:56] = 7
    label_backend = _FakePyramidBackend(128, 128, label_array=label_arr)

    view = TiledImageView(tile_size=128)
    view.resize(300, 300)
    try:
        view.set_backend(base)
        view.set_raster_overlay_layers(
            [
                {
                    "id": "layer_b",
                    "name": "Layer B",
                    "backend": ov_b,
                    "source_path": str(tmp_path / "b.tif"),
                    "visible": True,
                    "opacity": 0.8,
                    "z_index": 20.0,
                },
                {
                    "id": "layer_a",
                    "name": "Layer A",
                    "backend": ov_a,
                    "source_path": str(tmp_path / "a.tif"),
                    "visible": True,
                    "opacity": 0.5,
                    "z_index": 10.0,
                },
            ]
        )

        # Ordered by z_index, with async schedulers enabled.
        state = view.raster_overlay_layers_state()
        assert [layer["id"] for layer in state] == ["layer_a", "layer_b"]
        assert view._raster_overlay_layers["layer_a"].tile_scheduler._async_load is True

        assert view.set_raster_overlay_layer_name("layer_a", "Renamed A") is True
        assert view.set_raster_overlay_layer_opacity("layer_a", 0.25) is True
        assert view.set_raster_overlay_layer_z_index("layer_a", 30.0) is True
        assert (
            view.set_raster_overlay_layer_transform(
                "layer_a", tx=12.0, ty=-4.0, sx=1.5, sy=1.25, rotation_deg=15.0
            )
            is True
        )
        assert view.set_raster_overlay_layer_page("layer_a", 1) is True
        assert view.set_raster_overlay_layer_visible("layer_b", False) is True
        assert view.set_base_raster_visible(False) is True
        assert view.base_raster_visible() is False

        updated_state = view.raster_overlay_layers_state()
        assert [layer["id"] for layer in updated_state] == ["layer_b", "layer_a"]
        layer_a = updated_state[1]
        assert layer_a["name"] == "Renamed A"
        assert layer_a["opacity"] == pytest.approx(0.25)
        assert layer_a["tx"] == pytest.approx(12.0)
        assert layer_a["ty"] == pytest.approx(-4.0)
        assert layer_a["sx"] == pytest.approx(1.5)
        assert layer_a["sy"] == pytest.approx(1.25)
        assert layer_a["rotation_deg"] == pytest.approx(15.0)
        assert layer_a["page_index"] == 1

        # Page sync updates matching multi-page overlays only.
        view.sync_raster_overlay_pages(base_page=0, base_page_count=2)
        assert view._raster_overlay_layers["layer_a"].page_index == 0
        assert view._raster_overlay_layers["layer_b"].page_index == 0

        # Arrow mode toggle & handle geometry helpers.
        view.set_raster_overlay_arrow_mode(True)
        handles = view._raster_overlay_arrow_handles(
            view._raster_overlay_layers["layer_a"]
        )
        assert {"top", "bottom", "left", "right", "nw", "ne", "sw", "se", "rotate"} <= (
            set(handles)
        )
        view.set_raster_overlay_arrow_mode(False)

        assert view.remove_raster_overlay_layer("layer_b") is True
        assert [layer["id"] for layer in view.raster_overlay_layers_state()] == [
            "layer_a"
        ]
        view.clear_raster_overlay_layers()
        assert view.raster_overlay_layers_state() == []

        # Label overlay management & pixel query.
        view.set_label_layer(
            label_backend,
            opacity=0.6,
            mapping={7: {"name": "hippocampus"}},
            source_path=str(tmp_path / "labels.tif"),
        )
        assert view.label_layer_backend() is label_backend
        assert view.label_layer_visible() is True
        assert view.label_value_at(QtCore.QPointF(30.0, 20.0)) == 7
        assert view.label_value_at(QtCore.QPointF(5.0, 5.0)) == 0
        assert view.label_value_at(QtCore.QPointF(-2.0, 20.0)) is None

        view.set_selected_label_value(7)
        assert view.selected_label_value() == 7
        view.set_label_layer_opacity(0.3)
        view.set_label_layer_visible(False)
        assert view.label_layer_visible() is False
        assert view.label_overlay_state()["opacity"] == pytest.approx(0.3)
        view.clear_label_layer()
        assert view.label_layer_backend() is None
    finally:
        view.close()


def test_tiled_image_view_polygon_interaction_drawing_and_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    view = TiledImageView(tile_size=128)
    view.resize(400, 400)
    new_shape_signals: list[bool] = []
    selection_signals: list[int] = []
    vertex_signals: list[bool] = []
    view.newShape.connect(lambda: new_shape_signals.append(True))
    view.selectionChanged.connect(lambda shapes: selection_signals.append(len(shapes)))
    view.vertexSelected.connect(lambda selected: vertex_signals.append(bool(selected)))

    try:
        view.set_backend(_FakePyramidBackend(200, 200))
        view.set_zoom_percent(100)

        # Drawing mode -> build polygon, preview, snap, finalise, setLastLabel.
        view.setEditing(False)
        assert view.drawing() is True
        assert view.editing() is False
        view.createMode = "polygon"
        poly = Shape(shape_type="polygon")
        poly.addPoint(QtCore.QPointF(20.0, 20.0))
        poly.addPoint(QtCore.QPointF(80.0, 20.0))
        poly.addPoint(QtCore.QPointF(80.0, 80.0))
        poly.addPoint(QtCore.QPointF(20.0, 80.0))
        view.current = poly
        view._update_drawing_preview(QtCore.QPointF(21.0, 21.0))
        assert view._polygon_close_target(QtCore.QPointF(21.0, 21.0)) is not None

        view.finalise()
        assert len(new_shape_signals) == 1
        assert len(view._shapes) == 1
        labeled = view.setLastLabel("cell_a", {"verified": True})
        assert labeled[0].label == "cell_a"

        # Add a second polygon to test selection, neighbor navigation, vertex removal & visibility.
        poly2 = Shape(label="cell_b", shape_type="polygon")
        for x, y in ((120.0, 20.0), (170.0, 20.0), (170.0, 80.0), (120.0, 80.0)):
            poly2.addPoint(QtCore.QPointF(x, y))
        poly2.close()
        view.set_shapes([view._shapes[0], poly2])
        view.setEditing(True)
        assert view.editing() is True

        all_visible = view.selectAllVisibleShapes()
        assert len(all_visible) == 2
        view.set_selected_shapes([view._shapes[0]])
        neighbor = view.selectNeighborShape("right")
        assert neighbor is poly2

        view._set_selected_vertex(poly2, 1)
        assert view.selectedVertex() is True
        assert view.removeSelectedPoint() is True
        assert len(poly2.points) == 3

        assert view._bounded_move_selected_shapes(QtCore.QPointF(5.0, 10.0)) is True
        view.setShapeVisible(poly2, False)
        assert poly2.visible is False
        assert poly2 not in view.selectedShapes

        # Undo last line pops the last committed shape when not drawing.
        view.undoLastLine()
        assert len(view._shapes) == 1
        assert selection_signals
        assert any(vertex_signals)
    finally:
        view.close()


def test_tiled_image_view_viewport_transforms_and_tile_scheduling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    backend = _FakePyramidBackend(1024, 1024, levels=3, fill_value=90)
    view = TiledImageView(tile_size=256)
    view.resize(400, 400)
    try:
        view.set_backend(backend)
        view.set_zoom_percent(100)
        assert view.current_scale() == pytest.approx(1.0, abs=1e-3)
        assert view._select_level() == 0

        view.set_zoom_percent(20)
        assert view._select_level() >= 1

        state = view.viewport_state()
        assert state["fit_mode"] == "manual"
        assert state["zoom_percent"] == 20

        view.fit_to_width()
        assert view.viewport_state()["fit_mode"] == "fit_width"

        view.apply_viewport_state(
            {
                "fit_mode": "manual",
                "zoom_percent": 100,
                "center_x": 512.0,
                "center_y": 512.0,
            }
        )
        assert view.current_scale() == pytest.approx(1.0, abs=1e-3)
        visible_keys = view.visible_tile_keys(level=0)
        assert visible_keys
        pos, transform = view._tile_scene_metrics(backend, visible_keys[0])
        assert isinstance(pos, QtCore.QPointF)
        assert transform.m11() == pytest.approx(1.0)

        target_shape = Shape(label="roi", shape_type="polygon")
        for x, y in ((100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)):
            target_shape.addPoint(QtCore.QPointF(x, y))
        target_shape.close()
        assert view.fit_to_selection([target_shape]) is True

        stats = view.tile_scheduler_stats()
        assert {"raster", "label", "raster_overlays"} == set(stats)
        debug_text = view.debug_status_text()
        assert "backend=fake_pyramid" in debug_text

        view.clear()
        assert view.backend is None
        assert view.content_size() == (0, 0)
    finally:
        view.close()


def test_tiled_image_view_error_guards_log_debug_without_crashing(
    caplog: pytest.LogCaptureFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.utils.logger import logger as annolid_logger

    class _FailingHost:
        def _syncLargeImageDocument(self) -> None:
            raise RuntimeError("host sync failed")

    class _FailingPageBackend(_FakePyramidBackend):
        def set_page(self, _page: int) -> None:
            raise RuntimeError("page switch failed")

    view = TiledImageView(tile_size=128)
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        view.set_host_window(_FailingHost())
        view.set_backend(_FakePyramidBackend(128, 128))
        view.set_raster_overlay_layers(
            [
                {
                    "id": "bad_ov",
                    "name": "Bad Overlay",
                    "backend": _FailingPageBackend(128, 128, pages=2),
                    "source_path": str(tmp_path / "bad.tif"),
                }
            ]
        )
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            assert view.set_raster_overlay_layer_page("bad_ov", 1) is False
            view._notify_host_large_image_document_changed()
    finally:
        annolid_logger.propagate = prev_propagate
        view.close()

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed setting page 1 for raster overlay bad_ov" in messages
    assert "Failed notifying host of large-image document change" in messages
