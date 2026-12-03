"""Wave 4D regression tests: viewer helper extractions and core GUI silent-catch triage."""

from __future__ import annotations

import ast
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qtpy import QtCore

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE4D_TARGET_FILES: tuple[Path, ...] = (
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_user_state.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_viewer_impl.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "tiled_overlay_geometry.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "tiled_image_view.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_manager.py",
    REPO_ROOT / "annolid" / "gui" / "window_base.py",
    REPO_ROOT / "annolid" / "gui" / "controllers" / "menu.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "label_panel_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "shape_editing_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "settings_timeline_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "frame_playback_mixin.py",
)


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
# 1. AST invariants across all 11 Wave 4D files
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_across_all_11_gui_files() -> None:
    offenders: list[str] = []
    for path in WAVE4D_TARGET_FILES:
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
    assert offenders == [], f"Found remaining broad silent except-pass: {offenders}"


def test_zero_forbidden_eager_top_level_imports_across_all_11_gui_files() -> None:
    forbidden_prefixes = (
        "pandas",
        "matplotlib",
        "annolid.core.agent",
        "torch",
        "torchvision",
        "ultralytics",
        "scipy",
        "sklearn",
        "skimage",
    )
    offenders: list[str] = []
    for path in WAVE4D_TARGET_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefixes):
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(forbidden_prefixes):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.module}")
    assert offenders == [], f"Found forbidden eager top-level imports: {offenders}"


# ---------------------------------------------------------------------------
# 2. pdf_user_state.py direct imports, __all__, re-exports, and unit tests
# ---------------------------------------------------------------------------


def test_pdf_user_state_sorted_all_and_backward_compatible_reexports() -> None:
    from annolid.gui.widgets import pdf_user_state, pdf_viewer_impl

    exported = _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_user_state.py",
        pdf_user_state,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "pdf_viewer_impl.py",
        pdf_viewer_impl,
    )
    for symbol in exported:
        assert getattr(pdf_viewer_impl, symbol) is getattr(pdf_user_state, symbol), (
            f"pdf_viewer_impl.{symbol} must re-export pdf_user_state.{symbol}"
        )


def test_pdf_user_state_helpers_roundtrip_and_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.gui.widgets import pdf_user_state

    monkeypatch.setenv("HOME", str(tmp_path))
    state_dir = tmp_path / "pdf_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pdf_user_state, "pdf_state_dir", lambda: state_dir)

    pdf_file = tmp_path / "sample_paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    key = pdf_user_state.pdf_state_key(pdf_file)
    assert len(key) == 32
    assert pdf_user_state.pdf_state_path(pdf_file) == state_dir / f"{key}.json"

    # Atomic save -> load -> delete round-trip.
    initial = pdf_user_state.build_keyword_highlight_state_update(
        ["mouse", "grooming"], enabled=True, auto_keywords=True
    )
    pdf_user_state.save_pdf_state(pdf_file, initial)
    loaded = pdf_user_state.load_pdf_state(pdf_file)
    assert loaded["version"] == pdf_user_state.STATE_VERSION
    assert loaded["speechKeywords"] == initial["speechKeywords"]
    assert loaded["pdf"]["path"] == str(pdf_file)

    keywords, enabled, auto_kw = pdf_user_state.extract_keyword_highlight_state(loaded)
    assert keywords == ["mouse", "grooming"]
    assert enabled is True
    assert auto_kw is True

    # Deep merge & reading position clamping.
    merged = pdf_user_state.deep_merge_pdf_state(
        {"reading": {"page": 1, "zoom": 1.25}, "keep": True},
        {"reading": {"page": 99, "rotation": 450, "zoom": 9.0}},
    )
    assert merged["keep"] is True
    page_idx, rotation, zoom = pdf_user_state.extract_reading_position(
        merged, page_count=10
    )
    assert (page_idx, rotation, zoom) == (9, 90, 3.0)

    # Invalid reading fields fall back gracefully.
    assert pdf_user_state.extract_reading_position(
        {"reading": {"page": "bad", "rotation": "x", "zoom": "nan_str"}},
        page_count=5,
    ) == (0, 0, None)

    # Bookmarks add, sort, and remove (including legacy 0-based `page` key).
    bookmarks, added = pdf_user_state.toggle_page_bookmark(
        {"bookmarks": [{"page": 4, "title": "Page 5"}]}, 2, now=100.0
    )
    assert added is True
    assert [b.get("pageNum", b.get("page", -1) + 1) for b in bookmarks] == [5, 2] or [
        b.get("pageNum") for b in bookmarks
    ] == [None, 2]
    bookmarks2, added2 = pdf_user_state.toggle_page_bookmark(
        {"bookmarks": bookmarks}, 5, now=101.0
    )
    assert added2 is False
    assert [b["pageNum"] for b in bookmarks2] == [2]

    # Notes construction & non-mutating prepend.
    note = pdf_user_state.build_note_entry(
        page_num=3,
        text="x" * 20,
        snippet="hello world",
        offset_frac=1.5,
        now=200.0,
        max_snippet_len=5,
        max_text_len=10,
    )
    assert note["pageNum"] == 3
    assert note["page"] == 2
    assert note["offsetFrac"] == 1.0
    assert note["snippet"] == "hello"
    assert note["text"] == "xxxxxxx…"
    existing_state: dict[str, object] = {"notes": [{"id": "old"}]}
    updated_notes = pdf_user_state.prepend_pdf_note(existing_state, note)
    assert [n["id"] for n in updated_notes] == [note["id"], "old"]
    assert len(existing_state["notes"]) == 1  # original list untouched

    # Reading log normalization & incoming JS state merge preservation.
    event = pdf_user_state.normalize_reading_log_event(
        {"type": "stop", "pageNum": "4", "offsetFrac": "0.25"},
        default_page_num=1,
        now=300.0,
    )
    assert event["pageNum"] == 4
    assert event["offsetFrac"] == pytest.approx(0.25)
    assert str(event["id"]).startswith("evt:")

    stopped_update = pdf_user_state.build_reading_stopped_update(
        page_num=4, offset_frac=0.6, snippet="sentence", now=301.0
    )
    assert pdf_user_state.extract_stopped_reading_anchor(
        stopped_update, fallback_page_num=1, fallback_offset=0.0
    ) == (4, pytest.approx(0.6))

    assert (
        pdf_user_state.merge_incoming_pdf_user_state(
            {"pdfKey": "wrong", "state": {}},
            expected_pdf_key=key,
            existing_state=loaded,
            reading_log=[event],
        )
        is None
    )
    merged_state, next_log = pdf_user_state.merge_incoming_pdf_user_state(
        {"pdfKey": key, "state": {"reading": {"pageNum": 4}}},
        expected_pdf_key=key,
        existing_state={**loaded, **stopped_update},
        reading_log=[event],
    ) or ({}, [])
    assert merged_state["speechKeywords"] == loaded["speechKeywords"]
    assert merged_state["readingStopped"] == stopped_update["readingStopped"]
    assert next_log == [event]

    # JS serializer escapes closing script tags safely.
    js_str = pdf_user_state.serialize_pdf_state_for_js({"note": "</script>"})
    assert js_str is not None and "</" not in js_str

    pdf_user_state.delete_pdf_state(pdf_file)
    assert pdf_user_state.load_pdf_state(pdf_file) == {}


# ---------------------------------------------------------------------------
# 3. tiled_overlay_geometry.py direct imports, __all__, re-exports, unit tests
# ---------------------------------------------------------------------------


def test_tiled_overlay_geometry_sorted_all_and_backward_compatible_reexports() -> None:
    from annolid.gui.widgets import tiled_image_view, tiled_overlay_geometry

    exported = _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "tiled_overlay_geometry.py",
        tiled_overlay_geometry,
    )
    for symbol in exported:
        assert getattr(tiled_image_view, symbol) is getattr(
            tiled_overlay_geometry, symbol
        ), f"tiled_image_view.{symbol} must re-export tiled_overlay_geometry.{symbol}"
    assert tiled_image_view._opt_float is tiled_overlay_geometry.opt_float
    assert tiled_image_view._opt_int is tiled_overlay_geometry.opt_int


def test_tiled_overlay_geometry_affine_drag_and_shape_helpers() -> None:
    from annolid.gui.widgets import tiled_overlay_geometry as geom

    assert geom.opt_float({"a": None, "b": "2.5"}, "a", 1.5) == 1.5
    assert geom.opt_float({"a": None, "b": "2.5"}, "b", 1.5) == 2.5
    assert geom.opt_int({"a": None, "b": "7"}, "a", 3) == 3
    assert geom.opt_int({"a": None, "b": "7"}, "b", 3) == 7

    bounds = geom.raster_overlay_scene_bounds(
        content_size=(200, 100), tx=10.0, ty=20.0, sx=2.0, sy=0.5
    )
    assert bounds == QtCore.QRectF(10.0, 20.0, 400.0, 50.0)
    center = geom.raster_overlay_scene_center(
        content_size=(200, 100), tx=10.0, ty=20.0, sx=2.0, sy=0.5
    )
    assert center == QtCore.QPointF(210.0, 45.0)

    # Resizing the right edge under 90-degree rotation must keep the opposite (left-center) anchor fixed.
    anchor_before = geom.overlay_scene_from_local(
        content_size=(200, 100),
        local_x=0.0,
        local_y=50.0,
        tx=10.0,
        ty=20.0,
        sx=1.0,
        sy=1.0,
        rotation_deg=90.0,
    )
    dragged = geom.compute_raster_overlay_arrow_drag_transform(
        handle="right",
        content_size=(200, 100),
        start_pos=QtCore.QPointF(100.0, 100.0),
        scene_pos=QtCore.QPointF(100.0, 150.0),
        start_tx=10.0,
        start_ty=20.0,
        start_sx=1.0,
        start_sy=1.0,
        start_rotation_deg=90.0,
    )
    assert dragged is not None
    next_tx, next_ty, next_sx, next_sy, next_rot, _ = dragged
    assert next_sx == pytest.approx(1.25)
    assert next_sy == pytest.approx(1.0)
    assert next_rot == pytest.approx(90.0)
    anchor_after = geom.overlay_scene_from_local(
        content_size=(200, 100),
        local_x=0.0,
        local_y=50.0,
        tx=next_tx,
        ty=next_ty,
        sx=next_sx,
        sy=next_sy,
        rotation_deg=next_rot,
    )
    assert math.hypot(
        anchor_after.x() - anchor_before.x(),
        anchor_after.y() - anchor_before.y(),
    ) == pytest.approx(0.0, abs=1e-6)

    # Rotate handle updates rotation cleanly; invalid handle returns None.
    rotated = geom.compute_raster_overlay_arrow_drag_transform(
        handle="rotate",
        content_size=(200, 100),
        start_pos=QtCore.QPointF(200.0, 50.0),
        scene_pos=QtCore.QPointF(100.0, 150.0),
        start_tx=0.0,
        start_ty=0.0,
        start_sx=1.0,
        start_sy=1.0,
        start_rotation_deg=0.0,
    )
    assert rotated is not None
    assert rotated[4] == pytest.approx(90.0)
    assert (
        geom.compute_raster_overlay_arrow_drag_transform(
            handle="unknown",
            content_size=(200, 100),
            start_pos=QtCore.QPointF(0.0, 0.0),
            scene_pos=QtCore.QPointF(1.0, 1.0),
            start_tx=0.0,
            start_ty=0.0,
            start_sx=1.0,
            start_sy=1.0,
            start_rotation_deg=0.0,
        )
        is None
    )

    # Tile prefetch, prioritization, pyramid level, and label coordinate mapping.
    visible = [geom.TileKey(level=0, tx=1, ty=1)]
    neighbors = geom.prefetch_tile_keys(
        visible, level_size=(1536, 1536), tile_size=512, limit=4
    )
    assert len(neighbors) == 4
    assert all(k not in visible for k in neighbors)

    prioritized = geom.prioritize_tile_keys(
        [
            geom.TileKey(level=0, tx=2, ty=2),
            geom.TileKey(level=0, tx=0, ty=0),
            geom.TileKey(level=0, tx=1, ty=1),
        ],
        center=QtCore.QPointF(768.0, 768.0),
        content_size=(1536, 1536),
        level_size=(1536, 1536),
        tile_size=512,
    )
    assert prioritized[0] == geom.TileKey(level=0, tx=1, ty=1)

    assert geom.select_pyramid_level(level_count=4, effective_scale=0.12) == 3
    assert geom.label_scene_to_level0(
        QtCore.QPointF(60.0, 35.0),
        content_size=(100, 50),
        level0_size=(200, 100),
        transform={"tx": 10.0, "ty": 10.0, "sx": 1.0, "sy": 1.0},
    ) == (100, 50)
    assert (
        geom.label_scene_to_level0(
            QtCore.QPointF(-5.0, 10.0),
            content_size=(100, 50),
            level0_size=(200, 100),
        )
        is None
    )

    # Shape hit testing, vertex snapping, and scene clamping.
    class _StubShape:
        def __init__(self, pts, *, shape_type="polygon", locked=False, visible=True):
            self.points = [QtCore.QPointF(x, y) for x, y in pts]
            self.shape_type = shape_type
            self.visible = visible
            self.other_data: dict[str, object] = {}
            self._locked = locked

        def is_locked(self) -> bool:
            return self._locked

        def nearestVertex(self, pos: QtCore.QPointF, eps: float):
            for idx, pt in enumerate(self.points):
                if QtCore.QLineF(pos, pt).length() <= eps:
                    return idx
            return None

        def nearestEdge(self, _pos: QtCore.QPointF, _eps: float):
            return None

        def containsPoint(self, pos: QtCore.QPointF) -> bool:
            return self.boundingRect().contains(pos)

        def boundingRect(self) -> QtCore.QRectF:
            xs = [p.x() for p in self.points]
            ys = [p.y() for p in self.points]
            return QtCore.QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    poly = _StubShape([(10, 10), (50, 10), (50, 50), (10, 50)])
    locked_poly = _StubShape([(100, 100), (140, 100), (140, 140)], locked=True)
    mask_shape = _StubShape([(10, 10)], shape_type="mask")
    assert geom.is_editable_shape(poly) is True
    assert geom.is_editable_shape(locked_poly) is False
    assert geom.is_selectable_shape(locked_poly) is True
    assert geom.is_selectable_shape(mask_shape) is False

    hit_shape, hit_idx, hit_kind = geom.hit_test_shapes(
        [poly, locked_poly],
        QtCore.QPointF(11.0, 11.0),
        content_size=(200, 200),
        scale=1.0,
    )
    assert (hit_shape, hit_idx, hit_kind) == (poly, 0, "vertex")

    snap = geom.nearest_shape_vertex(
        [poly, locked_poly],
        QtCore.QPointF(49.0, 11.0),
        epsilon=8.0,
        scale=1.0,
    )
    assert snap == QtCore.QPointF(50.0, 10.0)

    clamped = geom.clamp_scene_point(
        QtCore.QPointF(250.0, -5.0),
        QtCore.QRectF(0.0, 0.0, 200.0, 100.0),
        allow_outside=False,
    )
    assert clamped == QtCore.QPointF(200.0, 0.0)

    bounded_delta = geom.clamp_move_delta_to_scene(
        [poly],
        QtCore.QPointF(500.0, -50.0),
        QtCore.QRectF(0.0, 0.0, 200.0, 100.0),
        allow_outside=False,
    )
    assert bounded_delta == QtCore.QPointF(150.0, -10.0)


# ---------------------------------------------------------------------------
# 4. Runtime observability: triaged GUI guards log DEBUG without crashing
# ---------------------------------------------------------------------------


def test_triaged_gui_hotspots_log_debug_without_crashing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.gui.mixins.label_panel_mixin import LabelPanelMixin
    from annolid.gui.mixins.settings_timeline_mixin import SettingsTimelineMixin
    from annolid.utils.logger import logger as annolid_logger

    class _LabelHost(LabelPanelMixin):
        def __init__(self) -> None:
            self.canvas = SimpleNamespace(
                update=lambda: (_ for _ in ()).throw(RuntimeError("deleted canvas"))
            )
            self.large_image_view = None

    class _SettingsHost(SettingsTimelineMixin):
        def __init__(self) -> None:
            self._show_pose_edges = False
            self.settings = SimpleNamespace(
                setValue=lambda *_a, **_kw: (_ for _ in ()).throw(
                    OSError("readonly settings")
                )
            )
            self.canvas = SimpleNamespace(
                setShowPoseEdges=lambda _v: (_ for _ in ()).throw(
                    RuntimeError("deleted canvas")
                )
            )

    class _PlaybackHost(FramePlaybackMixin):
        def __init__(self) -> None:
            self._seek_status_timer = SimpleNamespace(
                stop=lambda: (_ for _ in ()).throw(RuntimeError("deleted timer"))
            )
            self._seek_status_message_active = False

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=annolid_logger.name):
            _LabelHost()._refresh_shape_views()
            _SettingsHost().toggle_pose_edges_display(True)
            _PlaybackHost()._clear_seek_status_indicator()
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed updating canvas during shape view refresh" in messages
    assert "Failed saving pose/show_edges setting" in messages
    assert "Failed stopping seek status timer" in messages
