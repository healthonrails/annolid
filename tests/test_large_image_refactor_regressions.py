from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from qtpy import QtCore, QtGui, QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_QAPP = None


def _ensure_qapp() -> QtWidgets.QApplication:
    global _QAPP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _QAPP = app
    return _QAPP


# ---------------------------------------------------------------------------
# Wave 1: Large-Image I/O Backends & Cache
# ---------------------------------------------------------------------------


def test_remove_large_image_cache_file_rejects_outside_root_symlink_and_non_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image import cache as li_cache

    cache_root = tmp_path / "cache_root"
    cache_root.mkdir()
    monkeypatch.setattr(li_cache, "large_image_cache_root", lambda: cache_root)

    outside_file = tmp_path / "victim.pyramidal.tif"
    outside_file.write_bytes(b"important")
    assert li_cache.remove_large_image_cache_file(outside_file) is False
    assert outside_file.exists()

    non_cache_inside = cache_root / "notes.txt"
    non_cache_inside.write_text("keep", encoding="utf-8")
    assert li_cache.remove_large_image_cache_file(non_cache_inside) is False
    assert non_cache_inside.exists()

    symlink_inside = cache_root / "escape.pyramidal.tif"
    symlink_inside.symlink_to(outside_file)
    assert li_cache.remove_large_image_cache_file(symlink_inside) is False
    assert outside_file.exists()

    valid_cache = cache_root / "slide_1234.pyramidal.tif"
    valid_cache.write_bytes(b"cached")
    assert li_cache.remove_large_image_cache_file(valid_cache) is True
    assert not valid_cache.exists()


def test_normalize_suffixes_rejects_non_terminal_compound_names() -> None:
    from annolid.io.large_image.common import (
        is_large_tiff_path,
        is_openslide_path,
        normalize_suffixes,
    )

    assert normalize_suffixes(Path("foo.tif.png")) == {".png", ".tif.png"}
    assert is_large_tiff_path("foo.tif.png") is False
    assert is_openslide_path("slide.svs.json") is False
    assert is_large_tiff_path("sample.ome.tiff") is True
    assert is_openslide_path("slide.svs") is True


def test_normalize_array_to_uint8_float32_overflow_and_rgba16_alpha_preservation() -> (
    None
):
    from annolid.io.large_image.common import normalize_array_to_uint8

    extreme = np.array([[-1e38, 0.0, 1e38]], dtype=np.float32)
    norm = normalize_array_to_uint8(extreme)
    assert norm.dtype == np.uint8
    assert norm.shape == (1, 3)
    assert int(norm[0, 0]) == 0
    assert int(norm[0, 2]) == 255

    rgba16 = np.zeros((4, 4, 4), dtype=np.uint16)
    rgba16[:, :, 0] = 200
    rgba16[:, :, 1] = 100
    rgba16[:, :, 2] = 50
    rgba16[:, :, 3] = 65535
    rgba8 = normalize_array_to_uint8(rgba16)
    assert rgba8.dtype == np.uint8
    assert rgba8.shape == (4, 4, 4)
    # RGB normalized independently from opaque alpha so dim 16-bit RGB isn't crushed to 0.
    assert int(rgba8[0, 0, 0]) > 200
    assert int(rgba8[0, 0, 3]) == 255


def test_load_with_pillow_preserves_16bit_and_backends_enforce_closed_guard(
    tmp_path: Path,
) -> None:
    from annolid.io.large_image.common import load_with_pillow
    from annolid.io.large_image.registry import PillowImageBackend, QtImageBackend

    _ensure_qapp()

    gray16_path = tmp_path / "gray16.png"
    arr16 = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16) * 200
    Image.fromarray(arr16).save(gray16_path)

    loaded = load_with_pillow(gray16_path)
    assert loaded.metadata is not None
    assert loaded.metadata.dtype == "uint16"
    assert not loaded.qimage.isNull()

    pil_backend = PillowImageBackend(gray16_path)
    meta = pil_backend.probe()
    assert meta is not None
    assert meta.dtype == "uint16"
    region16 = np.asarray(pil_backend.read_region(0, 0, 16, 16))
    assert region16.dtype == np.uint16
    assert np.array_equal(region16, arr16)
    pil_backend.close()
    with pytest.raises(RuntimeError):
        pil_backend.read_region(0, 0, 4, 4)

    small_rgb_path = tmp_path / "small.png"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(small_rgb_path)
    qt_backend = QtImageBackend(small_rgb_path)
    thumb = qt_backend.get_thumbnail(max_size=512)
    assert (thumb.width(), thumb.height()) == (32, 24)
    qt_backend.close()
    with pytest.raises(RuntimeError):
        qt_backend.read_region(0, 0, 4, 4)


def test_tifffile_backend_planar_edge_tile_bounds_closed_and_ome_unescape(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.io.large_image.tifffile_backend import (
        TiffFileBackend,
        _extract_physical_pixel_metadata,
    )

    planar_edge = np.arange(3 * 40 * 3, dtype=np.uint8).reshape(3, 40, 3)
    planar_path = tmp_path / "narrow_planar.tif"
    tifffile.imwrite(planar_path, planar_edge, planarconfig="separate")

    backend = TiffFileBackend(planar_path)
    assert backend.get_level_shape(0) == (3, 40)
    region = backend.read_region(0, 0, 3, 40, level=0)
    assert region.shape == (40, 3, 3)
    assert np.array_equal(region, np.moveaxis(planar_edge, 0, -1))

    with pytest.raises(IndexError):
        backend.get_level_shape(-1)
    with pytest.raises(IndexError):
        backend.read_region(0, 0, 2, 2, level=5)

    backend.close()
    with pytest.raises(RuntimeError):
        backend.read_region(0, 0, 2, 2, level=0)

    ome_xml = (
        '<OME><Image><Pixels PhysicalSizeX="0.25" PhysicalSizeXUnit="&#xB5;m" '
        'PhysicalSizeY="0.5" PhysicalSizeYUnit="&amp;um"/></Image></OME>'
    )
    px_x, px_y, unit = _extract_physical_pixel_metadata(
        SimpleNamespace(ome_metadata=ome_xml)
    )
    assert px_x == pytest.approx(0.25)
    assert px_y == pytest.approx(0.5)
    assert unit == "µm"


# ---------------------------------------------------------------------------
# Wave 2: Tiled Viewer Core & Tile Scheduler
# ---------------------------------------------------------------------------


def test_tile_scheduler_shutdown_no_sync_fallback_undrained_work_and_null_tile_rejected() -> (
    None
):
    from annolid.gui.tile_scheduler import TileRequestScheduler

    _ensure_qapp()
    cache: dict[tuple[int, int, int], QtGui.QImage] = {}
    loads: list[tuple[int, int, int]] = []

    def _loader(key):
        loads.append(key)
        if key == (0, 9, 9):
            return QtGui.QImage()
        img = QtGui.QImage(8, 8, QtGui.QImage.Format_RGBA8888)
        img.fill(QtGui.QColor(40, 80, 120, 255))
        return img

    sched = TileRequestScheduler(
        cache_get=cache.get,
        cache_put=lambda k, v: cache.__setitem__(k, v),
        load_tile=_loader,
        async_load=False,
    )
    # Null QImage must not be cached.
    res = sched.schedule([(0, 9, 9)], prime_keys={(0, 9, 9)})
    assert (0, 9, 9) not in res
    assert (0, 9, 9) not in cache

    # Mounted evicted tile skipped via skip_load_keys without reloading.
    key0 = (0, 0, 0)
    res0 = sched.schedule([key0], prime_keys={key0})
    assert key0 in res0
    loads_after_first = len(loads)
    cache.clear()
    res_skip = sched.schedule([key0], prime_keys={key0}, skip_load_keys={key0})
    assert key0 not in res_skip
    assert len(loads) == loads_after_first

    # Simulate queued completed result and verify has_undrained_work().
    sched._completed[key0] = (
        sched._generation,
        QtGui.QImage(4, 4, QtGui.QImage.Format_RGBA8888),
    )
    assert sched.has_undrained_work() is True
    drained = sched.take_completed()
    assert key0 in drained
    assert sched.has_undrained_work() is False

    # After shutdown, scheduling must not fall back to synchronous loading.
    sched.shutdown()
    loads_before_post_shutdown = len(loads)
    assert sched.schedule([(0, 1, 1)], prime_keys={(0, 1, 1)}) == {}
    assert len(loads) == loads_before_post_shutdown


def test_tiled_image_view_rotation_scale_nan_guards_shutdown_and_hidden_overlay(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    _ensure_qapp()
    base_path = tmp_path / "base.tif"
    ov_path = tmp_path / "overlay.tif"
    lbl_path = tmp_path / "labels.tif"
    tifffile.imwrite(base_path, np.full((64, 64), 100, dtype=np.uint8))
    tifffile.imwrite(ov_path, np.full((64, 64), 200, dtype=np.uint8))
    lbl_stack = np.stack(
        [np.full((64, 64), 3, dtype=np.uint16), np.full((64, 64), 7, dtype=np.uint16)],
        axis=0,
    )
    tifffile.imwrite(lbl_path, lbl_stack)

    base_backend = TiffFileBackend(base_path)
    ov_backend = TiffFileBackend(ov_path)
    lbl_backend = TiffFileBackend(lbl_path)
    view = TiledImageView(tile_size=32)
    try:
        view.resize(200, 200)
        view.set_backend(base_backend)
        view.set_zoom_percent(100)
        # Rotate 90 deg: m11 == 0, current_scale must still report ~1.0 via hypot.
        view.rotate(90.0)
        assert view.current_scale() == pytest.approx(1.0, rel=1e-5)

        # Non-finite zoom and viewport state are ignored safely.
        before_scale = view.current_scale()
        view.set_zoom_percent(float("nan"))
        view.set_zoom_percent(float("inf"))
        assert view.current_scale() == pytest.approx(before_scale, rel=1e-5)
        view.apply_viewport_state(
            {"zoom": float("nan"), "center": [float("inf"), 10.0], "fit_mode": "manual"}
        )
        assert view.current_scale() == pytest.approx(before_scale, rel=1e-5)

        # Hidden raster overlay ignores handle hit-tests and drag starts.
        view.set_raster_overlay_layers(
            [
                {
                    "id": "ov1",
                    "name": "ov1",
                    "source_path": str(ov_path),
                    "backend": ov_backend,
                    "visible": False,
                    "opacity": 0.8,
                    "z_index": 500.0,
                }
            ]
        )
        view._host_window = SimpleNamespace(
            selectedRasterOverlayLayerId=lambda: "ov1",
        )
        view.set_raster_overlay_arrow_mode(True)
        assert view._hit_raster_overlay_arrow_handle(QtCore.QPointF(32.0, 32.0)) is None
        assert (
            view._start_raster_overlay_drag("ov1", QtCore.QPointF(32.0, 32.0)) is False
        )

        # Z-order mapping stays strictly below label band (80.0) even for huge z_index.
        assert view._raster_overlay_tile_z(500.0, 0) < 80.0
        assert view._raster_overlay_tile_z(-500.0, 0) >= -5.5

        # Label lookup cache is page-keyed and respects hidden visibility.
        view.set_label_layer(lbl_backend, source_path=str(lbl_path), visible=True)
        assert view.label_value_at(QtCore.QPointF(10.0, 10.0)) == 3
        lbl_backend.set_page(1)
        assert view.label_value_at(QtCore.QPointF(10.0, 10.0)) == 7
        view.set_label_layer_visible(False)
        view._last_hovered_label_value = None
        view._update_label_hover_status(QtCore.QPointF(10.0, 10.0))
        assert view._last_hovered_label_value is None

        # shutdown() stops timers and shuts down schedulers.
        view.shutdown()
        assert view._tile_scheduler._shutdown is True
        assert view._label_tile_scheduler._shutdown is True
        assert not view._tile_result_timer.isActive()
    finally:
        view.close()
        base_backend.close()
        ov_backend.close()
        lbl_backend.close()


# ---------------------------------------------------------------------------
# Wave 3: Overlay Geometry, Affine Alignment, Label/SVG/PDF & Tiled Editing
# ---------------------------------------------------------------------------


def test_overlay_delta_matrix_non_commutative_rotation_and_anisotropic_scale() -> None:
    from annolid.gui.affine import apply_affine_to_points
    from annolid.gui.overlay.vector_overlay import (
        OverlayTransform,
        overlay_delta_matrix,
    )

    t0 = OverlayTransform(tx=0.0, ty=0.0, sx=1.0, sy=1.0, rotation_deg=0.0)
    t1 = OverlayTransform(tx=12.5, ty=-8.0, sx=2.0, sy=0.5, rotation_deg=35.0)
    t2 = OverlayTransform(tx=-4.0, ty=19.0, sx=1.5, sy=2.5, rotation_deg=-50.0)
    pivot = (50.0, 40.0)
    pts = [(20.0, 10.0), (80.0, 10.0), (80.0, 70.0), (20.0, 70.0)]

    # Apply t0 -> t1 -> t2 must match direct t0 -> t2 with zero shear drift.
    m01 = overlay_delta_matrix(t0, t1, pivot=pivot)
    m12 = overlay_delta_matrix(t1, t2, pivot=pivot)
    m02 = overlay_delta_matrix(t0, t2, pivot=pivot)
    via_two = apply_affine_to_points(
        apply_affine_to_points(pts, m01),
        overlay_delta_matrix(t1, t2, pivot=(pivot[0] + t1.tx, pivot[1] + t1.ty)),
    )
    direct = apply_affine_to_points(pts, m02)
    assert np.allclose(via_two, direct, atol=1e-6)

    # Round-trip t0 -> t1 -> t0 returns exact original points.
    m10 = overlay_delta_matrix(t1, t0, pivot=(pivot[0] + t1.tx, pivot[1] + t1.ty))
    roundtrip = apply_affine_to_points(apply_affine_to_points(pts, m01), m10)
    assert np.allclose(roundtrip, pts, atol=1e-6)
    assert np.isfinite(m12).all()

    with pytest.raises(ValueError):
        overlay_delta_matrix(t0, OverlayTransform(sx=0.0, sy=1.0), pivot=pivot)
    with pytest.raises(ValueError):
        overlay_delta_matrix(t0, OverlayTransform(tx=float("nan")), pivot=pivot)


def test_solve_affine_from_landmarks_normalizes_large_coords_and_rejects_singular() -> (
    None
):
    from annolid.gui.affine import apply_affine_to_points, solve_affine_from_landmarks

    src = [
        (100000.0, 200000.0),
        (100050.0, 200000.0),
        (100000.0, 200040.0),
        (100050.0, 200040.0),
    ]
    expected = np.array(
        [[1.5, -0.25, -5000.0], [0.25, 1.25, 3000.0], [0.0, 0.0, 1.0]], dtype=float
    )
    dst = apply_affine_to_points(src, expected)
    solved = solve_affine_from_landmarks(src, dst)
    recovered = apply_affine_to_points(src, solved)
    assert np.allclose(recovered, dst, atol=1e-6)

    # Rejects singular (collinear target collapse) and non-finite inputs.
    with pytest.raises(ValueError):
        solve_affine_from_landmarks(
            [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)],
            [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)],
        )
    with pytest.raises(ValueError):
        solve_affine_from_landmarks(
            [(0.0, 0.0), (float("nan"), 0.0), (0.0, 10.0)],
            [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)],
        )


def test_normalize_angle_deg_and_label_image_overlay_edge_cases(
    tmp_path: Path,
) -> None:
    from annolid.gui.label_image_overlay import (
        colorize_label_image,
        load_label_mapping_csv,
    )
    from annolid.gui.widgets.tiled_overlay_geometry import normalize_angle_deg

    assert normalize_angle_deg(1e18) == pytest.approx(0.0, abs=180.0)
    assert normalize_angle_deg(float("inf")) == 0.0
    assert normalize_angle_deg(float("nan")) == 0.0

    # Label 255 must not map to black in fallback LUT.
    lbl255 = np.array([[0, 255]], dtype=np.uint16)
    rgba255 = colorize_label_image(lbl255, opacity=0.5)
    assert int(rgba255[0, 1, :3].sum()) > 0

    # uint64 high-bit label: opacity == 0.0 stays fully transparent even with selection,
    # while non-zero opacity highlights the selected uint64 label cleanly.
    lbl64 = np.array([[0, (1 << 40) + 5, 2]], dtype=np.uint64)
    rgba64_zero = colorize_label_image(lbl64, opacity=0.0, selected_label=(1 << 40) + 5)
    assert int(rgba64_zero[0, 1, 3]) == 0
    assert int(rgba64_zero[0, 2, 3]) == 0
    rgba64_vis = colorize_label_image(lbl64, opacity=0.5, selected_label=(1 << 40) + 5)
    assert int(rgba64_vis[0, 1, 3]) >= 210
    assert 0 < int(rgba64_vis[0, 2, 3]) < int(rgba64_vis[0, 1, 3])

    # CSV mapping handles exact large ints and empty/multiline cells.
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        'id,acronym,name\n9007199254740993,HI,"Multi\nline"\n42,VIS,\n',
        encoding="utf-8",
    )
    mapping = load_label_mapping_csv(csv_path)
    assert 9007199254740993 in mapping
    assert mapping[42]["name"] == ""


def test_svg_overlay_import_self_touching_empty_text_and_label_collisions(
    tmp_path: Path,
) -> None:
    from annolid.gui.svg_overlay import import_vector_shapes
    from annolid.io.vector import document_import

    svg_path = tmp_path / "edges.svg"
    svg_path.write_text(
        """
        <svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>
          <polygon id='region' points='10,10 50,10 10,10 50,50 10,50'/>
          <polygon id='region_1' points='60,10 80,10 80,30 60,30'/>
          <polygon id='region' points='60,60 80,60 80,80 60,80'/>
          <text id='empty_txt' x='5' y='5'>   </text>
        </svg>
        """,
        encoding="utf-8",
    )
    result = import_vector_shapes(svg_path)
    # Empty text is skipped, self-touching polygon preserves all 5 vertices, labels are unique.
    labels = [s.label for s in result.shapes]
    assert len(labels) == 3
    assert len(set(labels)) == 3
    first_poly = result.shapes[0]
    assert len(first_poly.points) == 5

    # Verify bounded PDF-like cache evicts oldest beyond cap.
    document_import._PDF_LIKE_CACHE.clear()
    for i in range(document_import._MAX_PDF_LIKE_CACHE_ENTRIES + 4):
        p = tmp_path / f"doc_{i}.pdf"
        document_import._pdf_cache_put(p, (i, 10), "<svg/>", [], None, None)
    assert (
        len(document_import._PDF_LIKE_CACHE)
        == document_import._MAX_PDF_LIKE_CACHE_ENTRIES
    )


def test_tiled_polygon_interaction_linestrip_escape_visibility_and_oriented_rect() -> (
    None
):
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    _ensure_qapp()
    view = TiledImageView()
    try:
        view._scene.setSceneRect(QtCore.QRectF(0.0, 0.0, 200.0, 200.0))
        view._content_size = (200, 200)

        # Linestrip edge insert via left press + vertex delete works without corrupting points.
        ls = Shape(label="track", shape_type="linestrip")
        for pt in [(10.0, 10.0), (50.0, 10.0), (90.0, 10.0)]:
            ls.addPoint(QtCore.QPointF(*pt))
        view.set_shapes([ls])
        press_event = SimpleNamespace(modifiers=lambda: QtCore.Qt.NoModifier)
        assert (
            view._handle_editing_left_press(press_event, QtCore.QPointF(30.0, 10.0))
            is True
        )
        assert len(ls.points) == 4
        view._set_selected_vertex(ls, 1)
        assert view.removeSelectedPoint() is True
        assert len(ls.points) == 3

        # setShapeVisible(False) hides and deselects; set_shapes restores visible item.
        view.set_selected_shapes([ls])
        view.setShapeVisible(ls, False)
        assert ls.selected is False
        assert view.selectedShapes == []
        ls.visible = True
        view.set_shapes([ls])
        assert view._overlay_items[0].isVisible() is True

        # Escape clears _adjoining_default_point_pending and drawing state.
        seed = Shape(shape_type="polygon")
        seed.addPoint(QtCore.QPointF(20.0, 20.0))
        seed.addPoint(QtCore.QPointF(40.0, 20.0))
        assert view.beginAdjoiningPolygonFromSeed(seed) is True
        view._adjoining_default_point_pending = True
        esc_event = QtGui.QKeyEvent(
            QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier
        )
        view.keyPressEvent(esc_event)
        assert view._adjoining_default_point_pending is False
        assert view.current is None

        # _shared_remove_vertex returns False on 3-vertex triangle.
        tri = Shape(label="tri", shape_type="polygon")
        for pt in [(10.0, 10.0), (30.0, 10.0), (20.0, 30.0)]:
            tri.addPoint(QtCore.QPointF(*pt))
        tri.close()
        view.set_shapes([tri])
        assert view._shared_remove_vertex(tri, 0) is False

        # setEditing() clears active drag / reshape state.
        view._dragging_shape = True
        view._shared_boundary_reshape_mode = True
        view.setEditing(False)
        assert view._dragging_shape is False
        assert view._shared_boundary_reshape_mode is False
    finally:
        view.close()


# ---------------------------------------------------------------------------
# Wave 4: Large-Image GUI Mixins, Controllers, Docks & Teardown
# ---------------------------------------------------------------------------


def test_brightness_contrast_preserves_shapes_and_stale_scrub_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.gui.controllers.canvas_enrichment_controller import (
        CanvasEnrichmentController,
    )

    _ensure_qapp()
    load_calls: list[bool] = []
    enrich_calls: list[int] = []

    class _FakeCanvas:
        def loadPixmap(self, _pixmap, clear_shapes: bool = True) -> None:
            load_calls.append(bool(clear_shapes))

    win = SimpleNamespace(
        image=QtGui.QImage(16, 16, QtGui.QImage.Format_RGB32),
        imageData=None,
        filename="/tmp/frame_a.png",
        imagePath="/tmp/frame_a.png",
        video_file=None,
        canvas=_FakeCanvas(),
        _active_image_view="canvas",
        _scrub_enrichment_token="tok-1",
        _last_rendered_frame_number=5,
        _last_rendered_was_scrub_preview=True,
        _run_frame_enrichment=lambda **kw: enrich_calls.append(kw["frame_number"]),
        paintCanvas=lambda: None,
    )
    win.image.fill(QtGui.QColor(50, 60, 70))

    ctrl = CanvasEnrichmentController(win)
    # Stale scrub timer for a different file or while in tiled view must be ignored.
    ctrl.run_scheduled_scrub_enrichment(
        token="tok-1",
        frame_number=5,
        filename=Path("/tmp/old_frame.png"),
        qimage=win.image,
    )
    assert enrich_calls == []
    win._active_image_view = "tiled"
    ctrl.run_scheduled_scrub_enrichment(
        token="tok-1",
        frame_number=5,
        filename=Path("/tmp/frame_a.png"),
        qimage=win.image,
    )
    assert enrich_calls == []

    # Brightness/Contrast dialog must pass clear_shapes=False on preview and cancel.
    win._active_image_view = "canvas"
    monkeypatch.setattr(
        QtWidgets.QDialog, "exec_", lambda self: QtWidgets.QDialog.Rejected
    )
    ctrl.brightness_contrast(False)
    assert load_calls
    assert all(flag is False for flag in load_calls)


def test_vector_overlay_dock_preserves_pair_and_refit_is_idempotent() -> None:
    from annolid.gui.mixins.vector_overlay_mixin import VectorOverlayMixin
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.vector_overlay_dock import VectorOverlayDockWidget

    _ensure_qapp()

    # 1. Dock preserves selected pair on programmatic set_overlays without re-emitting.
    dock = VectorOverlayDockWidget()
    try:
        overlay_payload = [
            {
                "id": "ov_a",
                "source": "/tmp/atlas.svg",
                "transform": {},
                "landmark_summary": {
                    "matched_count": 2,
                    "explicit_count": 2,
                    "auto_count": 0,
                    "labels": ["A", "B"],
                    "explicit_pairs": [
                        {"pair_id": "p1", "overlay_label": "A", "image_label": "A1"},
                        {"pair_id": "p2", "overlay_label": "B", "image_label": "B1"},
                    ],
                },
            }
        ]
        dock.set_overlays(overlay_payload)
        dock.set_selected_pair("ov_a", "p2")
        emitted: list[tuple[str, str]] = []
        dock.overlayPairSelectionChanged.connect(
            lambda oid, pid: emitted.append((oid, pid))
        )
        dock.set_overlays(overlay_payload)
        assert dock._selected_pair_id() == "p2"
        assert emitted == []
    finally:
        dock.close()

    # 2. Repeated refit_overlay does not double-scale (s^2) and reset restores origin.
    class _Host(VectorOverlayMixin):
        def __init__(self) -> None:
            self.image = QtGui.QImage(2000, 1500, QtGui.QImage.Format_RGB32)
            self.image.fill(QtGui.QColor(10, 20, 30))
            self.canvas = SimpleNamespace(
                shapes=[],
                selectedShapes=[],
                shapesBackups=[[]],
                update=lambda: None,
                storeShapes=lambda: self.canvas.shapesBackups.append(
                    [s.copy() for s in self.canvas.shapes]
                ),
            )
            self.otherData: dict = {}
            self.dirty_calls = 0

        def setDirty(self) -> None:
            self.dirty_calls += 1

        def tr(self, text: str) -> str:
            return text

    host = _Host()
    shape = Shape(label="r1", shape_type="polygon")
    for pt in [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]:
        shape.addPoint(QtCore.QPointF(*pt))
    shape.close()
    shape.other_data = {"overlay_id": "ov_a", "overlay_element_id": "r1"}
    host.canvas.shapes = [shape]
    host.otherData = {
        "svg_overlays": [
            {
                "id": "ov_a",
                "source": "atlas.ai",
                "source_kind": "ai",
                "shape_count": 1,
                "metadata": {
                    "source_kind": "ai",
                    "document_width": 800.0,
                    "document_height": 600.0,
                    "view_box": [0.0, 0.0, 800.0, 600.0],
                    "transform": {
                        "tx": 0.0,
                        "ty": 0.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "rotation_deg": 0.0,
                        "opacity": 0.5,
                        "visible": True,
                        "z_order": 0,
                    },
                },
                "transform": {
                    "tx": 0.0,
                    "ty": 0.0,
                    "sx": 1.0,
                    "sy": 1.0,
                    "rotation_deg": 0.0,
                    "opacity": 0.5,
                    "visible": True,
                    "z_order": 0,
                },
            }
        ]
    }
    changed1 = host._refitVectorOverlay(
        "ov_a",
        fit_mode="document",
        fit_margin=1.0,
        sync_mode_from_dock=False,
        mark_dirty=True,
        sync_large_image=False,
        refresh_dock=False,
    )
    assert changed1 is True
    pts_after_first = [(p.x(), p.y()) for p in shape.points]
    assert pts_after_first[1] == pytest.approx((250.0, 0.0), abs=1e-5)

    # Second refit with identical parameters must be a no-op (zero s^2 double scaling).
    changed2 = host._refitVectorOverlay(
        "ov_a",
        fit_mode="document",
        fit_margin=1.0,
        sync_mode_from_dock=False,
        mark_dirty=True,
        sync_large_image=False,
        refresh_dock=False,
    )
    assert changed2 is False
    pts_after_second = [(p.x(), p.y()) for p in shape.points]
    assert np.allclose(pts_after_second, pts_after_first, atol=1e-5)

    # Reset from dock restores exact un-fitted origin coordinates.
    host._resetVectorOverlayFromDock("ov_a")
    pts_after_reset = [(p.x(), p.y()) for p in shape.points]
    assert pts_after_reset[0] == pytest.approx((0.0, 0.0), abs=1e-5)
    assert pts_after_reset[1] == pytest.approx((100.0, 0.0), abs=1e-5)
    assert pts_after_reset[2] == pytest.approx((100.0, 100.0), abs=1e-5)


def test_raster_layer_controller_preserves_missing_records_and_locked_page(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    _ensure_qapp()
    base_path = tmp_path / "base.tif"
    ov_path = tmp_path / "overlay_stack.tif"
    with tifffile.TiffWriter(base_path) as tw:
        tw.write(np.zeros((32, 32), dtype=np.uint8))
        tw.write(np.full((32, 32), 10, dtype=np.uint8))
    with tifffile.TiffWriter(ov_path) as tw:
        tw.write(np.full((32, 32), 1, dtype=np.uint8))
        tw.write(np.full((32, 32), 2, dtype=np.uint8))

    class _Host(RasterLayerMixin):
        def __init__(self) -> None:
            self._active_image_view = "tiled"
            self.large_image_backend = TiffFileBackend(base_path)
            self.large_image_view = TiledImageView()
            self.large_image_view.set_backend(self.large_image_backend)
            self.otherData: dict = {}

        def _syncLargeImageDocument(self) -> None:
            return None

    host = _Host()
    try:
        # Empty string path must not resolve to "." and must return 0.
        assert host.addRasterImageLayersFromPaths(["", "   "]) == 0

        missing_record = {
            "id": "offline_layer",
            "name": "offline",
            "source_path": str(tmp_path / "unmounted_drive_missing.tif"),
            "visible": True,
            "opacity": 0.7,
            "z_index": 12.0,
            "tx": 42.0,
            "ty": -15.0,
            "sx": 1.25,
            "sy": 1.25,
        }
        present_record = {
            "id": "present_layer",
            "name": "present",
            "source_path": str(ov_path),
            "visible": True,
            "opacity": 0.8,
            "page_index": 0,
            "z_index": 10.0,
        }
        host.otherData["raster_image_layers"] = [present_record, missing_record]
        host._restoreRasterImageLayersFromState()

        # Missing record is preserved in otherData even though only present_layer is mounted.
        saved_ids = [r["id"] for r in host.otherData["raster_image_layers"]]
        assert "offline_layer" in saved_ids
        assert "present_layer" in saved_ids
        assert list(host.large_image_view._raster_overlay_layers.keys()) == [
            "present_layer"
        ]

        # Explicit page pin sets page_locked=True and survives sync_pages().
        assert host.setRasterImageLayerPageIndex("present_layer", 1) is True
        host.large_image_backend.set_page(0)
        host._syncRasterImageLayerPages()
        assert (
            host.large_image_view._raster_overlay_layers["present_layer"].page_index
            == 1
        )
        by_id = {r["id"]: r for r in host.otherData["raster_image_layers"]}
        assert by_id["present_layer"]["page_index"] == 1
        assert by_id["present_layer"].get("page_locked") is True
        assert "offline_layer" in by_id
    finally:
        host.large_image_view.close()
        host.large_image_backend.close()


def test_tiled_shape_creation_syncs_to_canvas_and_reset_cleans_large_image_state(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.gui.controllers.shape_creation_controller import (
        ShapeCreationController,
    )
    from annolid.gui.mixins.playback_draw_mixin import PlaybackDrawMixin
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    _ensure_qapp()

    # 1. Creating a shape in tiled view syncs it into canvas.shapes and backups.
    created_shape = Shape(label="", shape_type="polygon")
    for pt in [(1.0, 1.0), (10.0, 1.0), (10.0, 10.0)]:
        created_shape.addPoint(QtCore.QPointF(*pt))
    created_shape.close()

    class _FakeTiledEditor:
        def __init__(self) -> None:
            self.shapes = [created_shape]

        def setLastLabel(self, text: str, flags: dict):
            created_shape.label = text
            created_shape.flags = flags
            return [created_shape]

    class _FakeCanvas:
        def __init__(self) -> None:
            self.createMode = "polygon"
            self.shapes: list = []
            self.visible: dict = {}
            self.shapesBackups: list = [[]]

        def storeShapes(self) -> None:
            self.shapesBackups.append([s.copy() for s in self.shapes])

        def isNegativeFrame(self) -> bool:
            return False

    canvas = _FakeCanvas()
    tiled = _FakeTiledEditor()
    added_labels: list = []
    win = SimpleNamespace(
        canvas=canvas,
        _config={"display_label_popup": False, "validate_label": None},
        uniqLabelList=SimpleNamespace(
            selectedItems=lambda: [SimpleNamespace(data=lambda _role: "mouse_region")]
        ),
        labelList=SimpleNamespace(clearSelection=lambda: None),
        labelDialog=SimpleNamespace(
            edit=SimpleNamespace(text=lambda: "", setText=lambda _t: None),
            popUp=lambda *_a, **_kw: ("mouse_region", {}, None, ""),
        ),
        actions=SimpleNamespace(
            editMode=SimpleNamespace(setEnabled=lambda _v: None),
            undoLastPoint=SimpleNamespace(setEnabled=lambda _v: None),
            undo=SimpleNamespace(setEnabled=lambda _v: None),
        ),
        _active_shape_editor=lambda: tiled,
        _try_apply_keypoint_sequence_labeling=lambda: False,
        validateLabel=lambda _t: True,
        addLabel=added_labels.append,
        setDirty=lambda: None,
    )
    ShapeCreationController(win).new_shape()
    assert created_shape in canvas.shapes
    assert canvas.visible.get(created_shape) is True
    assert len(canvas.shapesBackups) == 2
    assert added_labels == [created_shape]

    # 2. resetState() closes backend, clears stack nav, deactivates docks, and syncs document.
    tif_path = tmp_path / "reset_test.tif"
    tifffile.imwrite(tif_path, np.zeros((32, 32), dtype=np.uint8))
    backend = TiffFileBackend(tif_path)
    calls: list[str] = []

    class _ResetHost(PlaybackDrawMixin):
        def __init__(self) -> None:
            self.labelList = SimpleNamespace(clear=lambda: None)
            self.canvas = SimpleNamespace(resetState=lambda **_kw: None)
            self.large_image_backend = backend
            self.large_image_view = TiledImageView()
            self.large_image_view.set_backend(backend)
            self._active_image_view = "tiled"
            self._large_image_surface_reason = "edit"
            self._selected_viewer_layer_id = "ov1"

        def _clear_large_image_stack_navigation(self) -> None:
            calls.append("clear_stack_nav")

        def setLargeImageDocksActive(self, active: bool) -> None:
            calls.append(f"docks:{active}")

        def _syncLargeImageDocument(self) -> None:
            calls.append("sync_doc")

    reset_host = _ResetHost()
    try:
        reset_host.resetState()
        assert reset_host.large_image_backend is None
        assert backend._closed is True
        assert reset_host._large_image_surface_reason == ""
        assert reset_host._selected_viewer_layer_id is None
        assert "clear_stack_nav" in calls
        assert "docks:False" in calls
        assert "sync_doc" in calls
    finally:
        reset_host.large_image_view.close()


# ---------------------------------------------------------------------------
# Residual Risk Hardening: Live pyvips/OpenSlide, Handle Cleanup & Tiled Sync
# ---------------------------------------------------------------------------


def test_vips_backend_live_multi_ifd_pyramid_oob_and_closed_guard(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("pyvips")
    from annolid.io.large_image.vips_backend import VipsBackend

    # 1. Multi-IFD 3-level RGB pyramid (no SubIFDs, monotonically shrinking pages).
    pyr_path = tmp_path / "vips_multi_ifd.tif"
    lvl0 = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    lvl1 = lvl0[::2, ::2]
    lvl2 = lvl0[::4, ::4]
    with tifffile.TiffWriter(pyr_path) as tw:
        tw.write(lvl0, tile=(64, 64), compression="zlib")
        tw.write(lvl1, subfiletype=1, tile=(64, 64), compression="zlib")
        tw.write(lvl2, subfiletype=1, tile=(64, 64), compression="zlib")

    backend = VipsBackend().open(pyr_path)
    try:
        assert backend.get_level_count() == 3
        assert backend.get_level_shape(0) == (256, 256)
        assert backend.get_level_shape(1) == (128, 128)
        assert backend.get_level_shape(2) == (64, 64)
        reg0 = backend.read_region(10, 20, 32, 24, level=0)
        assert np.array_equal(reg0, lvl0[20:44, 10:42])
        reg2 = backend.read_region(4, 6, 20, 16, level=2)
        assert np.array_equal(reg2, lvl2[6:22, 4:24])
        # Out-of-bounds read preserves 3 channels and uint8 dtype.
        oob = backend.read_region(500, 500, 16, 16, level=0)
        assert oob.shape == (0, 0, 3)
        assert oob.dtype == np.uint8
        thumb = backend.get_thumbnail(max_size=64)
        assert max(thumb.shape[:2]) <= 64
        with pytest.raises(IndexError):
            backend.get_level_shape(-1)
        with pytest.raises(IndexError):
            backend.read_region(0, 0, 8, 8, level=5)
    finally:
        backend.close()
    with pytest.raises(RuntimeError):
        backend.read_region(0, 0, 8, 8, level=0)

    # 2. Unrelated barcode/label IFD with incompatible aspect ratio is not a pyramid level.
    barcode_path = tmp_path / "vips_barcode.tif"
    with tifffile.TiffWriter(barcode_path) as tw:
        tw.write(np.zeros((256, 256, 3), dtype=np.uint8), tile=(64, 64))
        tw.write(np.zeros((16, 128, 3), dtype=np.uint8))
    with VipsBackend().open(barcode_path) as barcode_backend:
        assert barcode_backend.get_level_count() == 1

    # 3. 16-bit grayscale OOB read preserves 2D shape and uint16 dtype.
    gray16_path = tmp_path / "vips_gray16.tif"
    tifffile.imwrite(
        gray16_path, np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 10
    )
    with VipsBackend().open(gray16_path) as g16:
        oob16 = g16.read_region(200, 200, 16, 16, level=0)
        assert oob16.shape == (0, 0)
        assert oob16.dtype == np.uint16
        thumb16 = g16.get_thumbnail(max_size=32)
        assert thumb16.dtype == np.uint8
        assert max(thumb16.shape[:2]) <= 32


def test_openslide_backend_live_tiff_anisotropic_origin_and_closed_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("openslide")
    from annolid.io.large_image.openslide_backend import OpenSlideBackend

    # 1. Live OpenSlide read on a real tiled pyramidal RGB TIFF.
    pyr_path = tmp_path / "os_pyr.tif"
    lvl0 = np.full((128, 128, 3), 123, dtype=np.uint8)
    lvl1 = np.full((64, 64, 3), 77, dtype=np.uint8)
    with tifffile.TiffWriter(pyr_path) as tw:
        tw.write(lvl0, tile=(64, 64), compression="zlib")
        tw.write(lvl1, subfiletype=1, tile=(64, 64), compression="zlib")

    assert OpenSlideBackend().can_handle(pyr_path) is True
    backend = OpenSlideBackend().open(pyr_path)
    try:
        meta = backend.probe()
        assert meta is not None
        assert meta.width == 128
        assert meta.height == 128
        assert meta.channels == 4
        assert meta.dtype == "uint8"
        assert meta.page_count == 1
        assert meta.levels == 2
        reg = backend.read_region(8, 12, 24, 16, level=0)
        assert reg.shape == (16, 24, 4)
        assert int(reg[0, 0, 0]) == 123
        thumb = backend.get_thumbnail(max_size=0)
        assert thumb.shape[2] == 4
        assert min(thumb.shape[:2]) >= 1
        with pytest.raises(IndexError):
            backend.get_level_shape(-1)
        with pytest.raises(IndexError):
            backend.read_region(0, 0, 8, 8, level=9)
    finally:
        backend.close()
    with pytest.raises(RuntimeError):
        backend.read_region(0, 0, 8, 8, level=0)

    # 2. Per-axis anisotropic level-to-level0 origin mapping + mpp metadata.
    read_calls: list[tuple[tuple[int, int], int, tuple[int, int]]] = []

    class _FakeSlide:
        dimensions = (1000, 500)
        level_count = 2
        level_dimensions = [(1000, 500), (250, 100)]
        level_downsamples = [1.0, 4.5]
        properties = {"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.5"}

        def read_region(self, loc, level, size):
            read_calls.append((loc, level, size))
            return Image.new("RGBA", size, (10, 20, 30, 255))

        def close(self) -> None:
            return None

    fake_backend = OpenSlideBackend(tmp_path / "fake.svs")
    fake_backend._slide = _FakeSlide()
    meta_fake = fake_backend.probe()
    assert meta_fake is not None
    assert meta_fake.physical_pixel_size_x == pytest.approx(0.25)
    assert meta_fake.physical_pixel_size_y == pytest.approx(0.5)
    assert meta_fake.physical_pixel_unit == "µm"
    fake_backend.read_region(10, 20, 30, 40, level=1)
    # scale_x = 1000/250 = 4.0 -> 40; scale_y = 500/100 = 5.0 -> 100
    assert read_calls[-1] == ((40, 100), 1, (30, 40))
    fake_backend.close()


def test_label_overlay_rotation_and_backend_close_on_replace_and_clear(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.gui.mixins.label_image_overlay_mixin import LabelImageOverlayMixin
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    _ensure_qapp()
    base_path = tmp_path / "rot_base.tif"
    lbl1_path = tmp_path / "rot_lbl1.tif"
    lbl2_path = tmp_path / "rot_lbl2.tif"
    tifffile.imwrite(base_path, np.zeros((64, 64), dtype=np.uint8))
    lbl_arr = np.zeros((64, 64), dtype=np.uint16)
    lbl_arr[0:32, 0:32] = 5
    tifffile.imwrite(lbl1_path, lbl_arr)
    tifffile.imwrite(lbl2_path, np.full((64, 64), 9, dtype=np.uint16))

    base_backend = TiffFileBackend(base_path)
    lbl1_backend = TiffFileBackend(lbl1_path)

    class _Host(LabelImageOverlayMixin):
        def __init__(self) -> None:
            self._active_image_view = "tiled"
            self.large_image_backend = base_backend
            self.large_image_view = TiledImageView(tile_size=32)
            self.large_image_view.resize(200, 200)
            self.large_image_view.set_backend(base_backend)
            self.otherData: dict = {}

        def tr(self, text: str) -> str:
            return text

    host = _Host()
    try:
        host.large_image_view.set_label_layer(
            lbl1_backend,
            source_path=str(lbl1_path),
            transform={
                "tx": 0.0,
                "ty": 0.0,
                "sx": 1.0,
                "sy": 1.0,
                "rotation_deg": 90.0,
            },
        )
        # Rotated 90 deg clockwise around (32, 32): top-left quadrant (0..32, 0..32)
        # maps to top-right quadrant (32..64, 0..32).
        assert host.large_image_view.label_value_at(QtCore.QPointF(48.0, 16.0)) == 5
        assert host.large_image_view.label_value_at(QtCore.QPointF(16.0, 16.0)) == 0
        # Verify rendered tile item also carries the 90 deg rotation (m11 ~= 0, m12 ~= 1).
        host.large_image_view.refresh_visible_tiles()
        label_items = list(host.large_image_view._label_tile_items.values())
        if label_items:
            t = label_items[0].transform()
            assert abs(t.m11()) < 1e-4
            assert abs(abs(t.m12()) - 1.0) < 1e-4

        # Restoring a new label overlay closes the replaced lbl1_backend cleanly.
        host.otherData["label_image_overlay"] = {
            "source_path": str(lbl2_path),
            "opacity": 0.5,
            "visible": True,
        }
        host._restoreLabelImageOverlayFromState()
        assert lbl1_backend._closed is True
        lbl2_backend = host.large_image_view.label_layer_backend()
        assert lbl2_backend is not None
        assert lbl2_backend._closed is False

        # Clearing label overlay closes lbl2_backend without touching base_backend.
        host.clearLabelImageOverlay()
        assert lbl2_backend._closed is True
        assert base_backend._closed is False
    finally:
        host.large_image_view.close()
        base_backend.close()


def test_raster_layer_controller_closes_removed_and_replaced_overlay_backends(
    tmp_path: Path,
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    _ensure_qapp()
    base_path = tmp_path / "base.tif"
    ov1_path = tmp_path / "ov1.tif"
    ov2_path = tmp_path / "ov2.tif"
    tifffile.imwrite(base_path, np.zeros((32, 32), dtype=np.uint8))
    tifffile.imwrite(ov1_path, np.ones((32, 32), dtype=np.uint8))
    tifffile.imwrite(ov2_path, np.full((32, 32), 2, dtype=np.uint8))

    class _Host(RasterLayerMixin):
        def __init__(self) -> None:
            self._active_image_view = "tiled"
            self.large_image_backend = TiffFileBackend(base_path)
            self.large_image_view = TiledImageView()
            self.large_image_view.set_backend(self.large_image_backend)
            self.otherData: dict = {}

        def _syncLargeImageDocument(self) -> None:
            return None

    host = _Host()
    try:
        assert host.addRasterImageLayersFromPaths([str(ov1_path), str(ov2_path)]) == 2
        ids = list(host.large_image_view._raster_overlay_layers.keys())
        b1 = host.large_image_view._raster_overlay_layers[ids[0]].backend
        b2 = host.large_image_view._raster_overlay_layers[ids[1]].backend

        # Removing layer 1 closes b1 while keeping b2 and base open.
        assert host.removeRasterImageLayer(ids[0]) is True
        assert b1._closed is True
        assert b2._closed is False
        assert host.large_image_backend._closed is False

        # Removing layer 2 from state and restoring closes b2 cleanly.
        host.otherData["raster_image_layers"] = []
        host._restoreRasterImageLayersFromState()
        assert b2._closed is True
        assert host.large_image_backend._closed is False
    finally:
        host.large_image_view.close()
        host.large_image_backend.close()


def test_tiled_duplicate_undo_redo_layer_dock_focus_save_and_tiled_bc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.gui.controllers.canvas_enrichment_controller import (
        CanvasEnrichmentController,
    )
    from annolid.gui.mixins.layer_dock_mixin import LayerDockMixin
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.layer_dock import ViewerLayerDockWidget
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.gui.window_state_mixin import WindowStateMixin

    _ensure_qapp()

    # 1. Tiled mode duplicate / undo / redo keep TiledImageView synchronized.
    s1 = Shape(label="cell_1", shape_type="polygon")
    for pt in [(1.0, 1.0), (10.0, 1.0), (10.0, 10.0)]:
        s1.addPoint(QtCore.QPointF(*pt))
    s1.close()

    class _FakeCanvas:
        def __init__(self) -> None:
            self.shapes = [s1]
            self.selectedShapes: list = []
            self.isShapeRestorable = True
            self.isShapeRedoable = True
            self._undo_state: list = [s1]
            self._redo_state: list = []

        def selectShapes(self, shapes) -> None:
            self.selectedShapes = list(shapes)

        def duplicateSelectedShapes(self):
            dups = [s.copy() for s in self.selectedShapes]
            self._undo_state = list(self.shapes)
            self.shapes.extend(dups)
            self._redo_state = list(self.shapes)
            return dups

        def restoreShape(self) -> None:
            self.shapes = list(self._undo_state)

        def redoShape(self) -> None:
            self.shapes = list(self._redo_state)

    class _SyncHost(WindowStateMixin):
        def __init__(self) -> None:
            self._active_image_view = "tiled"
            self.canvas = _FakeCanvas()
            self.large_image_view = TiledImageView()
            self.large_image_view.set_shapes([s1])
            self.large_image_view.set_selected_shapes([s1])
            self.actions = SimpleNamespace(
                undo=SimpleNamespace(setEnabled=lambda _v: None),
                redo=SimpleNamespace(setEnabled=lambda _v: None),
            )
            self.dirty = 0
            self.doc_syncs = 0

        def setDirty(self) -> None:
            self.dirty += 1

        def _syncLargeImageDocument(self) -> None:
            self.doc_syncs += 1

    sync_host = _SyncHost()
    try:
        sync_host.duplicateSelectedShapes()
        assert len(sync_host.canvas.shapes) == 2
        assert len(sync_host.large_image_view._shapes) == 2

        sync_host.undoShapeEdit()
        assert len(sync_host.large_image_view._shapes) == 1

        sync_host.redoShapeEdit()
        assert len(sync_host.large_image_view._shapes) == 2
    finally:
        sync_host.large_image_view.close()

    # 2. ViewerLayerDockWidget does not re-emit layerSelected on same-layer refresh
    #    and preserves focused settings fields while user is editing.
    dock = ViewerLayerDockWidget()
    try:
        layers = [
            {
                "id": "ov_1",
                "name": "Overlay 1",
                "visible": True,
                "opacity": 0.8,
                "supports_opacity": True,
                "supports_translate": True,
                "supports_settings": True,
                "supports_reorder": True,
                "checkable": True,
                "tx": 10.0,
                "ty": 20.0,
                "sx": 1.0,
                "sy": 1.0,
                "rotation_deg": 0.0,
            }
        ]
        dock.set_layers(layers, selected_layer_id="ov_1")
        selected_events: list[str] = []
        dock.layerSelected.connect(selected_events.append)
        monkeypatch.setattr(dock.tx_spin, "hasFocus", lambda: True)
        dock.tx_spin.setValue(99.0)
        dock.set_layers(layers, selected_layer_id="ov_1")
        assert selected_events == []
        assert dock.tx_spin.value() == pytest.approx(99.0)
    finally:
        dock.close()

    # 3. _onViewerLayerSaveSettingsRequested persists via saveFile(), and
    #    _setAnnotationLayerVisible(False) unchecks labelList and clears selection.
    saved_calls: list[bool] = []
    ann_shape = s1.copy()
    ann_shape.selected = True
    item = QtWidgets.QListWidgetItem("cell_1")
    item.setCheckState(QtCore.Qt.Checked)
    item.shape = lambda: ann_shape  # type: ignore[attr-defined]
    label_list = QtWidgets.QListWidget()
    label_list.addItem(item)

    class _DockHost(LayerDockMixin):
        def __init__(self) -> None:
            self.filename = "/tmp/sample.tif"
            self.imagePath = "/tmp/sample.tif"
            self.canvas = SimpleNamespace(
                shapes=[ann_shape],
                selectedShapes=[ann_shape],
                update=lambda: None,
            )
            self.labelList = label_list

        def _is_raster_overlay_layer_id(self, _lid: str) -> bool:
            return True

        def _applyViewerLayerSettings(self, _lid: str, _settings: dict) -> bool:
            return True

        def saveFile(self) -> None:
            saved_calls.append(True)

    dock_host = _DockHost()
    dock_host._onViewerLayerSaveSettingsRequested("ov_1", {"tx": 5.0})
    assert saved_calls == [True]
    assert dock_host._setAnnotationLayerVisible(False) is True
    assert ann_shape.selected is False
    assert dock_host.canvas.selectedShapes == []
    assert item.checkState() == QtCore.Qt.Unchecked
    label_list.close()

    # 4. brightness_contrast in tiled mode informs user instead of opening no-op dialog.
    info_messages: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _p, _t, msg: info_messages.append(str(msg)),
    )
    tiled_win = SimpleNamespace(
        image=QtGui.QImage(16, 16, QtGui.QImage.Format_RGB32),
        _active_image_view="tiled",
    )
    tiled_win.image.fill(QtGui.QColor(10, 20, 30))
    CanvasEnrichmentController(tiled_win).brightness_contrast(False)
    assert len(info_messages) == 1
    assert "Canvas" in info_messages[0]
