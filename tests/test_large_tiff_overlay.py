from __future__ import annotations

import json
import math
import os
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.label_image_overlay import colorize_label_image
from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
from annolid.gui.mixins.label_image_overlay_mixin import LabelImageOverlayMixin
from annolid.gui.mixins.layer_dock_mixin import LayerDockMixin
from annolid.gui.mixins.raster_layer_mixin import RasterLayerMixin
from annolid.gui.mixins.vector_overlay_mixin import VectorOverlayMixin
from annolid.gui.overlay import OverlayDocument, OverlayTransform, VectorShape
from annolid.gui.shape import Shape
from annolid.gui.tile_scheduler import TileRequestScheduler
from annolid.gui.viewer_layers import raster_label_layer_from_state
from annolid.gui.widgets.layer_dock import ViewerLayerDockWidget
from annolid.gui.widgets.tiled_image_view import TileKey, TiledImageView
from annolid.gui.widgets.tiled_overlay_geometry import (
    compute_raster_overlay_handles,
    visible_tile_keys_for_rect,
)
from annolid.gui.window_base import AnnolidWindowBase
from annolid.io.large_image import registry as large_image_registry
from annolid.io.large_image.cache import (
    optimize_large_tiff_for_viewing,
    pyvips_optimization_available,
    resolve_fresh_optimized_large_image_path,
)
from annolid.io.large_image.common import array_to_qimage, normalize_array_to_uint8
from annolid.io.large_image.openslide_backend import OpenSlideBackend
from annolid.io.large_image.tifffile_backend import TiffFileBackend
from annolid.io.large_image.vips_backend import VipsBackend
from annolid.io.vector.svg_export import (
    export_overlay_document_json,
    export_overlay_document_labelme,
    export_overlay_document_svg,
)

tifffile = pytest.importorskip("tifffile")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ensure_qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class _CanvasStub(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.shapes = []
        self.selectedShapes = []
        self.createMode = "polygon"
        self.selected_pair_id = ""
        self.shapesBackups = [[]]
        self.shapesRedoBackups = []

    def selectShapes(self, shapes):
        self.selectedShapes = list(shapes or [])

    def setSelectedOverlayLandmarkPair(self, pair_id: str | None) -> None:
        self.selected_pair_id = str(pair_id or "")

    def update(self):
        return None

    def setBehaviorText(self, _value):
        return None

    def editing(self):
        return True


class _FullOverlayHost(
    AnnotationLoadingMixin,
    VectorOverlayMixin,
    LabelImageOverlayMixin,
    RasterLayerMixin,
    LayerDockMixin,
    AnnolidWindowBase,
):
    def __init__(self):
        super().__init__(config={"label_flags": {}, "store_data": False})
        self.canvas = _CanvasStub()
        self.large_image_view = TiledImageView(self)
        self.large_image_view.set_host_window(self)
        self._viewer_stack = QtWidgets.QStackedWidget()
        self._viewer_stack.addWidget(self.canvas)
        self._viewer_stack.addWidget(self.large_image_view)
        self.fileListWidget = QtWidgets.QListWidget()
        self._active_image_view = "tiled"
        self.dirty_calls = 0

    def setDirty(self) -> None:
        self.dirty_calls += 1

    def status(self, *_args, **_kwargs):
        return None

    def loadShapes(self, shapes, replace=True):
        if replace:
            self.canvas.shapes = list(shapes or [])
        else:
            self.canvas.shapes = list(self.canvas.shapes or []) + list(shapes or [])
        self.large_image_view.set_shapes(self.canvas.shapes)

    def _sync_undo_redo_actions(self):
        return None


def _make_point(
    label: str, x: float, y: float, *, overlay_id: str | None = None
) -> Shape:
    shape = Shape(label=label, shape_type="point")
    shape.addPoint(QtCore.QPointF(float(x), float(y)))
    shape.visible = True
    if overlay_id is not None:
        shape.other_data = {
            "overlay_id": overlay_id,
            "overlay_visible": True,
            "overlay_opacity": 0.5,
            "overlay_z_order": 0,
        }
    return shape


def _make_polygon(
    label: str,
    points: list[tuple[float, float]],
    *,
    overlay_id: str | None = None,
) -> Shape:
    shape = Shape(label=label, shape_type="polygon")
    for x, y in points:
        shape.addPoint(QtCore.QPointF(float(x), float(y)))
    shape.close()
    shape.visible = True
    if overlay_id is not None:
        shape.other_data = {
            "overlay_id": overlay_id,
            "overlay_visible": True,
            "overlay_opacity": 0.5,
            "overlay_z_order": 0,
        }
    return shape


# ---------------------------------------------------------------------------
# 1. Large TIFF I/O Backends & Common Utilities
# ---------------------------------------------------------------------------


def test_tifffile_backend_lru_page_cache_header_shapes_and_cached_level_count(
    tmp_path: Path, monkeypatch
) -> None:
    stack_path = tmp_path / "pages.tif"
    with tifffile.TiffWriter(stack_path) as writer:
        for idx in range(5):
            writer.write(np.full((24, 32), idx + 1, dtype=np.uint8))

    backend = TiffFileBackend(stack_path, max_cached_pages=2)
    try:
        # Reading level shapes across pages should use TIFF headers without decoding pixels.
        assert backend.get_page_count() == 5
        for page_idx in range(5):
            backend.set_page(page_idx)
            assert backend.get_level_shape(0) == (32, 24)
        assert len(backend._page_array_cache) == 0

        # Decoding 5 pages must evict older entries so cache stays bounded at 2.
        for page_idx in range(5):
            backend.set_page(page_idx)
            patch = backend.read_region(0, 0, 8, 8, level=0)
            assert int(patch[0, 0]) == page_idx + 1
            assert len(backend._page_array_cache) <= 2

        # Repeated get_level_count() calls should reuse cached probe metadata
        # instead of reopening TiffFile on every pan/zoom frame.
        open_calls = 0
        orig_tiff_file = tifffile.TiffFile

        def _counting_tiff_file(*args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return orig_tiff_file(*args, **kwargs)

        monkeypatch.setattr(tifffile, "TiffFile", _counting_tiff_file)
        assert backend.get_level_count() == 1
        first_opens = open_calls
        assert backend.get_level_count() == 1
        assert backend.get_level_count() == 1
        assert open_calls == first_opens
    finally:
        backend.close()


def test_tifffile_backend_4d_rgb_stack_and_high_bit_thumbnails(tmp_path: Path) -> None:
    rgb_stack_path = tmp_path / "rgb_stack.tif"
    stack = np.zeros((3, 24, 32, 3), dtype=np.uint8)
    stack[0, :, :, 0] = 200
    stack[1, :, :, 1] = 150
    stack[2, :, :, 2] = 100
    tifffile.imwrite(rgb_stack_path, stack, photometric="rgb")

    backend = TiffFileBackend(rgb_stack_path)
    try:
        assert backend.get_page_count() == 3
        assert backend.get_level_shape(0) == (32, 24)
        expected = [(200, 0, 0), (0, 150, 0), (0, 0, 100)]
        for page_idx, rgb in enumerate(expected):
            backend.set_page(page_idx)
            patch = backend.read_region(0, 0, 16, 12, level=0)
            assert patch.shape == (12, 16, 3)
            assert tuple(int(v) for v in patch[0, 0]) == rgb
    finally:
        backend.close()

    # 16-bit RGB and float32 thumbnails must normalize cleanly to uint8.
    rgb16_path = tmp_path / "rgb16.tif"
    rgb16 = np.full((24, 32, 3), 4096, dtype=np.uint16)
    rgb16[0, 0] = (0, 0, 0)
    rgb16[1, 1] = (65535, 32768, 16384)
    tifffile.imwrite(rgb16_path, rgb16, photometric="rgb")
    with TiffFileBackend(rgb16_path) as b16:
        thumb16 = b16.get_thumbnail(max_size=16)
        assert thumb16.dtype == np.uint8
        assert thumb16.ndim == 3 and thumb16.shape[2] == 3

    float_path = tmp_path / "float32.tif"
    flt = np.linspace(0.0, 10.0, 24 * 32, dtype=np.float32).reshape((24, 32))
    tifffile.imwrite(float_path, flt)
    with TiffFileBackend(float_path) as bf:
        thumbf = bf.get_thumbnail(max_size=16)
        assert thumbf.dtype == np.uint8
        assert thumbf.ndim == 2


def test_common_array_to_qimage_edge_cases() -> None:
    _ensure_qapp()

    # Singleton channel (H, W, 1) -> grayscale QImage
    q_single = array_to_qimage(np.full((8, 10, 1), 120, dtype=np.uint8))
    assert not q_single.isNull()
    assert q_single.width() == 10 and q_single.height() == 8

    # Empty array -> null QImage (must not crash)
    q_empty = array_to_qimage(np.zeros((0, 10), dtype=np.uint8))
    assert q_empty.isNull()

    # Bool, uint16, and float32 with NaN normalize cleanly
    assert normalize_array_to_uint8(np.array([[False, True]])).tolist() == [[0, 255]]
    norm_u16 = normalize_array_to_uint8(np.array([[100, 300]], dtype=np.uint16))
    assert norm_u16.dtype == np.uint8 and norm_u16.tolist() == [[0, 255]]
    norm_f = normalize_array_to_uint8(
        np.array([[0.0, float("nan"), 2.0]], dtype=np.float32)
    )
    assert norm_f.dtype == np.uint8 and int(norm_f[0, 2]) == 255


def test_openslide_backend_scales_level_origin_to_level0(
    tmp_path: Path, monkeypatch
) -> None:
    slide_path = tmp_path / "slide.svs"
    slide_path.write_bytes(b"fake")
    recorded_calls: list[tuple[tuple[int, int], int, tuple[int, int]]] = []
    closed_handles: list[bool] = []

    class _FakeOpenSlide:
        def __init__(self, _path: str) -> None:
            self.dimensions = (1024, 1024)
            self.level_count = 2
            self.level_dimensions = [(1024, 1024), (512, 512)]
            self.level_downsamples = [1.0, 2.0]
            self.properties = {}

        def read_region(self, location, level, size):
            recorded_calls.append((tuple(location), int(level), tuple(size)))
            return Image.new("RGBA", size, (10, 20, 30, 255))

        def get_thumbnail(self, size):
            return Image.new("RGB", size, (1, 2, 3))

        def close(self):
            closed_handles.append(True)

    fake_module = types.SimpleNamespace(OpenSlide=_FakeOpenSlide)
    monkeypatch.setitem(sys.modules, "openslide", fake_module)

    backend = OpenSlideBackend(slide_path)
    region = backend.read_region(100, 50, 128, 64, level=1)
    assert region.shape == (64, 128, 4)
    assert recorded_calls[-1] == ((200, 100), 1, (128, 64))

    # Clamping near right/bottom boundary of level 1 (512x512)
    edge = backend.read_region(500, 500, 64, 64, level=1)
    assert edge.shape == (12, 12, 4)
    assert recorded_calls[-1] == ((1000, 1000), 1, (12, 12))

    backend.close()
    assert len(closed_handles) == 1


def test_vips_backend_subifd_pyramids(tmp_path: Path, monkeypatch) -> None:
    tif_path = tmp_path / "pyr.ome.tif"
    tif_path.write_bytes(b"fake")
    opened_subifds: list[int | None] = []

    class _FakeVipsImage:
        def __init__(self, width: int, height: int, subifd: int | None) -> None:
            self.width = width
            self.height = height
            self.bands = 3
            self.format = "uchar"
            self._subifd = subifd

        def get_typeof(self, key: str) -> int:
            return 1 if key == "n-subifds" else 0

        def get(self, key: str):
            if key == "n-subifds":
                return 2
            raise KeyError(key)

        def crop(self, x: int, y: int, w: int, h: int):
            return _FakeVipsCrop(
                w, h, fill=10 + (0 if self._subifd is None else self._subifd + 1)
            )

    class _FakeVipsCrop:
        def __init__(self, w: int, h: int, fill: int) -> None:
            self.width = w
            self.height = h
            self.bands = 3
            self.format = "uchar"
            self._fill = fill

        def numpy(self) -> np.ndarray:
            return np.full((self.height, self.width, 3), self._fill, dtype=np.uint8)

    class _FakeVipsImageClass:
        @staticmethod
        def new_from_file(_path: str, **kwargs):
            subifd = kwargs.get("subifd")
            opened_subifds.append(subifd)
            if subifd is None:
                return _FakeVipsImage(1024, 512, None)
            factor = 2 ** (int(subifd) + 1)
            return _FakeVipsImage(1024 // factor, 512 // factor, int(subifd))

    monkeypatch.setitem(
        sys.modules,
        "pyvips",
        types.SimpleNamespace(Image=_FakeVipsImageClass),
    )

    backend = VipsBackend(tif_path)
    try:
        assert backend.get_level_count() == 3
        assert backend.get_level_shape(0) == (1024, 512)
        assert backend.get_level_shape(1) == (512, 256)
        assert backend.get_level_shape(2) == (256, 128)
        assert backend.capabilities().supports_pyramids is True
        info = backend.probe()
        assert info.levels == 3
        patch = backend.read_region(0, 0, 16, 16, level=1)
        assert patch.shape == (16, 16, 3)
        assert int(patch[0, 0, 0]) == 11
        assert 0 in opened_subifds and 1 in opened_subifds
    finally:
        backend.close()


def test_registry_single_sniff_and_header_only_pillow_probe(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    tif_path = tmp_path / "single_sniff.tif"
    tifffile.imwrite(tif_path, np.zeros((32, 40), dtype=np.uint8))

    sniff_calls = 0
    orig_sniff = large_image_registry.sniff_large_image

    def _counting_sniff(path):
        nonlocal sniff_calls
        sniff_calls += 1
        return orig_sniff(path)

    monkeypatch.setattr(large_image_registry, "sniff_large_image", _counting_sniff)
    result = large_image_registry.load_image_with_backends(tif_path)
    assert not result.qimage.isNull()
    assert sniff_calls == 1

    # PillowImageBackend.probe should not force full pixel decode via load().
    png_path = tmp_path / "sample.png"
    Image.new("RGB", (20, 15), (12, 34, 56)).save(png_path)
    pillow_backend = large_image_registry.PillowImageBackend()

    def _forbid_load(self):
        raise AssertionError("probe() should inspect headers without calling load()")

    monkeypatch.setattr(Image.Image, "load", _forbid_load)
    info = pillow_backend.probe(png_path)
    assert info.width == 20 and info.height == 15 and info.channels == 3


# ---------------------------------------------------------------------------
# 2. Tile Scheduler & Geometry Helpers
# ---------------------------------------------------------------------------


def test_tile_scheduler_preserves_inflight_tile_on_pan_and_drops_prereset() -> None:
    cache: dict[str, str] = {}
    started = threading.Event()
    release = threading.Event()

    def _load(key: str) -> str:
        started.set()
        release.wait(timeout=2.0)
        return f"tile:{key}"

    scheduler = TileRequestScheduler(
        cache_get=cache.get,
        cache_put=cache.__setitem__,
        load_tile=_load,
        async_load=True,
        max_workers=1,
    )
    try:
        # Gen 1 starts loading tile A asynchronously.
        assert scheduler.schedule(["A"]) == {}
        assert started.wait(timeout=2.0)

        # Gen 2 (user pans slightly; A is still visible) must upgrade A's generation.
        assert scheduler.schedule(["A", "B"]) == {}
        release.set()

        # Poll until A completes.
        delivered: dict[str, str] = {}
        for _ in range(50):
            delivered.update(scheduler.take_completed())
            if "A" in delivered:
                break
            threading.Event().wait(0.01)
        assert delivered.get("A") == "tile:A"

        # Now test reset() dropping pre-reset in-flight tiles without poisoning cache.
        cache.clear()
        started.clear()
        release.clear()
        assert scheduler.schedule(["C"]) == {}
        assert started.wait(timeout=2.0)
        scheduler.reset()
        release.set()
        threading.Event().wait(0.05)
        assert scheduler.take_completed() == {}
        assert "C" not in cache

        # A tile that already finished into _completed before take_completed() runs
        # must be promoted and reused on the next schedule() without duplicate loading.
        cache.clear()
        load_calls: list[str] = []

        def _counting_load(key: str) -> str:
            load_calls.append(key)
            return f"tile:{key}"

        reuse_scheduler = TileRequestScheduler(
            cache_get=cache.get,
            cache_put=cache.__setitem__,
            load_tile=_counting_load,
            async_load=True,
            max_workers=1,
        )
        try:
            assert reuse_scheduler.schedule(["D"]) == {}
            for _ in range(100):
                if reuse_scheduler.stats().loads_completed >= 1:
                    break
                threading.Event().wait(0.01)
            assert reuse_scheduler.stats().loads_completed == 1
            assert "D" not in cache  # Still waiting in _completed, not yet polled.

            ready = reuse_scheduler.schedule(["D"], prime_keys=["D"])
            assert ready == {"D": "tile:D"}
            assert cache["D"] == "tile:D"
            assert load_calls == ["D"]
            stats_after = reuse_scheduler.stats()
            assert stats_after.loads_started == 1
            assert stats_after.loads_completed == 1
            assert stats_after.cache_hits == 1
        finally:
            reuse_scheduler.shutdown()
    finally:
        release.set()
        scheduler.shutdown()


def test_tiled_overlay_geometry_offscreen_empty_and_rotated_handles() -> None:
    # Overlay positioned entirely off-screen to the right must return [] (not tile (0,0)).
    keys = visible_tile_keys_for_rect(
        scene_rect=QtCore.QRectF(0.0, 0.0, 200.0, 200.0),
        content_size=(512, 512),
        level_size=(512, 512),
        tile_size=256,
        level=0,
        tx=1000.0,
        ty=0.0,
    )
    assert keys == []

    # Overlay rotated 90 degrees clockwise:
    # local nw(0,0)->(512,0), ne(512,0)->(512,512), se(512,512)->(0,512), sw(0,512)->(0,0)
    corners = {
        "nw": QtCore.QPointF(512.0, 0.0),
        "ne": QtCore.QPointF(512.0, 512.0),
        "se": QtCore.QPointF(0.0, 512.0),
        "sw": QtCore.QPointF(0.0, 0.0),
    }
    center = QtCore.QPointF(256.0, 256.0)
    handles = compute_raster_overlay_handles(
        corners=corners, center=center, view_scale=1.0
    )
    # Top edge (nw->ne) is on the right side (x=512), so top handle must extend in +X.
    assert handles["top"]["center"].x() > 512.0
    assert math.isclose(handles["top"]["center"].y(), 256.0, abs_tol=1e-6)
    # Right edge (ne->se) is on the bottom (y=512), so right handle must extend in +Y.
    assert handles["right"]["center"].y() > 512.0
    assert math.isclose(handles["right"]["center"].x(), 256.0, abs_tol=1e-6)
    # Left edge (nw->sw) is on the top (y=0), so left handle must extend in -Y.
    assert handles["left"]["center"].y() < 0.0
    assert math.isclose(handles["left"]["center"].x(), 256.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. TiledImageView Overlays & Edge Cases
# ---------------------------------------------------------------------------


def test_tiled_image_view_low_zoom_overlay_hidden_async_and_label_bounds(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    base_path = tmp_path / "base_lowzoom.tif"
    overlay_path = tmp_path / "overlay_lowzoom.tif"
    label_path = tmp_path / "label_lowzoom.tif"
    tifffile.imwrite(base_path, np.zeros((64, 64), dtype=np.uint8))
    with tifffile.TiffWriter(overlay_path) as writer:
        writer.write(np.full((64, 64), 100, dtype=np.uint8))
        writer.write(np.full((64, 64), 200, dtype=np.uint8))
    label_arr = np.zeros((64, 64), dtype=np.uint16)
    label_arr[10:20, 10:20] = 315
    tifffile.imwrite(label_path, label_arr)

    view = TiledImageView(tile_size=128)
    view.resize(400, 400)
    base_backend = TiffFileBackend(base_path)
    overlay_backend = TiffFileBackend(overlay_path)
    label_backend = TiffFileBackend(label_path)
    try:
        view.set_backend(base_backend)
        view.set_raster_overlay_layers(
            [
                {
                    "id": "ov1",
                    "name": "overlay",
                    "source_path": str(overlay_path),
                    "backend": overlay_backend,
                    "visible": True,
                    "opacity": 0.75,
                    "z_index": 10.0,
                    "page_index": 0,
                }
            ]
        )
        # Zoom out below 0.2 on a single-level base TIFF while base TIFF IS visible:
        # overlay must still render tiles instead of returning early.
        view.set_zoom_percent(5)
        view.refresh_visible_tiles()
        runtime = view._raster_overlay_layers["ov1"]
        assert len(runtime.tile_items) > 0

        # Hide overlay and inject a late async completion: _poll_pending_tile_results must NOT add items.
        assert view.set_raster_overlay_layer_visible("ov1", False) is True
        assert len(runtime.tile_items) == 0
        fake_key = TileKey(level=0, tx=0, ty=0)
        runtime.current_visible_keys = (fake_key,)
        runtime.tile_scheduler._completed[fake_key] = (
            runtime.tile_scheduler._generation,
            QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888),
        )
        view._poll_pending_tile_results()
        assert len(runtime.tile_items) == 0

        # Show overlay and switch its page in place: scene items must be replaced cleanly.
        assert view.set_raster_overlay_layer_visible("ov1", True) is True
        assert len(runtime.tile_items) > 0
        old_items = list(runtime.tile_items.values())
        assert view.set_raster_overlay_layer_page("ov1", 1) is True
        assert runtime.page_index == 1
        for old_item in old_items:
            assert old_item.scene() is None

        # sync_raster_overlay_pages must remove old scene items and reset cache.
        old_items_sync = list(runtime.tile_items.values())
        view.sync_raster_overlay_pages(base_page=0, base_page_count=2)
        assert runtime.page_index == 0
        for old_item in old_items_sync:
            assert old_item.scene() is None

        # Label overlay: out-of-bounds clicks return None; opacity/selection invalidate bound cache.
        view.set_zoom_percent(100)
        view.set_label_layer(label_backend, opacity=0.5, source_path=str(label_path))
        assert view.label_value_at(QtCore.QPointF(15.0, 15.0)) == 315
        assert view.label_value_at(QtCore.QPointF(-5.0, 15.0)) is None
        assert view.label_value_at(QtCore.QPointF(100.0, 15.0)) is None

        bound_cache = view._label_tile_cache
        view.set_label_layer_opacity(0.0)
        assert view._label_tile_cache is bound_cache
        assert view.label_overlay_state()["opacity"] == 0.0

        view.set_selected_label_value(315)
        assert view._label_tile_cache is bound_cache

        # Hidden label overlay must ignore late async results.
        view.set_label_layer_visible(False)
        assert len(view._label_tile_items) == 0
        view._current_visible_label_keys = (fake_key,)
        view._label_tile_scheduler._completed[fake_key] = (
            view._label_tile_scheduler._generation,
            QtGui.QImage(8, 8, QtGui.QImage.Format_RGBA8888),
        )
        view._poll_pending_tile_results()
        assert len(view._label_tile_items) == 0

        # 1-pixel edge tile with singleton channel must colorize without ValueError.
        edge_tile = np.array([[[0]], [[315]], [[1]]], dtype=np.uint16)
        rgba = colorize_label_image(edge_tile, opacity=0.5)
        assert rgba.shape == (3, 1, 4)
    finally:
        view.close()
        base_backend.close()
        overlay_backend.close()
        label_backend.close()


# ---------------------------------------------------------------------------
# 4. Raster, Label, Layer Dock & Vector Mixin Fixes
# ---------------------------------------------------------------------------


def test_raster_label_zero_opacity_reset_rotation_reorder_remove_and_page(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    base_path = tmp_path / "base_mix.tif"
    layer_a = tmp_path / "layer_a.tif"
    layer_b = tmp_path / "layer_b.tif"
    layer_c = tmp_path / "layer_c.tif"
    label_path = tmp_path / "labels_mix.tif"
    with tifffile.TiffWriter(base_path) as writer:
        writer.write(np.zeros((24, 24), dtype=np.uint8))
        writer.write(np.ones((24, 24), dtype=np.uint8))
    with tifffile.TiffWriter(layer_a) as writer:
        writer.write(np.full((24, 24), 10, dtype=np.uint8))
        writer.write(np.full((24, 24), 20, dtype=np.uint8))
    tifffile.imwrite(layer_b, np.full((24, 24), 30, dtype=np.uint8))
    tifffile.imwrite(layer_c, np.full((24, 24), 40, dtype=np.uint8))
    tifffile.imwrite(label_path, np.ones((24, 24), dtype=np.uint16))

    window = _FullOverlayHost()
    try:
        window.imagePath = str(base_path)
        window.large_image_backend = TiffFileBackend(base_path)
        window.large_image_view.set_backend(window.large_image_backend)
        window.otherData = {
            "raster_image_layers": [
                {
                    "id": "ov_a",
                    "name": "A",
                    "source_path": str(layer_a),
                    "visible": True,
                    "opacity": 0.0,
                    "page_index": 0,
                    "z_index": 10.0,
                    "rotation_deg": 25.0,
                },
                {
                    "id": "ov_b",
                    "name": "B",
                    "source_path": str(layer_b),
                    "visible": True,
                    "opacity": 1.0,
                    "page_index": 0,
                    "z_index": 11.0,
                },
                {
                    "id": "ov_c",
                    "name": "C",
                    "source_path": str(layer_c),
                    "visible": True,
                    "opacity": 1.0,
                    "page_index": 0,
                    "z_index": 12.0,
                },
            ]
        }
        window._restoreRasterImageLayersFromState()

        # opacity=0.0 and rotation_deg=25.0 must survive restore and model projection.
        models = {layer.id: layer for layer in window.rasterOverlayLayers()}
        assert models["ov_a"].opacity == 0.0
        assert math.isclose(models["ov_a"].transform.rotation_deg, 25.0, abs_tol=1e-6)

        # ViewerLayerDockWidget must keep 0% opacity instead of snapping to 100%.
        dock = ViewerLayerDockWidget()
        try:
            dock.set_layers(window._viewerLayerEntries())
            for idx in range(dock.layer_list.count()):
                item = dock.layer_list.item(idx)
                if item.data(QtCore.Qt.UserRole) == "ov_a":
                    dock.layer_list.setCurrentRow(idx)
                    break
            assert dock.opacity_slider.value() == 0
        finally:
            dock.close()

        # Reset Alignment must reset rotation_deg to 0.0 too.
        window._onViewerLayerResetTransformRequested("ov_a")
        models_after_reset = {layer.id: layer for layer in window.rasterOverlayLayers()}
        assert math.isclose(
            models_after_reset["ov_a"].transform.rotation_deg, 0.0, abs_tol=1e-6
        )

        # Reordering ov_a UP by 1 step must place it strictly between ov_b (11) and ov_c (12).
        assert window.moveRasterImageLayer("ov_a", -1) is True
        z_map = {layer.id: layer.z_index for layer in window.viewerLayerModels()}
        assert z_map["ov_b"] < z_map["ov_a"] < z_map["ov_c"]

        # Removing ov_b must NOT overwrite ov_a or ov_c z_index or diverge from runtime.
        z_a_before = z_map["ov_a"]
        z_c_before = z_map["ov_c"]
        assert window.removeRasterImageLayer("ov_b") is True
        z_after_remove = {
            layer.id: layer.z_index for layer in window.viewerLayerModels()
        }
        assert math.isclose(z_after_remove["ov_a"], z_a_before, abs_tol=1e-6)
        assert math.isclose(z_after_remove["ov_c"], z_c_before, abs_tol=1e-6)

        # Explicit overlay page selection must persist (not be clobbered to base_page=0)
        # and reuse the existing open backend.
        backend_before = window.large_image_view._raster_overlay_layers["ov_a"].backend
        assert window.setRasterImageLayerPageIndex("ov_a", 1) is True
        runtime_after = window.large_image_view._raster_overlay_layers["ov_a"]
        assert runtime_after.backend is backend_before
        assert runtime_after.page_index == 1
        assert runtime_after.backend.get_current_page() == 1

        # Label overlay opacity=0.0 preserved through state model & dock setter.
        label_backend = TiffFileBackend(label_path)
        window.large_image_view.set_label_layer(
            label_backend, opacity=0.5, source_path=str(label_path)
        )
        assert window._setLabelImageOverlayOpacity(0.0) is True
        assert window.otherData["label_image_overlay"]["opacity"] == 0.0
        label_model = raster_label_layer_from_state(
            window.otherData["label_image_overlay"]
        )
        assert label_model is not None and label_model.opacity == 0.0
        label_backend.close()
    finally:
        window.close()


def test_vector_overlay_live_shapes_landmark_hide_refit_and_export(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()
    window = _FullOverlayHost()
    try:
        overlay_poly = _make_polygon(
            "region_a",
            [(10.0, 10.0), (40.0, 10.0), (40.0, 40.0)],
            overlay_id="ov_vec",
        )
        ov_pt = _make_point("lm1", 15.0, 15.0, overlay_id="ov_vec")
        img_pt = _make_point("lm1", 20.0, 20.0, overlay_id=None)
        window.canvas.shapes = [overlay_poly, ov_pt, img_pt]
        window.otherData = {
            "svg_overlays": [
                {
                    "id": "ov_vec",
                    "source": str(tmp_path / "atlas.svg"),
                    "source_kind": "svg",
                    "shape_count": 2,
                    "metadata": {"layer_name": "Atlas"},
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

        # Queued tiled refresh must pass LIVE shapes (same object identity as canvas.shapes).
        assert window.setVectorOverlayTransform("ov_vec", tx=5.0, ty=3.0) is True
        QtWidgets.QApplication.processEvents()
        assert window.large_image_view._shapes
        assert window.large_image_view._shapes[0] is overlay_poly

        # Pairing landmarks queues a tiled view refresh and lets us select the pair.
        window.canvas.selectShapes([ov_pt, img_pt])
        pair_id = window.pairSelectedVectorOverlayLandmarks("ov_vec")
        QtWidgets.QApplication.processEvents()
        assert window._selected_overlay_landmark_pair_id == pair_id
        assert len(window.large_image_view._pair_items) == 1

        # Hiding landmark layer while pair is selected must NOT raise AttributeError
        # and must preserve editable_shapes on the overlay record.
        assert window.setVectorOverlayLandmarkLayerVisible("ov_vec", False) is True
        assert window._selected_overlay_landmark_pair_id is None
        records = window._overlay_records()
        assert len(records) == 1
        assert len(records[0].editable_shapes) == 2

        # Removing landmark pair also refreshes tiled view.
        assert window.removeVectorOverlayLandmarkPair("ov_vec", pair_id) is True
        QtWidgets.QApplication.processEvents()
        assert len(window.large_image_view._pair_items) == 0

        # Export polylines (>2 pts -> linestrip, 2 pts -> line) and atomic writes.
        doc = OverlayDocument(
            source_path=str(tmp_path / "atlas.svg"),
            layer_name="Atlas",
            transform=OverlayTransform(),
            shapes=[
                VectorShape(
                    id="p3",
                    kind="polyline",
                    points=[(0.0, 0.0), (10.0, 5.0), (20.0, 0.0)],
                    label="curve",
                ),
                VectorShape(
                    id="p2",
                    kind="polyline",
                    points=[(0.0, 0.0), (10.0, 0.0)],
                    label="seg",
                ),
            ],
        )
        lm_path = export_overlay_document_labelme(doc, tmp_path / "out.labelme.json")
        lm_payload = json.loads(lm_path.read_text(encoding="utf-8"))
        assert lm_payload["shapes"][0]["shape_type"] == "linestrip"
        assert lm_payload["shapes"][1]["shape_type"] == "line"

        json_path = export_overlay_document_json(doc, tmp_path / "out.json")
        assert (
            json.loads(json_path.read_text(encoding="utf-8"))["layer_name"] == "Atlas"
        )

        svg_path = export_overlay_document_svg(doc, tmp_path / "out.svg")
        assert "<polyline" in svg_path.read_text(encoding="utf-8")
    finally:
        window.close()


# ---------------------------------------------------------------------------
# 5. Sidecar Restore & Multipage Page-Switch Persistence
# ---------------------------------------------------------------------------


def test_sidecar_restore_and_multipage_switch_preserve_overlays(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()

    # Case A: Single-page large float32 TIFF with sidecar JSON restores overlays & base visibility
    # without attempting Pillow PNG re-encoding of the large TIFF in LabelFile.
    base_single = tmp_path / "single_base.ome.tiff"
    ov_single = tmp_path / "single_overlay.ome.tiff"
    lbl_single = tmp_path / "single_label.ome.tiff"
    tifffile.imwrite(
        base_single,
        np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape((32, 32)),
        ome=True,
    )
    tifffile.imwrite(ov_single, np.full((32, 32), 7, dtype=np.uint16), ome=True)
    tifffile.imwrite(lbl_single, np.full((32, 32), 3, dtype=np.uint16), ome=True)

    sidecar = base_single.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [],
                "imagePath": base_single.name,
                "imageData": None,
                "imageHeight": 32,
                "imageWidth": 32,
                "base_raster_visible": False,
                "raster_image_layers": [
                    {
                        "id": "ov_saved",
                        "name": "Saved Overlay",
                        "source_path": str(ov_single),
                        "visible": True,
                        "opacity": 0.25,
                        "z_index": 15.5,
                        "page_index": 0,
                        "tx": 2.0,
                        "ty": 3.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "rotation_deg": 12.0,
                    }
                ],
                "label_image_overlay": {
                    "source_path": str(lbl_single),
                    "opacity": 0.0,
                    "visible": True,
                    "page_index": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    win_single = _FullOverlayHost()
    try:
        win_single.loadFile(str(base_single))
        assert win_single.large_image_view.base_raster_visible() is False
        ov_states = win_single.large_image_view.raster_overlay_layers_state()
        assert len(ov_states) == 1
        assert ov_states[0]["id"] == "ov_saved"
        assert math.isclose(ov_states[0]["opacity"], 0.25, abs_tol=1e-6)
        assert math.isclose(ov_states[0]["rotation_deg"], 12.0, abs_tol=1e-6)
        lbl_state = win_single.large_image_view.label_overlay_state()
        assert lbl_state["source_path"] == str(lbl_single)
        assert lbl_state["opacity"] == 0.0
    finally:
        win_single.close()

    # Case B: Multipage TIFF page switch preserves raster_image_layers and base_raster_visible.
    base_multi = tmp_path / "multi_base.ome.tiff"
    ov_multi = tmp_path / "multi_overlay.ome.tiff"
    with tifffile.TiffWriter(base_multi) as writer:
        writer.write(np.zeros((24, 24), dtype=np.uint16))
        writer.write(np.ones((24, 24), dtype=np.uint16))
    with tifffile.TiffWriter(ov_multi) as writer:
        writer.write(np.full((24, 24), 5, dtype=np.uint16))
        writer.write(np.full((24, 24), 9, dtype=np.uint16))

    win_multi = _FullOverlayHost()
    try:
        win_multi.loadFile(str(base_multi))
        assert win_multi.addRasterImageLayersFromPaths([str(ov_multi)]) == 1
        assert win_multi.setBaseRasterImageVisible(False) is True

        assert win_multi.setLargeImagePageNumber(1) is True
        assert win_multi.large_image_view.base_raster_visible() is False
        ov_states = win_multi.large_image_view.raster_overlay_layers_state()
        assert len(ov_states) == 1
        assert ov_states[0]["page_index"] == 1
    finally:
        win_multi.close()


def test_direct_json_loadfile_large_tiff_skips_pillow_reencode(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()

    base_path = tmp_path / "direct_open.ome.tiff"
    ov_path = tmp_path / "direct_overlay.ome.tiff"
    tifffile.imwrite(
        base_path,
        np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape((32, 32)),
        ome=True,
    )
    tifffile.imwrite(ov_path, np.full((32, 32), 5, dtype=np.uint16), ome=True)
    sidecar = base_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [],
                "imagePath": base_path.name,
                "imageData": None,
                "imageHeight": 32,
                "imageWidth": 32,
                "base_raster_visible": False,
                "raster_image_layers": [
                    {
                        "id": "ov_direct",
                        "name": "Direct Overlay",
                        "source_path": str(ov_path),
                        "visible": True,
                        "opacity": 0.4,
                        "z_index": 10.0,
                        "page_index": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    window = _FullOverlayHost()
    try:
        window.loadFile(str(sidecar))
        assert window.labelFile is not None
        assert window.labelFile.imageData is None
        assert window.large_image_view.base_raster_visible() is False
        states = window.large_image_view.raster_overlay_layers_state()
        assert len(states) == 1 and states[0]["id"] == "ov_direct"
    finally:
        window.close()


def test_native_pyvips_pyramid_optimization_and_vips_backend(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()

    assert (
        resolve_fresh_optimized_large_image_path(tmp_path / "does_not_exist.tif")
        is None
    )

    available, reason = pyvips_optimization_available()
    if not available:
        pytest.skip(f"Native libvips unavailable: {reason}")

    cases = [
        ("rgb8", np.full((1024, 1024, 3), (40, 120, 220), dtype=np.uint8), False),
        (
            "low16",
            np.linspace(0, 1000, 1024 * 1024, dtype=np.uint16).reshape((1024, 1024)),
            True,
        ),
        (
            "rgb16",
            np.linspace(0, 4095, 1024 * 1024 * 3, dtype=np.uint16).reshape(
                (1024, 1024, 3)
            ),
            True,
        ),
        ("rgba8", np.full((1024, 1024, 4), (10, 200, 30, 255), dtype=np.uint8), False),
        (
            "flt32",
            np.linspace(0.0, 1.0, 1024 * 1024, dtype=np.float32).reshape((1024, 1024)),
            True,
        ),
    ]
    for name, arr, check_full_contrast in cases:
        src = tmp_path / f"{name}.tif"
        dst = tmp_path / f"{name}.pyramidal.tif"
        tifffile.imwrite(src, arr)
        out = optimize_large_tiff_for_viewing(src, output_path=dst, tile_size=256)
        assert out == dst and dst.exists()
        with VipsBackend(out) as backend:
            assert backend.get_level_count() == 3
            assert backend.get_level_shape(0) == (1024, 1024)
            assert backend.get_level_shape(1) == (512, 512)
            assert backend.get_level_shape(2) == (256, 256)
            assert backend.capabilities().supports_pyramids is True
            r0 = backend.read_region(0, 0, 64, 64, level=0)
            r1 = backend.read_region(0, 0, 64, 64, level=1)
            assert r0.shape[:2] == (64, 64)
            assert r1.shape[:2] == (64, 64)
            empty = backend.read_region(2000, 2000, 64, 64, level=0)
            assert empty.shape[0] == 0 and empty.shape[1] == 0
            thumb = backend.get_thumbnail(max_size=256)
            assert thumb.dtype == np.uint8
            assert max(thumb.shape[:2]) == 256
            if check_full_contrast:
                assert int(thumb.min()) == 0
                assert int(thumb.max()) == 255
            loaded = backend.load()
            assert not loaded.qimage.isNull()
            assert loaded.metadata is not None and loaded.metadata.levels == 3

    # Multipage TIFF stack must still route to TiffFileBackend even when pyvips is available.
    multi_path = tmp_path / "multipage_stack.tif"
    with tifffile.TiffWriter(multi_path) as writer:
        writer.write(np.zeros((64, 64), dtype=np.uint8))
        writer.write(np.ones((64, 64), dtype=np.uint8))
    with large_image_registry.open_large_image(multi_path) as opened:
        assert isinstance(opened, TiffFileBackend)
        assert opened.get_page_count() == 2


def test_tiled_image_view_paints_rotated_handles_overlays_and_unclamped_drag(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _ensure_qapp()

    base_path = tmp_path / "paint_base.tif"
    ov_path = tmp_path / "paint_ov.tif"
    tifffile.imwrite(
        base_path, np.zeros((100, 100, 3), dtype=np.uint8), photometric="rgb"
    )
    red = np.zeros((100, 100, 3), dtype=np.uint8)
    red[:, :, 0] = 240
    tifffile.imwrite(ov_path, red, photometric="rgb")

    window = _FullOverlayHost()
    try:
        window.imagePath = str(base_path)
        window.large_image_backend = TiffFileBackend(base_path)
        view = window.large_image_view
        window.resize(440, 440)
        view.resize(400, 400)
        view.viewport().resize(400, 400)
        view.set_backend(window.large_image_backend)
        window.otherData = {
            "raster_image_layers": [
                {
                    "id": "ov_paint",
                    "name": "Paint Overlay",
                    "source_path": str(ov_path),
                    "visible": True,
                    "opacity": 1.0,
                    "z_index": 10.0,
                    "page_index": 0,
                    "tx": 0.0,
                    "ty": 0.0,
                    "sx": 1.0,
                    "sy": 1.0,
                    "rotation_deg": 0.0,
                }
            ]
        }
        window._restoreRasterImageLayersFromState()
        window._onViewerLayerSelected("ov_paint")
        view.set_zoom_percent(100)
        view.centerOn(50.0, 50.0)
        view.refresh_visible_tiles()
        QtWidgets.QApplication.processEvents()

        def _render_view() -> QtGui.QImage:
            img = QtGui.QImage(view.viewport().size(), QtGui.QImage.Format_ARGB32)
            img.fill(QtCore.Qt.black)
            painter = QtGui.QPainter(img)
            try:
                view.render(painter)
            finally:
                painter.end()
            return img

        def _pixel_at_scene(
            rendered: QtGui.QImage, sx: float, sy: float
        ) -> QtGui.QColor:
            vp = view.mapFromScene(QtCore.QPointF(sx, sy))
            return rendered.pixelColor(int(vp.x()), int(vp.y()))

        # 1. Verify overlay actually paints red at opacity=1.0 and disappears at opacity=0.0.
        rendered_opaque = _render_view()
        center_px = _pixel_at_scene(rendered_opaque, 50.0, 50.0)
        assert (
            center_px.red() > 180 and center_px.green() < 40 and center_px.blue() < 40
        )

        assert window.setRasterImageLayerOpacity("ov_paint", 0.0) is True
        rendered_transparent = _render_view()
        center_px_zero = _pixel_at_scene(rendered_transparent, 50.0, 50.0)
        assert center_px_zero.red() < 20

        # 2. Rotate overlay 90 deg, enable arrow mode, render foreground handles and verify
        #    blue handle pixels appear at rotated handle positions (top on +X edge, rotate further +X).
        assert window.setRasterImageLayerOpacity("ov_paint", 0.5) is True
        assert (
            window.setRasterImageLayerTransform("ov_paint", rotation_deg=90.0) is True
        )
        view.set_raster_overlay_arrow_mode(True)
        rendered_handles = _render_view()
        runtime = view._raster_overlay_layers["ov_paint"]
        handles = view._raster_overlay_arrow_handles(runtime)
        for handle_name in ("top", "right", "bottom", "left", "rotate"):
            hc = handles[handle_name]["center"]
            c = _pixel_at_scene(rendered_handles, hc.x(), hc.y())
            assert c.blue() > 150, (
                f"Expected blue handle pixel for {handle_name} at ({hc.x()}, {hc.y()}), "
                f"got RGB=({c.red()}, {c.green()}, {c.blue()})"
            )

        # 3. Real mouse drag of the rotate handle OUTSIDE sceneRect() must rotate unclamped.
        def _mouse_drag(start_scene: QtCore.QPointF, end_scene: QtCore.QPointF) -> None:
            p0 = view.mapFromScene(start_scene)
            p1 = view.mapFromScene(end_scene)
            vp = view.viewport()
            press = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress,
                QtCore.QPointF(p0),
                QtCore.QPointF(vp.mapToGlobal(p0)),
                QtCore.Qt.LeftButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
            move = QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                QtCore.QPointF(p1),
                QtCore.QPointF(vp.mapToGlobal(p1)),
                QtCore.Qt.NoButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease,
                QtCore.QPointF(p1),
                QtCore.QPointF(vp.mapToGlobal(p1)),
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
            )
            view.mousePressEvent(press)
            view.mouseMoveEvent(move)
            view.mouseReleaseEvent(release)

        rot_center = handles["rotate"]["center"]
        assert rot_center.x() > 100.0  # strictly outside [0, 100] sceneRect
        _mouse_drag(rot_center, QtCore.QPointF(50.0, 140.0))
        assert (
            abs(runtime.rotation_deg - 180.0) < 2.0
            or abs(runtime.rotation_deg + 180.0) < 2.0
        )

        # 4. Real mouse drag of overlay body outside sceneRect() must translate unclamped.
        view.set_raster_overlay_arrow_mode(False)
        tx_before = runtime.tx
        _mouse_drag(QtCore.QPointF(50.0, 50.0), QtCore.QPointF(-40.0, 50.0))
        assert runtime.tx < tx_before - 70.0
    finally:
        window.close()
