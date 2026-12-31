from __future__ import annotations

import base64
from collections import deque
import copy
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio.v2 as imageio
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

import annolid.gui.mixins.canvas_workflow_mixin as canvas_workflow_module
from annolid.gui.label_image_overlay import colorize_label_image
from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin
from annolid.gui.mixins.depth_sam_proxy_mixin import DepthSamProxyMixin
from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
from annolid.gui.shape import MaskShape, Shape
from annolid.gui.widgets.advanced_parameters_dialog import AdvancedParametersDialog
from annolid.gui.widgets.canvas_overlays import CanvasOverlayMixin
from annolid.gui.widgets.depth_manager import DepthManager
from annolid.gui.widgets.optical_flow_dialog import FlowOptionsDialog
from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager
from annolid.motion import flow_runner
from annolid.motion.optical_flow import OpticalFlowPreferences
from annolid.realtime.perception import PerceptionProcess, RecordingState
from annolid.utils import draw

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _write_synthetic_video(
    path: Path, *, num_frames: int = 4, width: int = 64, height: int = 48
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.circle(frame, (16 + idx * 4, 24), 8, (240, 180, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


# ---------------------------------------------------------------------------
# Mask overlay & draw.py helpers
# ---------------------------------------------------------------------------


def test_draw_get_label_color_is_deterministic_across_calls() -> None:
    label_a, color_a = draw.get_label_color("mouse_left:1")
    label_b, color_b = draw.get_label_color("mouse_left:1")
    label_c, color_c = draw.get_label_color("mouse_left:2")

    assert label_a == "mouse_left:1"
    assert label_b == "mouse_left:1"
    assert color_a == color_b
    # Prefix before ':' determines the stable bucket.
    assert color_a == color_c
    assert label_c == "mouse_left:2"

    expected_bucket = draw._stable_label_bucket("mouse_left", 100)
    assert color_a == draw.compute_color_for_labels(expected_bucket)


def test_draw_binary_masks_handles_none_identities_bool_masks_and_true_alpha() -> None:
    base = np.full((32, 40, 3), 250, dtype=np.uint8)
    bool_mask = np.zeros((32, 40), dtype=bool)
    bool_mask[8:16, 10:20] = True
    u8_mask_3d = np.zeros((16, 20, 1), dtype=np.uint8)
    u8_mask_3d[10:14, 12:18, 0] = 255

    # in_place=False preserves the original frame; identities=None never crashes.
    blended = draw.draw_binary_masks(
        base,
        [bool_mask, u8_mask_3d],
        identities=None,
        alpha=0.5,
        colors=[(0, 0, 200), (200, 0, 0)],
        draw_contour=True,
        in_place=False,
    )

    assert np.array_equal(base, np.full((32, 40, 3), 250, dtype=np.uint8))
    # Unmasked corner remains untouched.
    assert tuple(blended[0, 0]) == (250, 250, 250)
    # Interior of bool_mask is true alpha blended (0.5 * 250 + 0.5 * (0, 0, 200) = (125, 125, 225)),
    # NOT additively washed out to (250, 250, 255).
    assert tuple(blended[12, 15]) == (125, 125, 225)
    # Resized 3D uint8 mask also rendered inside the bottom-right region.
    assert tuple(blended[24, 30]) == (225, 125, 125)


def test_draw_boxes_handles_none_identities_and_no_wraparound_track_line() -> None:
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    tracks = {0: deque([(10, 10), (70, 10)], maxlen=32)}

    # Adding a third point at (70, 70) forms an L-shape; previously j==0 drew a
    # bogus diagonal from points[-1]=(70, 70) back to points[0]=(10, 10).
    out = draw.draw_boxes(
        img,
        [[65, 65, 75, 75]],
        identities=None,
        draw_track=True,
        points=tracks,
    )

    assert len(tracks[0]) == 3
    # Midpoint on the top horizontal track segment (40, 10) must be drawn.
    assert int(out[10, 40].sum()) > 0
    # Midpoint on the bogus closing diagonal (40, 40) must stay black!
    assert int(out[40, 40].sum()) == 0


def test_draw_flow_clamps_mismatched_shapes_and_draws_arrowheads() -> None:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    smaller_flow = np.zeros((24, 32, 2), dtype=np.float32)
    smaller_flow[:, :, 0] = 8.0

    # Must not raise IndexError when flow is smaller than image.
    vis_plain = draw.draw_flow(img, smaller_flow, step=16, draw_arrowheads=False)
    vis_heads = draw.draw_flow(img, smaller_flow, step=16, draw_arrowheads=True)
    assert vis_plain.shape == img.shape
    assert int(vis_heads.sum()) > int(vis_plain.sum())

    # 4-channel in-place drawing writes alpha directly into channel 3.
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    flow_rgba = np.zeros((32, 32, 2), dtype=np.float32)
    flow_rgba[:, :, 0] = 6.0
    out_rgba = draw.draw_flow(
        rgba,
        flow_rgba,
        step=16,
        quiver=(0, 100, 0, 180),
        in_place=True,
        draw_arrowheads=True,
        dot_color=(0, 255, 0, 180),
    )
    assert out_rgba is rgba
    assert int(rgba[..., 3].max()) == 180
    assert int(rgba[0, 0, 3]) == 0


# ---------------------------------------------------------------------------
# MaskShape & Shape caching and boundary correctness
# ---------------------------------------------------------------------------


def test_mask_shape_caches_render_handles_uint8_255_and_zero_scale(
    monkeypatch,
) -> None:
    _ensure_qapp()
    mask_u8 = np.zeros((40, 48), dtype=np.uint8)
    # Include both interior region and top-edge touching pixels (y=0) to verify
    # ROI erosion matches full-frame cv2.erode exactly.
    mask_u8[0:10, 4:16] = 255
    mask_u8[18:32, 20:36] = 255

    erode_calls = 0
    real_erode = cv2.erode

    def _counting_erode(*args, **kwargs):
        nonlocal erode_calls
        erode_calls += 1
        return real_erode(*args, **kwargs)

    monkeypatch.setattr(cv2, "erode", _counting_erode)

    ms = MaskShape(label="mouse")
    ms.setScaleMask(0, mask_u8)  # scale=0 must not raise ZeroDivisionError

    canvas_img = QtGui.QImage(48, 40, QtGui.QImage.Format_ARGB32)
    canvas_img.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(canvas_img)
    try:
        ms.paint(painter)
        ms.paint(painter)
        ms.paint(painter)
    finally:
        painter.end()

    # Only computed once across 3 paints!
    assert erode_calls == 1
    assert ms._sam_mask_paint_cache is not None
    # Interior pixel uses mask_color; boundary pixel uses boundary_color (previously
    # uint8 {0, 255} * 255 overflowed to 1 and rendered completely empty!).
    assert tuple(ms.rgba_mask[25, 28]) == tuple(ms.mask_color)
    assert tuple(ms.rgba_mask[18, 28]) == tuple(ms.boundary_color)

    # Verify pixel-exact parity with full-frame cv2.erode.
    expected_eroded = real_erode(mask_u8, np.ones((5, 5), dtype=np.uint8), iterations=1)
    expected_rgba = np.zeros((40, 48, 4), dtype=np.uint8)
    expected_rgba[mask_u8 > 128] = ms.mask_color
    expected_rgba[(mask_u8 > 128) & (expected_eroded <= 128)] = ms.boundary_color
    assert np.array_equal(ms.rgba_mask, expected_rgba)

    # Updating the mask invalidates the cache.
    new_mask = np.zeros((40, 48), dtype=bool)
    new_mask[10:20, 10:20] = True
    ms.setScaleMask(1, new_mask)
    assert ms._sam_mask_paint_cache is None
    assert ms.getQImageMask() is not None
    assert erode_calls == 2

    # Deepcopy must succeed and reset cache to None.
    cloned = copy.deepcopy(ms)
    assert cloned._sam_mask_paint_cache is None
    assert cloned.mask is not None


def test_shape_mask_paint_caches_contour_path_and_pixmap(monkeypatch) -> None:
    _ensure_qapp()
    arr = np.zeros((20, 24), dtype=bool)
    arr[4:16, 5:19] = True
    shape = Shape(label="cell", shape_type="mask")
    shape.points = [QtCore.QPointF(10, 12), QtCore.QPointF(34, 32)]
    shape.mask = arr

    contour_calls = 0
    import annolid.gui.shape as shape_module

    real_find = shape_module._find_mask_contours

    def _counting_find(mask_bool):
        nonlocal contour_calls
        contour_calls += 1
        return real_find(mask_bool)

    monkeypatch.setattr(shape_module, "_find_mask_contours", _counting_find)

    target = QtGui.QImage(64, 64, QtGui.QImage.Format_ARGB32)
    target.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(target)
    try:
        shape.paint(painter)
        first_path = shape._mask_paint_cache["contour_path"]
        assert first_path is not None and not first_path.isEmpty()
        assert shape._mask_paint_cache["qpixmap"] is not None

        # Second paint with same style hits full cache.
        shape.paint(painter)
        assert contour_calls == 1

        # Changing selection color reuses cached contours and contour_path!
        shape.selected = True
        shape.paint(painter)
        assert contour_calls == 1
        assert shape._mask_paint_cache["contour_path"] is first_path
    finally:
        painter.end()

    cloned = copy.deepcopy(shape)
    assert cloned._mask_paint_cache is None


# ---------------------------------------------------------------------------
# Label image colorization & realtime perception mask overlay
# ---------------------------------------------------------------------------


def test_colorize_label_image_never_maps_multiples_of_256_to_black() -> None:
    labels = np.array([[0, 1, 255], [256, 512, 768]], dtype=np.uint16)
    rgba = colorize_label_image(labels, opacity=0.5, selected_label=256)

    assert rgba.shape == (2, 3, 4)
    # Background stays fully transparent black.
    assert tuple(rgba[0, 0]) == (0, 0, 0, 0)
    # Multiples of 256 must get non-black visible foreground colors.
    for row, col in ((1, 0), (1, 1), (1, 2)):
        assert int(rgba[row, col, :3].sum()) > 0
    # Selected label 256 is highlighted while other foreground labels are dimmed.
    assert int(rgba[1, 0, 3]) >= 210
    assert int(rgba[0, 1, 3]) < int(rgba[1, 0, 3])

    # Empty image fast-path.
    empty = colorize_label_image(np.zeros((8, 8), dtype=np.uint16))
    assert not np.any(empty)


def test_realtime_perception_mask_overlay_preserves_unmasked_background() -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __len__(self) -> int:
            return len(self._arr)

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        def __init__(self, cls_ids: list[int]) -> None:
            self.cls = cls_ids

        def __len__(self) -> int:
            return len(self.cls)

    # Place mask and background probes in the bottom-right, clear of top-left HUD text.
    frame = np.full((220, 220, 3), 200, dtype=np.uint8)
    mask_arr = np.zeros((1, 220, 220), dtype=np.float32)
    mask_arr[0, 150:190, 150:190] = 1.0

    # Construct a lightweight PerceptionProcess instance without initializing models.
    rp = PerceptionProcess.__new__(PerceptionProcess)
    rp.config = SimpleNamespace(
        enable_segmentation=True,
        target_behaviors={"grooming"},
    )
    rp.class_names = {0: "grooming", 1: "walking"}
    rp.metrics = SimpleNamespace(fps_history=[30.0])
    rp.video_source = SimpleNamespace(state=SimpleNamespace(name="RUNNING"))
    rp.recording_manager = SimpleNamespace(
        state=RecordingState.STOPPED,
        should_process_frames=lambda: True,
    )

    # Case 1: detection is NOT in target_behaviors -> background must NOT darken by 30%.
    res_other = SimpleNamespace(
        plot=lambda: frame.copy(),
        masks=SimpleNamespace(data=_FakeTensor(mask_arr)),
        boxes=_FakeBoxes([1]),
    )
    out_other = rp._visualize_results(res_other, frame, show_window=False)
    assert tuple(out_other[210, 210]) == (200, 200, 200)
    assert tuple(out_other[170, 170]) == (200, 200, 200)

    # Case 2: detection IS in target_behaviors -> masked region blended, unmasked intact.
    res_target = SimpleNamespace(
        plot=lambda: frame.copy(),
        masks=SimpleNamespace(data=_FakeTensor(mask_arr)),
        boxes=_FakeBoxes([0]),
    )
    out_target = rp._visualize_results(res_target, frame, show_window=False)
    assert tuple(out_target[210, 210]) == (200, 200, 200)
    # Color (255, 0, 0) blended at alpha=0.3 over (200, 200, 200) -> (216, 140, 140)
    assert tuple(out_target[170, 170]) == (216, 140, 140)


# ---------------------------------------------------------------------------
# Optical flow visualization, runner, canvas overlays & GUI tools
# ---------------------------------------------------------------------------


def test_flow_runner_quiver_rgba_hsv_colorwheel_and_large_percentile(
    tmp_path: Path,
) -> None:
    flow = np.zeros((32, 48, 2), dtype=np.float32)
    flow[8:24, 12:36, 0] = 6.0
    flow[8:24, 12:36, 1] = -3.0

    # Quiver RGBA draws directly with alpha on vector pixels and 0 on background.
    quiver = flow_runner.flow_to_quiver_rgba(flow, opacity=80, step=8, gain=1.0)
    assert quiver.shape == (32, 48, 4)
    assert quiver.dtype == np.uint8
    assert int(quiver[0, 0, 3]) == 0
    assert int(quiver[..., 3].max()) == int(0.8 * 255)

    # Zero-motion quiver returns completely transparent RGBA.
    zero_quiver = flow_runner.flow_to_quiver_rgba(
        np.zeros((24, 24, 2), dtype=np.float32), opacity=70
    )
    assert not np.any(zero_quiver)

    # Precomputed (mag, ang_deg) matches internal cartToPolar and never mutates caller array.
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    ang_before = ang.copy()
    hsv_default = flow_runner.flow_to_color(flow, max_mag=8.0)
    hsv_cached = flow_runner.flow_to_color(flow, max_mag=8.0, mag=mag, ang_deg=ang)
    assert np.array_equal(hsv_default, hsv_cached)
    assert np.array_equal(ang, ang_before)

    # Colorwheel mode and fade_static RGBA suppress milky white haze on static pixels.
    cw_rgb = flow_runner.render_flow_overlay(
        flow, visualization="colorwheel", max_mag=8.0
    )
    assert cw_rgb.shape == (32, 48, 3)
    cw_rgba = flow_runner.render_flow_overlay(
        flow,
        visualization="colorwheel",
        opacity=70,
        max_mag=8.0,
        as_rgba=True,
        fade_static=True,
    )
    assert cw_rgba.shape == (32, 48, 4)
    assert int(cw_rgba[0, 0, 3]) == 0  # static corner transparent
    assert int(cw_rgba[16, 24, 3]) > 150  # moving center visible

    # Large-frame strided percentile stays fast and finite.
    large_mag = np.linspace(0.0, 10.0, 300 * 300, dtype=np.float32).reshape(300, 300)
    p95 = flow_runner._fast_percentile(large_mag, 95.0)
    assert 9.3 <= p95 <= 9.7

    # CLI colorwheel + atomic CSV leaves no leaked temp files.
    video_path = _write_synthetic_video(tmp_path / "clip.mp4", num_frames=4)
    csv_path = tmp_path / "flow.csv"
    flow_runner.main(
        [
            "--video",
            str(video_path),
            "--viz",
            "colorwheel",
            "--csv",
            str(csv_path),
        ]
    )
    assert csv_path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_canvas_overlay_mixin_accepts_rgb_rgba_and_scales_mismatched_size() -> None:
    _ensure_qapp()

    class _OverlayCanvas(CanvasOverlayMixin):
        def __init__(self) -> None:
            self.pixmap = QtGui.QPixmap(32, 24)
            self.pixmap.fill(QtCore.Qt.black)
            self.update_count = 0

        def update(self) -> None:
            self.update_count += 1

    canvas = _OverlayCanvas()
    # RGB overlay works cleanly.
    rgb = np.full((12, 16, 3), 120, dtype=np.uint8)
    canvas.setFlowPreviewOverlay(rgb)
    assert canvas._flow_preview_pixmap is not None
    assert canvas._flow_preview_pixmap.width() == 16
    assert canvas._flow_preview_pixmap.height() == 12

    # Invalid shape clears safely instead of crashing.
    canvas.setFlowPreviewOverlay(np.zeros((10, 10), dtype=np.uint8))
    assert canvas._flow_preview_pixmap is None

    # Smaller RGBA overlay scales to fill the entire base pixmap rect when drawn.
    small_rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    small_rgba[:, :] = (0, 255, 0, 255)
    canvas.setFlowPreviewOverlay(small_rgba)

    out_img = QtGui.QImage(32, 24, QtGui.QImage.Format_ARGB32)
    out_img.fill(QtCore.Qt.black)
    painter = QtGui.QPainter(out_img)
    try:
        canvas._draw_raster_overlays(painter)
    finally:
        painter.end()

    # Bottom-right pixel (30, 22) beyond the 16x12 unscaled bounds must be green!
    px = QtGui.QColor(out_img.pixel(30, 22))
    assert px.green() == 255


def test_optical_flow_tool_overlay_cache_visibility_coalescing_and_dialog(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()

    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = None
            self.set_calls = 0

        def setFlowPreviewOverlay(self, overlay) -> None:
            self.last_overlay = overlay
            self.set_calls += 1

    class _WindowStub(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _CanvasStub()
            self.flow_visualization = "hsv"
            self.flow_opacity = 65
            self.flow_stable_hsv = True
            self.flow_quiver_step = 8
            self.flow_quiver_gain = 1.0
            self.frame_number = 1
            self.last_frame_set = None

        def set_frame_number(self, idx: int) -> None:
            self.last_frame_set = int(idx)
            self.frame_number = int(idx)

    ndjson_path = tmp_path / "clip_flow.ndjson"
    flow1 = np.full((20, 24, 2), 2.5, dtype=np.float32)
    rec1 = flow_runner._build_flow_record("clip.mp4", 1, flow1, 20, 24)
    ndjson_path.write_text(json.dumps(rec1) + "\n", encoding="utf-8")

    window = _WindowStub()
    manager = OpticalFlowManager(window)
    tool = manager.optical_flow_tool
    tool._load_records_from_path(ndjson_path)

    render_calls = 0
    real_render = flow_runner.render_flow_overlay

    def _counting_render(*args, **kwargs):
        nonlocal render_calls
        render_calls += 1
        return real_render(*args, **kwargs)

    import annolid.gui.widgets.optical_flow_tool as oft_module

    monkeypatch.setattr(oft_module, "render_flow_overlay", _counting_render)

    # First call renders and caches; second call hits rendered overlay cache.
    tool.update_overlay_for_frame(1)
    tool.update_overlay_for_frame(1)
    assert render_calls == 1
    assert window.canvas.last_overlay is not None

    # Changing opacity invalidates the rendered cache automatically.
    window.flow_opacity = 40
    tool.update_overlay_for_frame(1)
    assert render_calls == 2

    # Hiding overlay clears canvas without losing indexed records; showing restores from cache.
    manager.set_overlay_visible(False)
    assert manager.is_overlay_visible() is False
    assert window.canvas.last_overlay is None
    assert manager.has_overlay_for_frame(1) is True

    manager.set_overlay_visible(True)
    assert window.canvas.last_overlay is not None
    assert render_calls == 2  # served straight from rendered overlay cache!

    # Live preview coalescing delivers the newest queued payload when drained.
    stale = np.zeros((8, 8, 4), dtype=np.uint8)
    fresh = np.full((8, 8, 4), 200, dtype=np.uint8)
    with tool._preview_lock:
        tool._pending_live_preview = {"overlay": stale, "frame_index": 2}
        tool._pending_live_preview = {"overlay": fresh, "frame_index": 5}
        tool._live_preview_queued = True
    tool._on_preview(None)
    assert window.last_frame_set == 5
    assert window.canvas.last_overlay is not None
    assert int(window.canvas.last_overlay[0, 0, 0]) == 200

    # Worker finished reloads NDJSON and refreshes active frame overlay.
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *_a, **_k: None)
    window.frame_number = 1
    window.canvas.last_overlay = None
    tool._active_ndjson_path = ndjson_path
    tool._on_worker_finished("done")
    assert window.canvas.last_overlay is not None

    # Preferences & FlowOptionsDialog support colorwheel and odd poly_n/winsize.
    prefs_from_even = OpticalFlowPreferences.from_source(
        {"visualization": "colorwheel", "farneback_poly_n": 4}
    )
    assert prefs_from_even.visualization == "colorwheel"
    assert prefs_from_even.farneback_poly_n == 5

    dlg = FlowOptionsDialog(
        default_viz="colorwheel",
        default_winsize=14,
        default_poly_n=4,
    )
    dlg.accept()
    dlg_prefs = dlg.preferences()
    assert dlg_prefs is not None
    assert dlg_prefs.visualization == "colorwheel"
    assert dlg_prefs.farneback_winsize == 15
    assert dlg_prefs.farneback_poly_n == 5


def test_depth_manager_indexed_ndjson_cache_and_canvas_workflow_skips_rgb(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()

    # Create a real compressed 16-bit PNG depth payload like Depth-Anything NDJSON.
    depth_u16 = np.linspace(0, 65535, 16 * 20, dtype=np.uint16).reshape(16, 20)
    buf = io.BytesIO()
    imageio.imwrite(buf, depth_u16, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    video_file = tmp_path / "trial.mp4"
    video_file.write_bytes(b"")
    depth_dir = tmp_path / "trial"
    depth_dir.mkdir()
    depth_ndjson = depth_dir / "depth.ndjson"
    record = {
        "frame_index": 3,
        "imageHeight": 24,
        "imageWidth": 32,
        "otherData": {
            "depth_map": {
                "image_data": b64_png,
                "scale": {"min": 0.5, "max": 4.5},
            }
        },
    }
    depth_ndjson.write_text(
        "{corrupt line\n" + json.dumps(record) + "\n", encoding="utf-8"
    )

    class _CanvasStub:
        def __init__(self) -> None:
            self.pixmap = QtGui.QPixmap(32, 24)
            self.pixmap.fill(QtCore.Qt.black)
            self._depth_preview_pixmap = None
            self._flow_preview_pixmap = None
            self.last_depth_overlay = None

        def setDepthPreviewOverlay(self, overlay) -> None:
            self.last_depth_overlay = overlay
            self._depth_preview_pixmap = overlay

    class _WindowStub(QtWidgets.QWidget, CanvasWorkflowMixin):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(video_file)
            self.canvas = _CanvasStub()
            self.large_image_view = None
            self.optical_flow_manager = None
            self.frame_number = 3

        def _refresh_behavior_overlay(self, frame_number: int | None = None) -> None:
            _ = frame_number

    window = _WindowStub()
    dm = DepthManager(window)
    window.depth_manager = dm
    dm.load_depth_ndjson_records()

    # Byte-offset indexed without storing raw JSON payloads in _depth_ndjson_records.
    assert dm._depth_ndjson_records == {}
    assert dm.has_overlay_for_frame(3) is True
    assert dm.has_overlay_for_frame(9) is False

    # CanvasWorkflowMixin must skip convert_qt_image_to_rgb_cv_image because
    # DepthManager.requires_frame_rgb is False!
    def _forbid_convert(_qimg):
        raise AssertionError("Should not convert QImage to RGB for DepthManager")

    monkeypatch.setattr(
        canvas_workflow_module, "convert_qt_image_to_rgb_cv_image", _forbid_convert
    )

    qimg = QtGui.QImage(32, 24, QtGui.QImage.Format_RGB32)
    qimg.fill(QtGui.qRgb(10, 20, 30))
    window._run_visual_overlay_enrichment(frame_number=3, qimage=qimg)

    assert window.canvas.last_depth_overlay is not None
    assert window.canvas.last_depth_overlay.shape == (24, 32, 4)
    assert int(window.canvas.last_depth_overlay[0, 0, 3]) == 200

    # Second lookup hits _depth_overlay_cache without re-decoding PNG bytes.
    decode_calls = 0
    real_load = dm._load_depth_overlay_from_record

    def _counting_load(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(dm, "_load_depth_overlay_from_record", _counting_load)
    dm.update_overlay_for_frame(3)
    assert decode_calls == 0

    # Switching to a frame without depth clears the stale depth preview overlay.
    window._run_visual_overlay_enrichment(frame_number=9, qimage=qimg)
    assert window.canvas._depth_preview_pixmap is None

    # Visibility toggle hides and restores depth overlay cleanly.
    dm.update_overlay_for_frame(3)
    assert window.canvas.last_depth_overlay is not None
    dm.set_overlay_visible(False)
    assert window.canvas.last_depth_overlay is None
    dm.set_overlay_visible(True)
    assert window.canvas.last_depth_overlay is not None


def test_advanced_parameters_dialog_optical_flow_accessor_and_alias() -> None:
    _ensure_qapp()
    dialog = AdvancedParametersDialog()
    dialog.compute_optical_flow = False
    assert dialog.is_compute_optical_flow_enabled() is False
    assert dialog.is_compute_optiocal_flow_enabled() is False
    dialog.compute_optical_flow = True
    assert dialog.is_compute_optical_flow_enabled() is True
    assert dialog.is_compute_optiocal_flow_enabled() is True


def test_canvas_overlay_mixin_hidpi_device_pixel_ratio_alignment() -> None:
    _ensure_qapp()

    class _HiDPICanvas(CanvasOverlayMixin):
        def __init__(self) -> None:
            # 64x48 physical pixels at DPR 2.0 => 32x24 logical canvas coordinates.
            self.pixmap = QtGui.QPixmap(64, 48)
            self.pixmap.fill(QtCore.Qt.black)
            self.pixmap.setDevicePixelRatio(2.0)

        def update(self) -> None:
            return None

    canvas = _HiDPICanvas()
    rgba = np.zeros((24, 32, 4), dtype=np.uint8)
    rgba[:, :] = (0, 255, 0, 255)
    canvas.setFlowPreviewOverlay(rgba)

    # Render onto a 64x48 canvas target: the HiDPI overlay must stay inside the
    # 32x24 logical frame rect and never overshoot into (40, 30).
    out_img = QtGui.QImage(64, 48, QtGui.QImage.Format_ARGB32)
    out_img.fill(QtCore.Qt.black)
    painter = QtGui.QPainter(out_img)
    try:
        canvas._draw_raster_overlays(painter)
    finally:
        painter.end()

    assert QtGui.QColor(out_img.pixel(16, 12)).green() == 255
    assert QtGui.QColor(out_img.pixel(30, 22)).green() == 255
    assert QtGui.QColor(out_img.pixel(40, 30)).green() == 0


def test_optical_flow_live_rgba_stop_record_override_and_menu_toggle(
    tmp_path: Path,
) -> None:
    _ensure_qapp()

    # 1. Live preview with preview_as_rgba=True + fade_static=True emits 4-channel RGBA
    #    with transparent static pixels.
    video_path = _write_synthetic_video(tmp_path / "live.mp4", num_frames=3)
    previews: list[dict] = []
    flow_runner.process_video_flow(
        str(video_path),
        visualization="hsv",
        preview_as_rgba=True,
        fade_static=True,
        preview_callback=previews.append,
    )
    assert len(previews) == 2
    first_ov = previews[0]["overlay"]
    assert first_ov.shape == (48, 64, 4)
    assert int(first_ov[0, 0, 3]) == 0

    # 2. Record override invalidation, stop cleanup, and menu action sync.
    class _CanvasStub:
        def __init__(self) -> None:
            self.last_overlay = None

        def setFlowPreviewOverlay(self, overlay) -> None:
            self.last_overlay = overlay

    class _WindowStub(QtWidgets.QWidget, ToolingDialogsMixin):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _CanvasStub()
            self.flow_visualization = "hsv"
            self.flow_opacity = 70
            self.flow_stable_hsv = False
            self.flow_quiver_step = 8
            self.flow_quiver_gain = 1.0
            self.frame_number = 1
            action = QtWidgets.QAction("Show Optical Flow Overlay", self)
            action.setCheckable(True)
            action.setChecked(True)
            self.actions = SimpleNamespace(toggle_optical_flow_overlay_visible=action)

    window = _WindowStub()
    manager = OpticalFlowManager(window)
    window.optical_flow_manager = manager
    tool = manager.optical_flow_tool

    rec_pos = flow_runner._build_flow_record(
        "live.mp4", 1, np.full((16, 16, 2), 3.0, dtype=np.float32), 16, 16
    )
    rec_neg = flow_runner._build_flow_record(
        "live.mp4", 1, np.full((16, 16, 2), -3.0, dtype=np.float32), 16, 16
    )
    tool._records[1] = rec_pos
    tool.update_overlay_for_frame(1)
    ov_pos = window.canvas.last_overlay.copy()

    # Directly replacing _records[1] must invalidate caches and produce a distinct color.
    tool._records[1] = rec_neg
    tool.update_overlay_for_frame(1)
    ov_neg = window.canvas.last_overlay.copy()
    assert not np.array_equal(ov_pos, ov_neg)

    # Menu toggle slot hides and restores overlay and syncs QAction state.
    window.toggleOpticalFlowOverlayVisible(False)
    assert manager.is_overlay_visible() is False
    assert window.actions.toggle_optical_flow_overlay_visible.isChecked() is False
    assert window.canvas.last_overlay is None

    window.toggleOpticalFlowOverlayVisible(True)
    assert manager.is_overlay_visible() is True
    assert window.actions.toggle_optical_flow_overlay_visible.isChecked() is True
    assert window.canvas.last_overlay is not None

    # Cancelled run clears orphaned live preview when active frame has no record.
    window.frame_number = 99
    window.canvas.last_overlay = np.ones((8, 8, 4), dtype=np.uint8)
    tool._stop_requested = True
    tool._on_worker_finished("Stopped")
    assert window.canvas.last_overlay is None


def test_depth_manager_clear_coalescing_error_restore_override_and_menu_toggle(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()

    def _make_depth_record(frame_idx: int, hi_val: int) -> dict:
        depth_u16 = np.zeros((16, 20), dtype=np.uint16)
        depth_u16[4:12, 5:15] = hi_val
        buf = io.BytesIO()
        imageio.imwrite(buf, depth_u16, format="PNG")
        return {
            "frame_index": frame_idx,
            "imageHeight": 16,
            "imageWidth": 20,
            "otherData": {
                "depth_map": {
                    "image_data": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "scale": {"min": 0.0, "max": 10.0},
                }
            },
        }

    class _CanvasStub:
        def __init__(self) -> None:
            self.pixmap = QtGui.QPixmap(20, 16)
            self.pixmap.fill(QtCore.Qt.black)
            self.last_depth_overlay = None
            self.loaded_pixmaps = 0

        def setDepthPreviewOverlay(self, overlay) -> None:
            self.last_depth_overlay = overlay

        def loadPixmap(self, pixmap, clear_shapes=False) -> None:
            _ = clear_shapes
            self.pixmap = pixmap
            self.loaded_pixmaps += 1

    class _WindowStub(QtWidgets.QWidget, DepthSamProxyMixin):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(tmp_path / "clip.mp4")
            self.filename = ""
            self.canvas = _CanvasStub()
            self.frame_number = 2
            action = QtWidgets.QAction("Show Depth Overlay", self)
            action.setCheckable(True)
            action.setChecked(True)
            self.actions = SimpleNamespace(toggle_depth_overlay_visible=action)

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a, **_k: None)

    window = _WindowStub()
    dm = DepthManager(window)
    window.depth_manager = dm

    # Directly replacing _depth_ndjson_records[2] invalidates cache cleanly.
    dm._depth_ndjson_records[2] = _make_depth_record(2, 10000)
    dm.update_overlay_for_frame(2)
    ov_a = window.canvas.last_depth_overlay.copy()

    dm._depth_ndjson_records[2] = _make_depth_record(2, 65000)
    dm.update_overlay_for_frame(2)
    assert window.canvas.last_depth_overlay is not None
    assert len(dm._depth_overlay_cache) >= 2
    assert ov_a.shape == (16, 20, 4)

    # Menu toggle slot syncs action and overlay visibility.
    window.toggleDepthOverlayVisible(False)
    assert dm.is_overlay_visible() is False
    assert window.actions.toggle_depth_overlay_visible.isChecked() is False
    assert window.canvas.last_depth_overlay is None

    window.toggleDepthOverlayVisible(True)
    assert dm.is_overlay_visible() is True
    assert window.actions.toggle_depth_overlay_visible.isChecked() is True
    assert window.canvas.last_depth_overlay is not None

    # Live depth preview coalescing delivers only the newest frame payload.
    with dm._preview_lock:
        dm._pending_live_preview = {
            "overlay": np.zeros((16, 20, 3), dtype=np.uint8),
            "frame_index": 4,
        }
        dm._pending_live_preview = {
            "overlay": np.full((16, 20, 3), 180, dtype=np.uint8),
            "frame_index": 7,
        }
        dm._live_preview_queued = True
    dm._handle_depth_preview(None)
    assert window.frame_number == 7
    assert window.canvas.loaded_pixmaps == 1

    # On worker error after streaming preview, _restore_canvas_frame is invoked.
    restored = []
    monkeypatch.setattr(dm, "_restore_canvas_frame", lambda: restored.append(True))
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *_a, **_k: None)
    dm._depth_preview_active = True
    dm._handle_video_depth_finished(
        RuntimeError("depth failed"), output_dir=str(tmp_path), worker_thread=None
    )
    assert restored == [True]
    assert dm._depth_preview_active is False

    # clear() drops indexed/in-memory records, caches, and canvas overlay.
    dm._depth_ndjson_records[2] = _make_depth_record(2, 50000)
    dm.update_overlay_for_frame(2)
    assert window.canvas.last_depth_overlay is not None
    dm.clear()
    assert dm._depth_ndjson_records == {}
    assert dm._depth_record_offsets == {}
    assert dm._depth_overlay_cache == {}
    assert window.canvas.last_depth_overlay is None


def test_depth_colormap_compat_without_legacy_cm_get_cmap(monkeypatch) -> None:
    import ast
    import matplotlib

    # DepthManager module must keep annolid.depth lazy (no eager torch/matplotlib import).
    dm_src = Path("annolid/gui/widgets/depth_manager.py").read_text(encoding="utf-8")
    tree = ast.parse(dm_src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("annolid.depth")

    # Simulate Matplotlib 3.9+ where matplotlib.cm.get_cmap was removed.
    from annolid.depth import run as depth_run_mod

    monkeypatch.delattr(matplotlib.cm, "get_cmap", raising=False)
    cmap = depth_run_mod._get_colormap("inferno")
    rgba = cmap(0.5)
    assert len(rgba) == 4

    colored, d_min, d_max = depth_run_mod._colorize_depth_map(
        np.linspace(0.0, 5.0, 16, dtype=np.float32).reshape(4, 4),
        grayscale=False,
    )
    assert colored.shape == (4, 4, 3)
    assert colored.dtype == np.uint8
    assert d_max > d_min
