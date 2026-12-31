"""Tests for canvas video-frame editing, paintable masks, before/after wipe, and export."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, List

import cv2
import numpy as np
from PIL import Image
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.controllers.canvas_enrichment_controller import (
    CanvasEnrichmentController,
)
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.shape import Shape
from annolid.gui.widgets.canvas import Canvas
from annolid.gui.widgets.canvas_context_menu import build_canvas_context_menu
from annolid.gui.widgets.image_editing_widget import (
    ImageEditingConfig,
    ImageEditingDockWidget,
)
from annolid.image_editing.types import ImageEditRequest, ImageEditResult
from annolid.services.video_frame_edits import (
    VideoFrameEditStore,
    _resolve_ffmpeg_executable,
    export_edited_video,
)


def _write_synthetic_video(
    path: Path,
    colors_rgb: list[tuple[int, int, int]],
    *,
    size: tuple[int, int] = (64, 48),
) -> None:
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    assert writer.isOpened()
    try:
        for r, g, b in colors_rgb:
            frame = np.full((h, w, 3), (b, g, r), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _qimage_from_rgb(
    color: tuple[int, int, int], size: tuple[int, int] = (64, 48)
) -> QtGui.QImage:
    w, h = size
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor(*color))
    return img


# ---------------------------------------------------------------------------
# VideoFrameEditStore persistence, undo/redo, traversal safety & MP4 export
# ---------------------------------------------------------------------------


def test_video_frame_edit_store_persistence_undo_redo_and_security(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "results" / "edited_frames"
    store = VideoFrameEditStore(store_dir, video_path=tmp_path / "sample.mp4")

    img_v1 = Image.new("RGB", (32, 32), (200, 20, 20))
    img_v2 = Image.new("RGB", (32, 32), (20, 200, 20))

    e1 = store.apply_edit(5, img_v1, prompt="red pass", mode="image_to_image", seed=1)
    assert e1.image_path.is_file()
    assert store.has_edit(5) is True
    assert store.can_undo(5) is True
    assert store.can_redo(5) is False

    store.apply_edit(5, img_v2, prompt="green pass", mode="inpaint", seed=2)
    loaded_v2 = store.get_edited_image(5)
    assert loaded_v2 is not None and loaded_v2.getpixel((4, 4)) == (20, 200, 20)

    # Undo back to v1, then undo back to original (None), then redo forward.
    u1 = store.undo(5)
    assert u1 is not None
    assert store.get_edited_image(5).getpixel((4, 4)) == (200, 20, 20)
    assert store.can_redo(5) is True

    u0 = store.undo(5)
    assert u0 is None
    assert store.has_edit(5) is False

    r1 = store.redo(5)
    assert r1 is not None
    assert store.get_edited_image(5).getpixel((4, 4)) == (200, 20, 20)

    # Revert is undoable.
    assert store.revert_frame(5) is True
    assert store.has_edit(5) is False
    assert store.undo(5) is not None
    assert store.has_edit(5) is True

    # Reload from manifest.json preserves saved entries and ignores traversal paths.
    manifest = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["frames"].append(
        {"frame_index": 99, "image_relpath": "../../outside.png", "prompt": "evil"}
    )
    (store_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    reloaded = VideoFrameEditStore(store_dir)
    assert reloaded.has_edit(5) is True
    assert reloaded.has_edit(99) is False
    assert [e.frame_index for e in reloaded.list_edited_frames()] == [5]


def test_export_edited_video_substitutes_edited_frames_and_guards_source(
    tmp_path: Path,
) -> None:
    src_video = tmp_path / "arena.mp4"
    out_video = tmp_path / "arena_edited.mp4"
    _write_synthetic_video(
        src_video,
        [(20, 20, 220), (20, 20, 220), (20, 20, 220), (20, 20, 220)],
    )
    src_bytes_before = src_video.read_bytes()

    store = VideoFrameEditStore(tmp_path / "edits", video_path=src_video)
    store.apply_edit(1, Image.new("RGB", (64, 48), (230, 30, 30)), prompt="red frame 1")
    store.apply_edit(
        3, Image.new("RGB", (64, 48), (30, 230, 30)), prompt="green frame 3"
    )

    # Source == output is rejected to keep edits strictly non-destructive.
    with pytest.raises(ValueError, match="must be different"):
        export_edited_video(src_video, src_video, store)

    progress_seen: List[tuple[int, int]] = []
    summary = export_edited_video(
        src_video,
        out_video,
        store,
        progress_callback=lambda cur, tot: progress_seen.append((cur, tot)),
    )
    assert summary["total_frames"] == 4
    assert summary["edited_frames_applied"] == 2
    assert out_video.is_file()
    assert src_video.read_bytes() == src_bytes_before
    assert len(progress_seen) == 4

    cap = cv2.VideoCapture(str(out_video))
    frames_rgb = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(frames_rgb) == 4
    # Frame 0 & 2 remain blue; frame 1 is red; frame 3 is green (accounting for mp4v compression).
    assert frames_rgb[0][24, 32, 2] > 170
    assert frames_rgb[1][24, 32, 0] > 170
    assert frames_rgb[2][24, 32, 2] > 170
    assert frames_rgb[3][24, 32, 1] > 170

    # Cancellation raises InterruptedError and does not leave output file behind.
    cancelled_out = tmp_path / "cancelled.mp4"
    with pytest.raises(InterruptedError):
        export_edited_video(src_video, cancelled_out, store, cancel_check=lambda: True)
    assert not cancelled_out.exists()
    assert summary["audio_preserved"] is False


def test_video_frame_edit_store_bounded_history_eviction(tmp_path: Path) -> None:
    store_dir = tmp_path / "bounded_edits"
    store = VideoFrameEditStore(store_dir, max_history_per_frame=2)

    colors = [(10, 0, 0), (50, 0, 0), (100, 0, 0), (200, 0, 0)]
    for i, rgb in enumerate(colors):
        store.apply_edit(0, Image.new("RGB", (16, 16), rgb), prompt=f"rev {i}")

    history_files = list((store_dir / "history").glob("*.png"))
    assert len(history_files) == 2

    # Undoing twice steps back through the 2 kept snapshots: (100,0,0) then (50,0,0).
    assert store.undo(0) is not None
    assert store.get_edited_image(0).getpixel((2, 2)) == (100, 0, 0)
    assert store.undo(0) is not None
    assert store.get_edited_image(0).getpixel((2, 2)) == (50, 0, 0)
    assert store.can_undo(0) is False


def test_export_edited_video_preserves_audio_track(tmp_path: Path) -> None:
    ffmpeg = _resolve_ffmpeg_executable()
    if not ffmpeg:
        pytest.skip("ffmpeg binary not available in test environment")

    src_av = tmp_path / "with_audio.mp4"
    create_proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x48:r=10:d=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.6",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(src_av),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert create_proc.returncode == 0, create_proc.stderr
    src_bytes_before = src_av.read_bytes()

    store = VideoFrameEditStore(tmp_path / "av_edits", video_path=src_av)
    store.apply_edit(2, Image.new("RGB", (64, 48), (235, 25, 25)), prompt="red frame 2")

    def _has_audio_stream(video_path: Path) -> bool:
        probe = subprocess.run(
            [ffmpeg, "-i", str(video_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return "Audio:" in (probe.stderr or "")

    assert _has_audio_stream(src_av) is True

    out_av = tmp_path / "with_audio_edited.mp4"
    summary = export_edited_video(src_av, out_av, store, preserve_audio=True)
    assert summary["audio_preserved"] is True
    assert summary["edited_frames_applied"] == 1
    assert out_av.is_file()
    assert src_av.read_bytes() == src_bytes_before
    assert _has_audio_stream(out_av) is True

    # Verify edited frame 2 actually turned red while frame 0 stayed blue.
    cap = cv2.VideoCapture(str(out_av))
    frames_rgb = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(frames_rgb) >= 4
    assert frames_rgb[0][24, 32, 2] > 170
    assert frames_rgb[2][24, 32, 0] > 170

    # Explicit preserve_audio=False produces a video-only file.
    out_silent = tmp_path / "silent_edited.mp4"
    silent_summary = export_edited_video(
        src_av, out_silent, store, preserve_audio=False
    )
    assert silent_summary["audio_preserved"] is False
    assert _has_audio_stream(out_silent) is False


# ---------------------------------------------------------------------------
# Canvas paintable edit-mask brush, shape import & before/after split wipe
# ---------------------------------------------------------------------------


def test_canvas_edit_mask_brush_eraser_shape_import_and_split_wipe(qapp) -> None:
    canvas = Canvas()
    canvas.resize(200, 160)
    edited_pm = QtGui.QPixmap.fromImage(_qimage_from_rgb((220, 40, 40), (80, 60)))
    orig_pm = QtGui.QPixmap.fromImage(_qimage_from_rgb((30, 50, 220), (80, 60)))
    canvas.loadPixmap(edited_pm)

    mask_signals: List[bool] = []
    split_signals: List[float] = []
    canvas.editMaskChanged.connect(lambda: mask_signals.append(True))
    canvas.frameCompareSplitChanged.connect(split_signals.append)

    class _FakeMouseEvent:
        def __init__(self, button=QtCore.Qt.LeftButton) -> None:
            self._btn = button
            self.accepted = False

        def button(self):
            return self._btn

        def accept(self) -> None:
            self.accepted = True

    # 1. Paint a brush stroke onto the canvas.
    canvas.setEditMaskTool("brush", brush_radius=8)
    assert canvas.isEditMaskModeActive() is True
    assert canvas._handle_frame_edit_mouse_press(
        _FakeMouseEvent(), QtCore.QPointF(20.0, 20.0)
    )
    assert canvas._handle_frame_edit_mouse_move(
        _FakeMouseEvent(), QtCore.QPointF(50.0, 20.0)
    )
    assert canvas._handle_frame_edit_mouse_release(_FakeMouseEvent())
    assert canvas.hasEditMask() is True
    cov_after_brush = canvas.editMaskCoverageRatio()
    assert cov_after_brush > 0.05
    pil_mask = canvas.getEditMaskImage()
    assert pil_mask is not None and pil_mask.size == (80, 60)
    assert pil_mask.getpixel((35, 20)) == 255
    assert pil_mask.getpixel((2, 55)) == 0
    assert len(mask_signals) >= 1

    # 2. Eraser removes painted pixels; Undo stroke restores them.
    canvas.setEditMaskTool("eraser", brush_radius=10)
    canvas._handle_frame_edit_mouse_press(_FakeMouseEvent(), QtCore.QPointF(35.0, 20.0))
    canvas._handle_frame_edit_mouse_release(_FakeMouseEvent())
    assert canvas.editMaskCoverageRatio() < cov_after_brush
    assert canvas.undoEditMaskStroke() is True
    assert canvas.editMaskCoverageRatio() == pytest.approx(cov_after_brush)

    # 3. Invert & Clear work cleanly.
    assert canvas.invertEditMask() is True
    assert canvas.getEditMaskImage().getpixel((2, 55)) == 255
    canvas.clearEditMask()
    assert canvas.hasEditMask() is False

    # 4. Import selected polygon shape into paintable edit mask.
    poly = Shape(label="mouse", shape_type="polygon")
    poly.points = [
        QtCore.QPointF(10, 10),
        QtCore.QPointF(40, 10),
        QtCore.QPointF(40, 40),
        QtCore.QPointF(10, 40),
    ]
    canvas.shapes = [poly]
    canvas.selectedShapes = [poly]
    assert canvas.importSelectedShapesToEditMask() is True
    assert canvas.getEditMaskImage().getpixel((25, 25)) == 255

    # 5. Interactive Before/After split-wipe dragging & rendering.
    canvas.setEditMaskTool(None)
    canvas.setFrameComparePixmap(orig_pm, enabled=True, split_ratio=0.5)
    assert canvas.isFrameCompareEnabled() is True
    # Press directly on the divider (x = 40.0) and drag to x = 60.0 (ratio = 0.75).
    assert canvas._handle_frame_edit_mouse_press(
        _FakeMouseEvent(), QtCore.QPointF(40.0, 30.0)
    )
    assert canvas._handle_frame_edit_mouse_move(
        _FakeMouseEvent(), QtCore.QPointF(60.0, 30.0)
    )
    assert canvas._handle_frame_edit_mouse_release(_FakeMouseEvent())
    assert canvas.frameCompareSplit() == pytest.approx(0.75, abs=0.02)
    assert len(split_signals) >= 1

    # Render canvas paintEvent with both edit mask & Before/After overlay active.
    grabbed = canvas.grab()
    assert not grabbed.isNull()


# ---------------------------------------------------------------------------
# End-to-end video frame edit integration with playback, shapes & dock
# ---------------------------------------------------------------------------


def test_video_frame_canvas_edit_preserves_shapes_persists_across_seek_and_range(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "mouse_clip.mp4"
    results_dir = tmp_path / "mouse_clip_results"
    results_dir.mkdir()
    _write_synthetic_video(
        video_path,
        [(20, 40, 200), (20, 40, 200), (20, 40, 200), (20, 40, 200)],
    )

    class _VideoCanvasWindow(MediaWorkflowMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(video_path)
            self.video_results_folder = results_dir
            self.num_frames = 4
            self.frame_number = 1
            self.filename = str(results_dir / "mouse_clip_results_000000001.png")
            self.imagePath = self.filename
            self.image = _qimage_from_rgb((20, 40, 200))
            self.imageData = self.image
            self.canvas = Canvas(self)
            self.canvas.loadPixmap(QtGui.QPixmap.fromImage(self.image))
            self.settings = QtCore.QSettings(
                str(tmp_path / "win.ini"), QtCore.QSettings.IniFormat
            )
            self._config = {}
            self.jumped_frames: List[int] = []

        def _get_pil_image_from_state(self) -> Image.Image:
            return Image.new("RGB", (64, 48), (20, 40, 200))

        def setFrameNumber(self, idx: int) -> None:
            self.jumped_frames.append(int(idx))
            self.frame_number = int(idx)

    win = _VideoCanvasWindow()
    dock = ImageEditingDockWidget(win)
    win.image_editing_dock = dock

    # Place an existing annotation polygon on frame #1.
    poly = Shape(label="mouse_1", shape_type="polygon")
    poly.points = [
        QtCore.QPointF(5, 5),
        QtCore.QPointF(25, 5),
        QtCore.QPointF(25, 25),
        QtCore.QPointF(5, 25),
    ]
    win.canvas.shapes = [poly]
    win.canvas.selectedShapes = [poly]

    # Apply a DreamLite2 edited frame to frame #1 non-destructively.
    edited_png = tmp_path / "dreamlite2_out.png"
    Image.new("RGB", (64, 48), (220, 180, 30)).save(edited_png)
    assert (
        win.apply_edited_frame_to_canvas(
            str(edited_png),
            preserve_annotations=True,
            prompt="warm arena floor",
            mode="image_to_image",
            variant="mobile",
            seed=7,
        )
        is True
    )

    # Annotations and frame metadata are strictly preserved!
    assert len(win.canvas.shapes) == 1
    assert win.canvas.shapes[0].label == "mouse_1"
    assert win.frame_number == 1
    assert win.filename.endswith("000000001.png")
    assert win.has_edited_video_frame(1) is True
    assert win.canvas._frame_compare_pixmap is not None
    assert "Frame #1" in dock.editor_widget.frame_status_label.text()
    assert "Edited" in dock.editor_widget.frame_status_label.text()
    assert dock.editor_widget.edited_frames_list.count() == 1
    assert dock.editor_widget.export_video_button.isEnabled() is True

    # Context menu offers DreamLite2 inpaint + Revert Frame to Original.
    menu = build_canvas_context_menu(win.canvas, win)
    action_texts = [a.text() for a in menu.actions()]
    assert any("Inpaint Selected Region (DreamLite2)" in t for t in action_texts)
    assert any("Revert Frame to Original" in t for t in action_texts)

    # Stepping to frame #2 (unedited) then back to frame #1 restores persisted edit!
    controller = CanvasEnrichmentController(win)
    win.frame_number = 2
    controller.image_to_canvas_body(
        qimage=_qimage_from_rgb((20, 40, 200)),
        filename=results_dir / "mouse_clip_results_000000002.png",
        frame_number=2,
        prev_shapes=[],
        render_started_ts=0.0,
    )
    assert win.image.pixelColor(10, 10).blue() == 200

    win.frame_number = 1
    controller.image_to_canvas_body(
        qimage=_qimage_from_rgb((20, 40, 200)),
        filename=results_dir / "mouse_clip_results_000000001.png",
        frame_number=1,
        prev_shapes=[],
        render_started_ts=0.0,
    )
    assert win.image.pixelColor(10, 10).red() == 220
    assert win._original_frame_qimage.pixelColor(10, 10).blue() == 200

    # Show Edited toggle switches cleanly between Original and Edited without losing edits.
    win.set_show_edited_video_frames(False)
    assert win.image.pixelColor(10, 10).blue() == 200
    win.set_show_edited_video_frames(True)
    assert win.image.pixelColor(10, 10).red() == 220

    # Undo / Redo / Revert work cleanly.
    assert win.undo_canvas_frame_edit() is True
    assert win.image.pixelColor(10, 10).blue() == 200
    assert win.redo_canvas_frame_edit() is True
    assert win.image.pixelColor(10, 10).red() == 220
    assert win.revert_canvas_frame_edit() is True
    assert win.has_edited_video_frame(1) is False

    # Dock _resolve_inpaint_mask combines painted brush mask + selected shape!
    win.canvas.shapes = [poly]
    win.canvas.selectedShapes = [poly]
    painted = np.zeros((48, 64), dtype=np.uint8)
    painted[30:42, 40:56] = 255
    win.canvas.setEditMaskFromArray(painted)
    combined_mask = dock._resolve_inpaint_mask(Image.new("RGB", (64, 48)))
    assert combined_mask.getpixel((15, 15)) == 255  # from selected shape
    assert combined_mask.getpixel((48, 36)) == 255  # from painted brush mask
    assert combined_mask.getpixel((60, 2)) == 0

    # Frame-range batch edit persists edited frames cleanly across stride=2.
    class _FakeRangeBackend:
        def run(self, request: ImageEditRequest, **_kw: Any) -> ImageEditResult:
            return ImageEditResult(
                images=[Image.new("RGB", (64, 48), (15, 210, 90))],
                meta={"backend": "dreamlite2", "variant": "mobile", "seed": 42},
            )

        def unload(self) -> None:
            pass

    monkeypatch.setattr(dock, "_get_backend", lambda _cfg: _FakeRangeBackend())
    store = win.get_video_frame_edit_store(create=True)
    cfg = ImageEditingConfig(
        variant="mobile",
        mode="image_to_image",
        prompt="denoise arena",
        negative_prompt="",
        width=None,
        height=None,
        steps=4,
        cfg_scale=1.0,
        text_guidance_scale=1.0,
        image_guidance_scale=1.0,
        seed=42,
        num_images=1,
    )
    range_res = dock._run_frame_range_job(
        cfg, str(video_path), store, 0, 3, 2, None, None
    )
    assert range_res.edited_frames == [0, 2]
    assert store.has_edit(0) is True
    assert store.has_edit(2) is True
    assert store.has_edit(3) is False

    # Clicking edited frame row jumps to that frame.
    dock.refresh_canvas_frame_state()
    first_item = dock.editor_widget.edited_frames_list.item(0)
    dock.editor_widget._on_edited_frame_clicked(first_item)
    assert win.jumped_frames == [0]

    dock.shutdown()


def test_canvas_brush_shortcuts_mode_handoff_and_dock_sync(
    qapp, tmp_path: Path
) -> None:
    class _SimpleCanvasWindow(MediaWorkflowMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = None
            self.image = _qimage_from_rgb((40, 80, 120), (80, 60))
            self.imageData = self.image
            self.imagePath = str(tmp_path / "frame.png")
            self.filename = self.imagePath
            self.canvas = Canvas(self)
            self.canvas.loadPixmap(QtGui.QPixmap.fromImage(self.image))
            self.settings = QtCore.QSettings(
                str(tmp_path / "dock_sync.ini"), QtCore.QSettings.IniFormat
            )

    win = _SimpleCanvasWindow()
    dock = ImageEditingDockWidget(win)
    win.image_editing_dock = dock

    # Activate brush through dock -> canvas and button stay synced.
    dock.set_mask_brush_active(True)
    assert win.canvas.editMaskTool() == "brush"
    assert dock.editor_widget.mask_brush_button.isChecked() is True
    initial_radius = win.canvas.editMaskBrushRadius()

    # ']' grows brush radius and syncs dock spinbox.
    grow_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_BracketRight, QtCore.Qt.NoModifier, "]"
    )
    win.canvas.keyPressEvent(grow_ev)
    assert grow_ev.isAccepted() is True
    grown_radius = win.canvas.editMaskBrushRadius()
    assert grown_radius > initial_radius
    assert dock.editor_widget.brush_size_spin.value() == grown_radius

    # '[' shrinks brush radius and syncs dock spinbox.
    shrink_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_BracketLeft, QtCore.Qt.NoModifier, "["
    )
    win.canvas.keyPressEvent(shrink_ev)
    assert shrink_ev.isAccepted() is True
    assert win.canvas.editMaskBrushRadius() < grown_radius
    assert (
        dock.editor_widget.brush_size_spin.value() == win.canvas.editMaskBrushRadius()
    )

    # Esc exits edit-mask brush mode and unchecks dock button.
    esc_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier
    )
    win.canvas.keyPressEvent(esc_ev)
    assert esc_ev.isAccepted() is True
    assert win.canvas.isEditMaskModeActive() is False
    assert dock.editor_widget.mask_brush_button.isChecked() is False

    # Switching canvas into draw mode (setEditing(False)) auto-exits eraser mode & syncs dock.
    win.canvas.setEditMaskTool("eraser")
    assert dock.editor_widget.mask_eraser_button.isChecked() is True
    win.canvas.setEditing(False)
    assert win.canvas.isEditMaskModeActive() is False
    assert dock.editor_widget.mask_eraser_button.isChecked() is False

    # Context menu "Stop Edit Mask Brush" unchecks dock button via signal.
    dock.set_mask_brush_active(True)
    assert dock.editor_widget.mask_brush_button.isChecked() is True
    menu = build_canvas_context_menu(win.canvas, win)
    stop_action = next(a for a in menu.actions() if a.text() == "Stop Edit Mask Brush")
    stop_action.trigger()
    assert win.canvas.isEditMaskModeActive() is False
    assert dock.editor_widget.mask_brush_button.isChecked() is False

    dock.shutdown()


def test_single_image_edit_undo_redo_revert_and_source_switch_reset(
    qapp, tmp_path: Path
) -> None:
    img_a = tmp_path / "img_a.png"
    img_b = tmp_path / "img_b.png"
    img_c = tmp_path / "img_c.png"
    edit_1 = tmp_path / "edit_1.png"
    edit_2 = tmp_path / "edit_2.png"
    edit_b = tmp_path / "edit_b.png"
    Image.new("RGB", (40, 30), (10, 20, 210)).save(img_a)
    Image.new("RGB", (40, 30), (10, 190, 30)).save(img_b)
    Image.new("RGB", (40, 30), (150, 150, 150)).save(img_c)
    Image.new("RGB", (40, 30), (220, 30, 30)).save(edit_1)
    Image.new("RGB", (40, 30), (230, 210, 20)).save(edit_2)
    Image.new("RGB", (40, 30), (190, 30, 190)).save(edit_b)

    class _SingleImageWindow(MediaWorkflowMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = None
            self.imagePath = str(img_a)
            self.filename = str(img_a)
            self.image = QtGui.QImage(str(img_a))
            self.imageData = self.image
            self.canvas = Canvas(self)
            self.canvas.loadPixmap(QtGui.QPixmap.fromImage(self.image))
            self.settings = QtCore.QSettings(
                str(tmp_path / "single.ini"), QtCore.QSettings.IniFormat
            )

    win = _SingleImageWindow()
    dock = ImageEditingDockWidget(win)
    win.image_editing_dock = dock

    poly = Shape(label="roi", shape_type="polygon")
    poly.points = [
        QtCore.QPointF(2, 2),
        QtCore.QPointF(12, 2),
        QtCore.QPointF(12, 12),
        QtCore.QPointF(2, 12),
    ]
    win.canvas.shapes = [poly]

    # Edit img_a twice; shapes remain intact.
    assert win.apply_edited_frame_to_canvas(str(edit_1)) is True
    assert win.apply_edited_frame_to_canvas(str(edit_2)) is True
    assert len(win.canvas.shapes) == 1
    assert win.has_edited_video_frame() is True
    assert win.image.pixelColor(5, 5).red() == 230

    # Revert sets has_edited_video_frame() -> False, blocks duplicate revert, and is undoable.
    assert win.revert_canvas_frame_edit() is True
    assert win.image.pixelColor(5, 5).blue() == 210
    assert win.has_edited_video_frame() is False
    assert dock.editor_widget.revert_frame_button.isEnabled() is False
    assert win.revert_canvas_frame_edit() is False
    assert win.can_undo_canvas_frame_edit() is True

    # Undoing the revert restores edit_2.
    assert win.undo_canvas_frame_edit() is True
    assert win.has_edited_video_frame() is True
    assert win.image.pixelColor(5, 5).red() == 230

    # Switch to a different standalone image (img_b): edit history & baseline reset cleanly.
    win.imagePath = str(img_b)
    win.filename = str(img_b)
    win.image = QtGui.QImage(str(img_b))
    win.imageData = win.image
    win.canvas.loadPixmap(QtGui.QPixmap.fromImage(win.image))

    assert win.has_edited_video_frame() is False
    assert win.can_undo_canvas_frame_edit() is False
    assert win.can_redo_canvas_frame_edit() is False

    # Editing img_b and reverting restores img_b (green), never stale img_a (blue)!
    assert win.apply_edited_frame_to_canvas(str(edit_b)) is True
    assert win.image.pixelColor(5, 5).red() == 190
    assert win.revert_canvas_frame_edit() is True
    assert win.image.pixelColor(5, 5).green() == 190
    assert win.image.pixelColor(5, 5).blue() == 30

    # display_generated_image also clears single-image edit stacks & updates win.image.
    win.dirty = False
    win.display_generated_image(str(img_c))
    assert win.image.pixelColor(5, 5).red() == 150
    assert win.has_edited_video_frame() is False
    assert win.can_undo_canvas_frame_edit() is False

    dock.shutdown()
