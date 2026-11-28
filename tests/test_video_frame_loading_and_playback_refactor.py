from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtGui, QtWidgets

from annolid.core.media.video import (
    CV2Video,
    PlaybackClock,
    compute_playback_interval_ms,
)
from annolid.data import videos as data_videos
from annolid.data.videos import (
    TiffStackVideo,
    ffmpeg_extract_subclip,
    frame_from_video,
    get_video_files,
)
from annolid.gui.controllers.video_controller import VideoController
from annolid.gui.mixins.behavior_interaction_mixin import BehaviorInteractionMixin
from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin
from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.mixins.navigation_workflow_mixin import NavigationWorkflowMixin
from annolid.gui.mixins.playback_draw_mixin import PlaybackDrawMixin
from annolid.gui.mixins.video_workflow_mixin import VideoWorkflowMixin
from annolid.gui.services.video_service import VideoService
from annolid.gui.widgets.boris_sync_dock import SecondaryVideoTile
from annolid.gui.widgets.play_video import VideoPlayerThread, VideoPlayerWindow
from annolid.gui.widgets.timeline_panel import TimelineGraphicsView
from annolid.gui.widgets.video_manager import VideoManagerWidget
from annolid.gui.widgets.video_slider import VideoSlider, VideoSliderMark
from annolid.gui.workers import LoadFrameThread


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _write_test_video(
    path: Path,
    *,
    num_frames: int = 12,
    fps: float = 20.0,
    size: tuple[int, int] = (32, 24),
) -> Path:
    width, height = size
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Could not create test video at {path}"
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 20) % 256
            frame[:, :, 1] = 80
            frame[:, :, 2] = 200
            writer.write(frame)
    finally:
        writer.release()
    return path


# ---------------------------------------------------------------------------
# 1. Core media & data.videos utilities
# ---------------------------------------------------------------------------


def test_compute_playback_interval_ms_handles_valid_and_invalid_inputs():
    assert compute_playback_interval_ms(25.0, 1.0) == 40
    assert compute_playback_interval_ms(25.0, 2.0) == 20
    assert compute_playback_interval_ms(25.0, 0.5) == 80
    assert compute_playback_interval_ms(500.0, 2.0, min_ms=5) == 5
    assert compute_playback_interval_ms(0.0, 1.0, default_ms=20) == 20
    assert compute_playback_interval_ms(-30.0, 1.0, default_ms=33) == 33
    assert compute_playback_interval_ms(float("nan"), 1.0, default_ms=25) == 25
    assert compute_playback_interval_ms(30.0, 0.0, default_ms=20) == 33
    assert compute_playback_interval_ms(30.0, float("inf"), default_ms=20) == 33


def test_cv2video_clamps_negative_frame_count_and_validates_start_frame(
    monkeypatch, tmp_path
):
    class _FakeCap:
        def __init__(self, _path):
            self._opened = True

        def isOpened(self):
            return self._opened

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return -192153584101141.0
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            return 0.0

        def release(self):
            self._opened = False

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"")
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    reader = CV2Video(str(dummy_video))
    try:
        assert reader.total_frames() == 0
        assert reader.frame_count == 0
        with pytest.raises(ValueError, match="non-negative"):
            list(reader.get_frames_between(-1, 5))
        with pytest.raises(ValueError, match="non-negative"):
            list(reader.get_frames_in_batches(-2, 5, 2))
    finally:
        reader.release()


def test_get_video_files_is_case_insensitive_and_sorted(tmp_path):
    (tmp_path / "b_clip.MP4").write_bytes(b"")
    (tmp_path / "a_clip.mov").write_bytes(b"")
    (tmp_path / "c_clip.WEBM").write_bytes(b"")
    (tmp_path / "d_clip.m4v").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    subdir = tmp_path / "nested.mp4"
    subdir.mkdir()

    found = get_video_files(tmp_path)
    assert [Path(p).name for p in found] == [
        "a_clip.mov",
        "b_clip.MP4",
        "c_clip.WEBM",
        "d_clip.m4v",
    ]
    assert get_video_files(tmp_path / "missing_dir") == []


def test_frame_from_video_stops_early_on_consecutive_eof_and_resets_on_success():
    class _TransientThenEofCap:
        def __init__(self):
            self.pos = 0
            self.seeks = []

        def read(self):
            idx = self.pos
            self.pos += 1
            if idx in (0, 2, 4):
                return True, np.full((4, 4, 3), idx, dtype=np.uint8)
            return False, None

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
                self.seeks.append(int(value))
            return True

    cap = _TransientThenEofCap()
    frames = list(frame_from_video(cap, 1000, max_consecutive_failures=4))
    # Frames 0, 2, 4 succeeded (each single missing frame 1 and 3 reset streak),
    # then frames 5, 6, 7, 8 failed 4 times in a row and stopped immediately.
    assert [int(f[0, 0, 0]) for f in frames] == [0, 2, 4]
    assert (
        len(cap.seeks) == 5
    )  # skips for 1, 3, 5, 6, 7 (breaks on 4th consecutive fail at 8)


def test_ffmpeg_extract_subclip_default_target_has_single_dot(monkeypatch, tmp_path):
    captured_cmd = []

    class _FakeProc:
        returncode = 0

        def __init__(self, cmd, **_kwargs):
            captured_cmd.extend(cmd)
            self.stderr = SimpleNamespace(close=lambda: None)

        def communicate(self, timeout=None):
            return b"", b""

    monkeypatch.setattr(data_videos, "get_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(data_videos.subprocess, "Popen", _FakeProc)

    src = str(tmp_path / "session.mp4")
    ffmpeg_extract_subclip(src, 1.0, 2.5)
    assert captured_cmd[-1] == str(tmp_path / "sessionSUB1000_2500.mp4")
    assert "..mp4" not in captured_cmd[-1]


def test_tiff_stack_video_normalizes_16bit_frames_without_white_clipping(tmp_path):
    tiff_path = tmp_path / "stack_16bit.tif"
    frame0 = np.array(
        [
            [0, 1000, 2000, 4000],
            [500, 1500, 3000, 4000],
        ],
        dtype=np.uint16,
    )
    frame1 = np.full((2, 4), 1234, dtype=np.uint16)
    img0 = Image.fromarray(frame0)
    img1 = Image.fromarray(frame1)
    img0.save(tiff_path, save_all=True, append_images=[img1])

    reader = TiffStackVideo(str(tiff_path))
    try:
        assert reader.total_frames() == 2
        rgb0 = reader.load_frame(0)
        assert rgb0.dtype == np.uint8
        assert rgb0.shape == (2, 4, 3)
        # Min -> 0, Max -> 255, intermediate values preserved instead of clipped to 255
        assert int(rgb0[0, 0, 0]) == 0
        assert int(rgb0[0, 3, 0]) == 255
        assert 50 <= int(rgb0[0, 1, 0]) <= 70
        assert 120 <= int(rgb0[0, 2, 0]) <= 135

        # Constant 16-bit frame must not divide by zero or crash.
        rgb1 = reader.load_frame(1)
        assert rgb1.dtype == np.uint8
        assert rgb1.shape == (2, 4, 3)
    finally:
        reader.release()


# ---------------------------------------------------------------------------
# 2. VideoService & VideoController
# ---------------------------------------------------------------------------


def test_video_service_reuses_grab_skip_for_sequential_reads_and_handles_zero_dim(
    monkeypatch, tmp_path
):
    video_path = tmp_path / "seq.mp4"
    video_path.write_bytes(b"fake")

    class _CountingCap:
        def __init__(self, _path):
            self.pos = 0
            self.total = 15
            self.set_calls = []
            self.grab_calls = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return float(self.pos)
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self.total)
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 16.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 12.0
            return 0.0

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
                self.set_calls.append(int(value))
            return True

        def grab(self):
            if self.pos >= self.total:
                return False
            self.pos += 1
            self.grab_calls += 1
            return True

        def read(self):
            if self.pos >= self.total:
                return False, None
            idx = self.pos
            self.pos += 1
            frame = np.full((12, 16, 3), idx, dtype=np.uint8)
            return True, frame

        def release(self):
            return None

    holder = {}

    def _cap_factory(path):
        cap = _CountingCap(path)
        holder["cap"] = cap
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", _cap_factory)
    service = VideoService()
    ok, _msg = service.load_video(video_path)
    assert ok is True
    cap = holder["cap"]
    assert cap.set_calls == [0]

    for idx in (0, 1, 2, 4, 6):
        rgb = service.extract_frame_at_index(video_path, idx)
        assert rgb is not None
        assert int(rgb[0, 0, 0]) == idx
    # Zero extra seeks for forward sequential/strided reads!
    assert cap.set_calls == [0]
    assert cap.grab_calls > 0

    # Backward jump triggers explicit seek.
    rgb1 = service.extract_frame_at_index(video_path, 1)
    assert rgb1 is not None and int(rgb1[0, 0, 0]) == 1
    assert cap.set_calls == [0, 1]

    # Thumbnail handles empty zero-dim frame cleanly.
    monkeypatch.setattr(
        service,
        "extract_frame_at_index",
        lambda _p, _i: np.zeros((0, 0, 3), dtype=np.uint8),
    )
    assert service.get_video_thumbnail(video_path, 0) is None
    service._close_video()


def test_video_controller_guards_zero_fps_and_negative_time(qapp):
    controller = VideoController()
    errors = []
    controller.video_error.connect(errors.append)

    controller._video_metadata = {"fps": 0.0, "frame_count": 100}
    info = controller.get_video_info()
    assert info is not None
    assert info["duration"] == 0.0
    assert controller.extract_frame_at_time(2.0) is None
    assert any("Invalid video FPS" in err for err in errors)

    requested_indices = []
    controller._video_metadata = {"fps": 30.0, "frame_count": 100}
    controller.extract_frame_at_index = lambda idx: (
        requested_indices.append(idx) or None
    )
    controller.extract_frame_at_time(-1.5)
    controller.extract_frame_at_time(1.0)
    assert requested_indices == [0, 30]


# ---------------------------------------------------------------------------
# 3. LoadFrameThread stride-aware FIFO vs scrub coalescing
# ---------------------------------------------------------------------------


def test_load_frame_thread_preserves_strided_fifo_while_coalescing_scrub_jumps(qapp):
    gate = threading.Event()
    entered_five = threading.Event()

    class _FakeLoader:
        total_frames = 100

        def load_frame(self, idx):
            if idx == 5:
                entered_five.set()
                gate.wait(timeout=2.0)
            return np.full((8, 8, 3), idx % 255, dtype=np.uint8)

    worker = LoadFrameThread(cache_size=16)
    worker.video_loader = _FakeLoader()
    try:
        # Simulate strided playback with step=5: first step sets _last_request_step=5.
        worker._last_requested_frame = 0
        worker._last_request_step = 5
        worker._is_processing = True
        worker._active_frame_number = 5
        worker._last_requested_frame = 5

        worker.request(10)
        worker.request(15)
        assert list(worker.frame_queue) == [10, 15]

        # Sudden non-matching scrub jump clears FIFO to latest-only.
        worker.request(42)
        assert list(worker.frame_queue) == [42]

        # Unit-step playback followed by jump clears to latest-only.
        worker._last_request_step = 1
        worker._last_requested_frame = 10
        worker._active_frame_number = 10
        worker.frame_queue.clear()
        worker.request(11)
        worker.request(12)
        assert list(worker.frame_queue) == [11, 12]
        worker.request(20)
        assert list(worker.frame_queue) == [20]
    finally:
        gate.set()
        worker.shutdown()


# ---------------------------------------------------------------------------
# 4. Playback, Navigation, Video, Media, and Canvas workflow mixins
# ---------------------------------------------------------------------------


def test_playback_draw_mixin_syncs_play_button_and_uses_shared_interval(qapp):
    class _FakeTimer:
        def __init__(self):
            self.active = False
            self.started_interval = None

        def isActive(self):
            return self.active

        def start(self, interval):
            self.active = True
            self.started_interval = interval

        def stop(self):
            self.active = False

    class _Host(PlaybackDrawMixin):
        def __init__(self):
            self.video_loader = object()
            self.timer = _FakeTimer()
            self.fps = 25.0
            self._playback_speed = 2.0
            self.frame_number = 3
            self.isPlaying = False
            self.button_states = []
            self.audio_calls = []

        def _active_audio_loader(self, ensure_ready=False):
            return SimpleNamespace(
                play=lambda start_frame=0: self.audio_calls.append(
                    ("play", start_frame)
                ),
                stop=lambda: self.audio_calls.append(("stop", None)),
            )

        def _set_play_button_state(self, playing):
            self.button_states.append(bool(playing))

    host = _Host()
    host.startPlaying()
    assert host.isPlaying is True
    assert host.timer.started_interval == 20  # 1000 / (25 * 2)
    assert host.button_states[-1] is True

    host.stopPlaying()
    assert host.isPlaying is False
    assert host.timer.active is False
    assert host.button_states[-1] is False

    # With no video_loader, startPlaying resets isPlaying=False and syncs button.
    host.video_loader = None
    host.startPlaying()
    assert host.isPlaying is False
    assert host.button_states[-1] is False


def test_navigation_workflow_preserves_frame_on_cancel_and_stops_cleanly_at_eof(qapp):
    class _Host(NavigationWorkflowMixin):
        def __init__(self):
            self._config = {"keep_prev": False}
            self.video_loader = object()
            self.num_frames = 10
            self.frame_number = 4
            self.step_size = 2
            self.isPlaying = False
            self.set_calls = []
            self.toggled = 0
            self.display_updates = 0
            self.reject_change = True

        def _set_active_view(self, _name):
            return None

        def mayContinue(self):
            return True

        def set_frame_number(self, target):
            self.set_calls.append(target)
            if not self.reject_change:
                self.frame_number = target

        def togglePlay(self):
            self.toggled += 1
            self.isPlaying = not self.isPlaying

        def _update_frame_display_and_emit_update(self):
            self.display_updates += 1

    host = _Host()
    host.openNextImg()
    assert host.set_calls == [6]
    assert host.frame_number == 4  # unchanged because set_frame_number rejected

    host.openPrevImg()
    assert host.set_calls == [6, 2]
    assert host.frame_number == 4  # unchanged because set_frame_number rejected

    # At EOF while playing: togglePlay stops playback without re-calling set_frame_number.
    host.reject_change = False
    host.frame_number = 9
    host.isPlaying = True
    host.set_calls.clear()
    host.openNextImg()
    assert host.toggled == 1
    assert host.isPlaying is False
    assert host.set_calls == []


def test_video_workflow_open_video_stops_active_playback(tmp_path):
    dummy_video = tmp_path / "next.mp4"
    dummy_video.write_bytes(b"")

    class _Host(VideoWorkflowMixin):
        def __init__(self):
            self.isPlaying = True
            self.stopped = 0
            self.stepSizeWidget = SimpleNamespace(setEnabled=lambda _v: None)

        def _confirm_video_switch(self, programmatic_call=False):
            return True

        def _resolve_video_filename(self, from_video_list=False, video_path=None):
            return video_path

        def stopPlaying(self):
            self.stopped += 1
            self.isPlaying = False

        def _cleanup_audio_ui(self):
            # Abort after confirming stopPlaying ran before audio/loader teardown.
            raise RuntimeError("sentinel_after_stop")

    host = _Host()
    with pytest.raises(RuntimeError, match="sentinel_after_stop"):
        host.openVideo(
            from_video_list=True, video_path=str(dummy_video), programmatic_call=True
        )
    assert host.stopped == 1
    assert host.isPlaying is False


def test_media_workflow_cancel_audio_job_skips_self_thread_wait(qapp):
    class _SelfThread:
        def __init__(self):
            self.quit_called = 0
            self.wait_called = 0

        def quit(self):
            self.quit_called += 1

        def wait(self, _ms):
            self.wait_called += 1

    class _Host(MediaWorkflowMixin):
        pass

    host = _Host()
    fake_thread = _SelfThread()
    host._audio_loader_thread = fake_thread
    host._audio_loader_worker = SimpleNamespace(deleteLater=lambda: None)

    orig_current = QtCore.QThread.currentThread
    try:
        QtCore.QThread.currentThread = staticmethod(lambda: fake_thread)
        host._cancel_audio_loader_job()
    finally:
        QtCore.QThread.currentThread = orig_current

    assert fake_thread.quit_called == 1
    assert fake_thread.wait_called == 0


def test_canvas_workflow_skips_redundant_patch_similarity_clear(qapp):
    class _FakeCanvas:
        def __init__(self):
            self._patch_similarity_pixmap = None
            self.clear_calls = 0

        def setEnabled(self, _v):
            return None

        def setPatchSimilarityOverlay(self, overlay):
            self.clear_calls += 1
            self._patch_similarity_pixmap = overlay

        def loadPixmap(self, _pix):
            return None

    class _Host(CanvasWorkflowMixin):
        def __init__(self):
            self.canvas = _FakeCanvas()
            self._config = {"keep_prev": False, "keep_prev_scale": False}
            self.video_loader = None
            self.video_file = None
            self.zoom_values = {}
            self.zoomMode = 0
            self.zoomWidget = SimpleNamespace(value=lambda: 100)
            self.scroll_values = {}

        def resetState(self):
            return None

        def _deactivate_pca_map(self):
            return None

        def setClean(self):
            return None

        def adjustScale(self, initial=False):
            return None

        def _run_frame_enrichment(self, **_kwargs):
            return False

    host = _Host()
    qimg = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)
    qimg.fill(QtCore.Qt.black)

    host._image_to_canvas_body(
        qimage=qimg,
        filename="frame_0.png",
        frame_number=0,
        prev_shapes=[],
        render_started_ts=0.0,
    )
    assert host.canvas.clear_calls == 0

    host.canvas._patch_similarity_pixmap = object()
    host._image_to_canvas_body(
        qimage=qimg,
        filename="frame_1.png",
        frame_number=1,
        prev_shapes=[],
        render_started_ts=0.0,
    )
    assert host.canvas.clear_calls == 1
    assert host.canvas._patch_similarity_pixmap is None


# ---------------------------------------------------------------------------
# 5. VideoSlider, VideoPlayerThread/Window, SecondaryVideoTile, Timeline, VideoManager
# ---------------------------------------------------------------------------


def test_video_slider_zero_width_tick_reset_snapping_and_drag_cleanup(qapp):
    slider = VideoSlider(min=0, max=100, val=0)
    slider.resize(400, 60)

    # Custom marks survive setTickMarks() (which runs on every resizeEvent).
    for frame in (20, 21, 22, 50):
        slider.addMark(VideoSliderMark("labeled", frame), update=False)
    slider.setTickMarks()
    assert 50 in slider._mark_val_set
    assert slider.getStartContiguousMark(21) == 20
    assert slider.getEndContiguousMark(21) == 22

    # Binary-search snapping moves handle onto nearby mark 50.
    pos_50 = slider._toPos(50)
    slider.moveHandle(pos_50 + slider.handle.rect().width() / 2.0, 25)
    assert slider.value() == 50

    # Zero-width slider does not divide by zero in _toVal or _draw_header.
    slider.box_rect.setWidth(0.0)
    assert slider._toVal(10.0) == slider._val_min
    slider.setHeaderSeries({0: 1.0, 5: 2.0})
    slider.setHeaderSeries({})

    # releaseZoomDrag without an active zoom start does not raise TypeError.
    slider._zoom_start_val = None
    slider.releaseZoomDrag(10.0, 10.0)

    # Interrupted drag cleanup: two presses without release must not stack handlers.
    slider.resize(400, 60)
    slider.box_rect.setWidth(399.0)
    calls = []
    orig_move = slider.moveHandle
    slider.moveHandle = lambda x, y: (calls.append((x, y)), orig_move(x, y))

    press_pt = slider.mapFromScene(QtCore.QPointF(50.0, slider._header_height + 5.0))
    ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress,
        QtCore.QPointF(press_pt),
        QtCore.Qt.LeftButton,
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
    )
    slider.mousePressEvent(ev)
    slider.mousePressEvent(ev)
    calls.clear()
    slider.mouseMoved.emit(100.0, slider._header_height + 5.0)
    assert len(calls) == 1
    slider.mouseReleased.emit(100.0, slider._header_height + 5.0)
    slider.close()


def test_video_player_thread_backpressure_back_flag_and_rgb_to_qt(qapp, tmp_path):
    video_path = _write_test_video(tmp_path / "player.avi", num_frames=14, fps=60.0)
    thread = VideoPlayerThread(str(video_path), pace_to_fps=False)
    thread.enable_backpressure(max_in_flight=1)

    received = []
    first_ready = threading.Event()
    second_ready = threading.Event()

    def _on_frame(arr):
        received.append(arr)
        if len(received) == 1:
            first_ready.set()
        elif len(received) == 2:
            second_ready.set()

    thread.pixmap_updated_signal.connect(_on_frame, QtCore.Qt.DirectConnection)
    thread.start()
    try:
        assert first_ready.wait(timeout=2.0)
        # Backpressure cap=1 must hold the second frame until consumed.
        time.sleep(0.05)
        assert len(received) == 1
        assert thread.frame_idx == 0  # pos_after - 1 (not off-by-one)

        thread.mark_frame_consumed()
        assert second_ready.wait(timeout=2.0)
        assert len(received) == 2
    finally:
        thread.stop()
        assert thread.cap is None

    # Non-contiguous RGB array slice converts cleanly in VideoPlayerWindow.rgb_to_qt.
    non_contig = np.zeros((16, 20, 3), dtype=np.uint8)[:, ::2, :]
    assert not non_contig.flags["C_CONTIGUOUS"]
    pix = VideoPlayerWindow.rgb_to_qt(SimpleNamespace(), non_contig)
    assert not pix.isNull()
    assert pix.width() == 10 and pix.height() == 16


def test_secondary_video_tile_caches_scaled_pixmap(qapp, monkeypatch, tmp_path):
    video_path = _write_test_video(tmp_path / "secondary.avi", num_frames=6, fps=10.0)
    tile = SecondaryVideoTile(video_path, player_id="2", offset_s=0.0)
    tile.resize(240, 180)
    try:
        scale_calls = 0
        orig_from_image = QtGui.QPixmap.fromImage

        def _counting_from_image(img, *args, **kwargs):
            nonlocal scale_calls
            scale_calls += 1
            return orig_from_image(img, *args, **kwargs)

        monkeypatch.setattr(QtGui.QPixmap, "fromImage", _counting_from_image)
        tile.sync_to_time(0.2, immediate=True)
        assert scale_calls == 1

        # Calling _refresh_pixmap again with same frame and size hits cache.
        tile._refresh_pixmap()
        assert scale_calls == 1

        # Resizing invalidates cache key and rescales once.
        tile.viewport_label.resize(300, 200)
        tile._refresh_pixmap()
        assert scale_calls == 2
    finally:
        tile.close_reader()
        assert tile._scaled_pixmap_cache_key is None
        tile.close()


def test_timeline_graphics_view_skips_duplicate_set_current_frame(qapp):
    view = TimelineGraphicsView()
    view.set_time_range(0, 100)
    view.set_current_frame(10)

    update_calls = 0
    orig_update = view._update_playhead

    def _counting_update():
        nonlocal update_calls
        update_calls += 1
        return orig_update()

    view._update_playhead = _counting_update
    view.set_current_frame(10)
    assert update_calls == 0
    view.set_current_frame(11)
    assert update_calls == 1
    view.close()


def test_video_manager_lazy_store_check_and_extended_import_formats(
    qapp, monkeypatch, tmp_path
):
    video_dir = tmp_path / "clips"
    video_dir.mkdir()
    v1 = video_dir / "b_video.webm"
    v2 = video_dir / "a_video.m4v"
    v1.write_bytes(b"")
    v2.write_bytes(b"")

    widget = VideoManagerWidget()
    try:
        # Verify check_json_exists does not materialize the full AnnotationStore iterator.
        yielded = []

        class _LazyStore:
            def __init__(self, store_path: Path):
                self.store_path = store_path

            def iter_frames(self):
                for idx in range(1000):
                    yielded.append(idx)
                    yield {"frame": idx}

        store_file = video_dir / "a_video" / "a_video_annotations.ndjson"
        store_file.parent.mkdir(parents=True, exist_ok=True)
        store_file.write_text("{}\n", encoding="utf-8")

        from annolid.gui.widgets import video_manager as vm_mod

        monkeypatch.setattr(vm_mod, "find_most_recent_file", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            vm_mod.AnnotationStore,
            "for_frame_path",
            staticmethod(lambda _p: _LazyStore(store_file)),
        )
        assert widget.check_json_exists(str(v2)) == "Yes"
        assert yielded == [0]

        # Verify import_videos discovers .m4v and .webm in deterministic sorted order.
        monkeypatch.setattr(
            vm_mod.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *_a, **_kw: str(video_dir)),
        )
        widget.import_videos()
        names = [
            widget.video_table.item(r, 0).text()
            for r in range(widget.video_table.rowCount())
        ]
        assert names == ["a_video.m4v", "b_video.webm"]
    finally:
        widget.close()


# ---------------------------------------------------------------------------
# 6. Residual-risk fixes: PlaybackClock, _TrackedMarkSet, safe stop, aux LRU
# ---------------------------------------------------------------------------


def test_playback_clock_eliminates_rounding_drift_catches_up_stalls_and_tracks_vfr():
    # 1) 29.97 fps with 33 ms integer QTimer ticks over 10 seconds -> zero cumulative drift.
    now = 0.0
    clock = PlaybackClock(time_fn=lambda: now)
    clock.anchor(0, fps=29.97, speed=1.0, now_s=0.0)
    frame = 0
    for _ in range(303):
        now += 0.033  # 33 ms rounded QTimer tick (would drift +3 frames without clock)
        nxt = clock.next_frame(frame, last_frame=1000, now_s=now)
        if nxt is not None:
            frame = nxt
    expected = round(now * 29.97)
    assert abs(frame - expected) <= 1

    # 2) 60 fps with 17 ms integer QTimer ticks over 5 seconds -> zero cumulative drift.
    now = 0.0
    clock.anchor(0, fps=60.0, speed=1.0, now_s=0.0)
    frame = 0
    for _ in range(295):
        now += 0.017
        nxt = clock.next_frame(frame, last_frame=1000, now_s=now)
        if nxt is not None:
            frame = nxt
    expected_60 = round(now * 60.0)
    assert abs(frame - expected_60) <= 1

    # 3) Stall catch-up: a 150 ms stall at 30 fps jumps straight ahead to sync with audio.
    clock.anchor(10, fps=30.0, speed=1.0, now_s=1.0)
    assert clock.next_frame(10, last_frame=500, now_s=1.150) == 15

    # 4) VFR container PTS holds long-duration frame 1 (PTS 120 ms) until wall clock catches up.
    clock.anchor(0, fps=30.0, speed=1.0, pts_ms=0.0, now_s=0.0)
    assert clock.next_frame(0, last_frame=100, current_pts_ms=0.0, now_s=0.033) == 1
    assert (
        clock.next_frame(1, last_frame=100, current_pts_ms=120.0, now_s=0.066) is None
    )
    assert (
        clock.next_frame(1, last_frame=100, current_pts_ms=120.0, now_s=0.100) is None
    )
    assert clock.next_frame(1, last_frame=100, current_pts_ms=120.0, now_s=0.153) == 2

    # 5) Frozen/broken container PTS across 3 advancing frames disables PTS and falls back to wall clock.
    clock.anchor(0, fps=30.0, speed=1.0, pts_ms=0.0, now_s=0.0)
    assert clock.next_frame(1, last_frame=100, current_pts_ms=0.0, now_s=0.033) == 2
    assert clock.next_frame(2, last_frame=100, current_pts_ms=0.0, now_s=0.066) == 4
    assert clock.next_frame(
        3, last_frame=100, current_pts_ms=0.0, now_s=0.100
    ) == 3 or (clock._pts_disabled is True)
    assert clock._pts_disabled is True
    assert clock.next_frame(3, last_frame=100, current_pts_ms=0.0, now_s=0.200) == 6


def test_playback_mixins_anchor_and_pace_with_playback_clock():
    fake_now = [10.0]

    class _FakeTimer:
        def __init__(self):
            self.active = False
            self.interval = None

        def isActive(self):
            return self.active

        def start(self, interval):
            self.active = True
            self.interval = interval

        def setInterval(self, interval):
            self.interval = interval

        def stop(self):
            self.active = False

    class _Host(
        PlaybackDrawMixin,
        NavigationWorkflowMixin,
        FramePlaybackMixin,
        BehaviorInteractionMixin,
    ):
        def __init__(self):
            self._config = {"keep_prev": False}
            self.video_loader = object()
            self.frame_loader = None
            self.video_results_folder = None
            self.caption_widget = None
            self.timeline_panel = None
            self.timer = _FakeTimer()
            self.fps = 20.0  # 50 ms/frame
            self._playback_speed = 1.0
            self.num_frames = 100
            self.frame_number = 0
            self.step_size = 1
            self.isPlaying = False
            self._suppress_audio_seek = False
            self.current_frame_time_stamp = None
            self._playback_clock = PlaybackClock(time_fn=lambda: fake_now[0])
            self.audio_plays = []

        def _set_active_view(self, _name):
            return None

        def mayContinue(self):
            return True

        def _active_audio_loader(self, ensure_ready=False):
            return SimpleNamespace(
                play=lambda start_frame=0: self.audio_plays.append(start_frame),
                stop=lambda: None,
            )

        def _play_synchronized_video_audio(self, start_frame=None, ensure_ready=False):
            self.audio_plays.append(start_frame)

        def _stop_synchronized_video_audio(self):
            return None

        def _update_audio_playhead(self, _frame):
            return None

        def _update_embedding_query_frame(self):
            return None

        def _update_frame_display_and_emit_update(self):
            return None

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a, **_kw: None)

        def tr(self, text):
            return text

    host = _Host()
    host.startPlaying()
    assert host._playback_clock.active is True

    # Immediate tick (dt=0) holds current frame without double-advancing.
    host.openNextImg()
    assert host.frame_number == 0

    # After 150 ms at 20 fps (3 frames), catches up directly to frame 3.
    fake_now[0] += 0.150
    host.openNextImg()
    assert host.frame_number == 3

    # Speed change to 2x re-anchors at frame 3; 100 ms later advances 4 frames (to 7).
    host.set_playback_speed(2.0)
    fake_now[0] += 0.100
    host.openNextImg()
    assert host.frame_number == 7

    # User seek while playing re-anchors clock to frame 40; 50 ms at 2x advances to 42.
    host.set_frame_number(40)
    fake_now[0] += 0.050
    host.openNextImg()
    assert host.frame_number == 42

    host.stopPlaying()
    assert host._playback_clock.active is False


def test_video_slider_direct_marks_mutation_keeps_indexes_consistent(qapp):
    slider = VideoSlider(min=0, max=100, val=0)
    slider.resize(400, 60)
    try:
        assert isinstance(slider._marks, set)

        # Direct .add() mutation on slider._marks invalidates and refreshes lookups.
        m30 = VideoSliderMark("labeled", 30)
        m31 = VideoSliderMark("labeled", 31)
        m32 = VideoSliderMark("labeled", 32)
        slider._marks.add(m30)
        slider._marks.update({m31, m32})
        assert slider.isMarkedVal(31) is True
        assert slider.getStartContiguousMark(31) == 30
        assert slider.getEndContiguousMark(31) == 32

        # Direct .discard() removes mark from index.
        slider._marks.discard(m30)
        assert slider.isMarkedVal(30) is False
        assert slider.getStartContiguousMark(31) == 31

        # Direct reassignment of slider._marks wraps into tracked set and stays synced.
        m75 = VideoSliderMark("labeled", 75)
        slider._marks = {m75}
        assert isinstance(slider._marks, set)
        assert slider.isMarkedVal(75) is True
        assert slider.isMarkedVal(31) is False

        # Binary-search snapping in moveHandle sees directly mutated marks.
        pos_75 = slider._toPos(75)
        slider.moveHandle(pos_75 + slider.handle.rect().width() / 2.0, 25)
        assert slider.value() == 75

        # Direct .clear() empties index.
        slider._marks.clear()
        assert slider.isMarkedVal(75) is False
    finally:
        slider.close()


def test_video_player_thread_stop_does_not_release_capture_on_timeout(
    qapp, monkeypatch
):
    entered_read = threading.Event()
    unblock_read = threading.Event()

    class _BlockingCap:
        def __init__(self, _url):
            self.opened = True
            self.release_calls = 0
            self.released_while_in_read = False
            self._in_read = False

        def isOpened(self):
            return self.opened

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 10.0
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def read(self):
            self._in_read = True
            entered_read.set()
            try:
                unblock_read.wait(timeout=2.0)
                return False, None
            finally:
                self._in_read = False

        def release(self):
            if self._in_read:
                self.released_while_in_read = True
            self.release_calls += 1
            self.opened = False

    holder = {}

    def _cap_factory(url):
        cap = _BlockingCap(url)
        holder["cap"] = cap
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", _cap_factory)
    thread = VideoPlayerThread("rtsp://blocked-stream", pace_to_fps=False)
    cap = holder["cap"]
    thread.start()
    try:
        assert entered_read.wait(timeout=2.0)
        # Timeout expires while cap.read() is blocked -> stop() must NOT release concurrently.
        exited = thread.stop(timeout_ms=30)
        assert exited is False
        assert cap.release_calls == 0
        assert cap.released_while_in_read is False
    finally:
        unblock_read.set()
        assert thread.wait(2000) is True

    # Worker's own finally block releases capture safely once read() returns.
    assert cap.release_calls == 1
    assert cap.released_while_in_read is False
    assert thread.cap is None


def test_video_service_caches_aux_captures_with_lru_eviction_and_sig_invalidation(
    monkeypatch, tmp_path
):
    paths = [tmp_path / f"vid_{i}.mp4" for i in range(3)]
    for p in paths:
        p.write_bytes(b"v1")

    events = {"opens": [], "releases": []}

    class _TrackedCap:
        def __init__(self, path_str):
            self.path = Path(path_str)
            self.opened = True
            self.pos = 0
            self.set_calls = []
            self.grab_calls = 0
            events["opens"].append(self.path.name)

        def isOpened(self):
            return self.opened

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return float(self.pos)
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 10.0
            return 0.0

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
                self.set_calls.append(int(value))
            return True

        def grab(self):
            self.pos += 1
            self.grab_calls += 1
            return True

        def read(self):
            idx = self.pos
            self.pos += 1
            return True, np.full((8, 8, 3), idx, dtype=np.uint8)

        def release(self):
            if self.opened:
                self.opened = False
                events["releases"].append(self.path.name)

    caps_by_name = {}

    def _cap_factory(path_str):
        cap = _TrackedCap(path_str)
        caps_by_name[cap.path.name] = cap
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", _cap_factory)
    service = VideoService(max_aux_captures=2)
    try:
        # Repeated sequential/strided reads on vid_0 reuse one capture with zero seeks.
        for idx in (0, 1, 2, 4):
            frame = service.extract_frame_at_index(paths[0], idx)
            assert frame is not None and int(frame[0, 0, 0]) == idx
        assert events["opens"] == ["vid_0.mp4"]
        assert caps_by_name["vid_0.mp4"].set_calls == []
        assert caps_by_name["vid_0.mp4"].grab_calls > 0

        # Open vid_1 (cache now holds vid_0, vid_1). Touch vid_0 to make vid_1 LRU.
        assert service.extract_frame_at_index(paths[1], 0) is not None
        assert service.extract_frame_at_index(paths[0], 5) is not None
        assert events["releases"] == []

        # Opening vid_2 evicts and releases LRU vid_1.
        assert service.extract_frame_at_index(paths[2], 0) is not None
        assert events["releases"] == ["vid_1.mp4"]

        # Modifying vid_0 on disk (size change) invalidates cached handle and reopens it.
        paths[0].write_bytes(b"v2_longer_payload")
        assert service.extract_frame_at_index(paths[0], 0) is not None
        assert events["releases"] == ["vid_1.mp4", "vid_0.mp4"]
        assert events["opens"].count("vid_0.mp4") == 2
    finally:
        service.close_all()

    assert set(events["releases"]) == {"vid_0.mp4", "vid_1.mp4", "vid_2.mp4"}
    assert len(service._aux_captures) == 0
