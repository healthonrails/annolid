from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.mixins.playback_draw_mixin import PlaybackDrawMixin
from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
from annolid.gui.widgets import video_recording as vr
from annolid.gui.widgets.video_recording import (
    RecordingConfig,
    RecordingSettingsDialog,
    RecordingWidget,
    _AsyncFrameWriter,
    capture_widget_pixmap,
    codec_candidates_for_path,
    compute_cfr_write_count,
    fit_frame_to_size,
    format_elapsed_clock,
    normalize_even_size,
    open_video_writer_for_recording,
    open_video_writer_with_fallback,
    stamp_recording_overlay,
    widget_uses_gpu_surface,
)
from annolid.gui.window_base import AnnolidToolBar


def _solid_pixmap(width: int, height: int, rgb: tuple[int, int, int]) -> QtGui.QPixmap:
    img = QtGui.QImage(width, height, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor(*rgb))
    return QtGui.QPixmap.fromImage(img)


class _FakeVideoWriter:
    def __init__(
        self,
        path: str,
        fourcc: int,
        fps: float,
        size: tuple[int, int],
        *,
        opened: bool = True,
        fail_on_write: Exception | None = None,
        write_delay_s: float = 0.0,
    ) -> None:
        self.path = Path(path)
        self.fourcc = fourcc
        self.fps = fps
        self.size = size
        self._opened = opened
        self._fail_on_write = fail_on_write
        self._write_delay_s = write_delay_s
        self.frames: list[np.ndarray] = []
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def write(self, frame: np.ndarray) -> None:
        if self._write_delay_s > 0:
            time.sleep(self._write_delay_s)
        if self._fail_on_write is not None:
            raise self._fail_on_write
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True
        if self.frames:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b"FAKEVIDEO" * len(self.frames))


class _FakeGrabTarget:
    def __init__(self, pixmap_factory) -> None:
        self._pixmap_factory = pixmap_factory

    def grab(self) -> QtGui.QPixmap:
        return self._pixmap_factory()


# ---------------------------------------------------------------------------
# Pure helper & config tests
# ---------------------------------------------------------------------------


def test_recording_config_normalized_clamps_and_sanitizes() -> None:
    cfg = RecordingConfig(
        fps=float("nan"),
        match_source_fps=False,
        capture_source="UNKNOWN",
        codec_format=".MKV",
        show_overlay=True,
        keep_aspect_ratio=False,
        max_queue_frames=2,
    ).normalized()
    assert cfg.fps == 30.0
    assert cfg.match_source_fps is False
    assert cfg.capture_source == "active_view"
    assert cfg.codec_format == "mkv"
    assert cfg.show_overlay is True
    assert cfg.keep_aspect_ratio is False
    assert cfg.max_queue_frames == 4

    clamped = RecordingConfig(fps=500.0, codec_format="invalid").normalized()
    assert clamped.fps == 120.0
    assert clamped.codec_format == "mp4"

    low = RecordingConfig(fps=0.1, max_queue_frames=9999).normalized()
    assert low.fps == 1.0
    assert low.max_queue_frames == 600


def test_normalize_even_size_and_fit_frame_to_size() -> None:
    assert normalize_even_size(33, 21) == (32, 20)
    assert normalize_even_size(1, 0) == (2, 2)
    assert normalize_even_size(640, 480) == (640, 480)

    # Exact match keeps pixels intact.
    src = np.full((20, 32, 3), (10, 20, 30), dtype=np.uint8)
    exact = fit_frame_to_size(src, (32, 20), keep_aspect_ratio=True)
    assert exact.shape == (20, 32, 3)
    assert exact[10, 16].tolist() == [10, 20, 30]

    # Aspect-preserving letterbox adds top/bottom bars for wider source.
    wide = np.full((20, 64, 3), (200, 150, 100), dtype=np.uint8)
    boxed = fit_frame_to_size(wide, (32, 20), keep_aspect_ratio=True)
    assert boxed.shape == (20, 32, 3)
    assert boxed[0, 16].tolist() == [30, 22, 18]  # letterbox bar
    assert boxed[10, 16].tolist() == [200, 150, 100]  # centered content

    # Non-aspect-preserving mode stretches to fill entire target.
    stretched = fit_frame_to_size(wide, (32, 20), keep_aspect_ratio=False)
    assert stretched.shape == (20, 32, 3)
    assert stretched[0, 0].tolist() == [200, 150, 100]


def test_format_elapsed_clock_and_stamp_recording_overlay() -> None:
    assert format_elapsed_clock(-5.0) == "00:00"
    assert format_elapsed_clock(0.0) == "00:00"
    assert format_elapsed_clock(65.9) == "01:05"
    assert format_elapsed_clock(3723.0) == "1:02:03"

    base = np.full((80, 200, 3), 120, dtype=np.uint8)
    stamped = stamp_recording_overlay(base, elapsed_s=12.0, frame_index=7)
    assert stamped.shape == base.shape
    # Does not mutate caller array in place.
    assert int(base[15, 15, 0]) == 120
    assert not np.array_equal(stamped, base)

    tiny = np.zeros((16, 40, 3), dtype=np.uint8)
    assert stamp_recording_overlay(tiny, elapsed_s=1.0, frame_index=1) is tiny


def test_compute_cfr_write_count_and_codec_candidates() -> None:
    assert compute_cfr_write_count(0.0, 30.0, 0) == 1
    assert compute_cfr_write_count(0.01, 30.0, 1) == 0  # ahead of schedule
    assert compute_cfr_write_count(0.05, 30.0, 1) == 1  # nominal next slot
    assert compute_cfr_write_count(5.0, 30.0, 1, max_burst=6) == 6  # bounded burst
    assert compute_cfr_write_count(float("nan"), 30.0, 1) == 1

    assert codec_candidates_for_path(Path("clip.mp4"))[0] == "mp4v"
    assert codec_candidates_for_path(Path("clip.AVI"))[0] == "MJPG"
    assert codec_candidates_for_path(Path("clip.mkv"))[0] == "mp4v"
    assert codec_candidates_for_path(Path("clip.unknown")) == ("mp4v", "MJPG", "XVID")


def test_open_video_writer_with_fallback_recovers_and_cleans_stub(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "out.mp4"
    attempts: list[int] = []

    def _factory(path: str, fourcc: int, fps: float, size: tuple[int, int]):
        attempts.append(fourcc)
        if len(attempts) == 1:
            # Simulate a failed OpenCV backend leaving a 0-byte stub file.
            Path(path).write_bytes(b"")
            return _FakeVideoWriter(path, fourcc, fps, size, opened=False)
        return _FakeVideoWriter(path, fourcc, fps, size, opened=True)

    writer, codec = open_video_writer_with_fallback(
        out_path, 25.0, (64, 48), writer_factory=_factory
    )
    assert writer is not None
    assert codec == "avc1"
    assert len(attempts) == 2

    # When every codec fails, returns (None, "") and removes 0-byte stub.
    fail_path = tmp_path / "all_fail.mp4"

    def _always_fail(path: str, fourcc: int, fps: float, size: tuple[int, int]):
        Path(path).write_bytes(b"")
        return _FakeVideoWriter(path, fourcc, fps, size, opened=False)

    none_writer, none_codec = open_video_writer_with_fallback(
        fail_path, 25.0, (64, 48), writer_factory=_always_fail
    )
    assert none_writer is None
    assert none_codec == ""
    assert not fail_path.exists()


# ---------------------------------------------------------------------------
# Background writer tests
# ---------------------------------------------------------------------------


def test_async_frame_writer_repeats_backpressure_and_error(tmp_path: Path) -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    # Normal write with repeat count.
    w1 = _FakeVideoWriter(str(tmp_path / "ok.mp4"), 0, 30.0, (16, 16))
    async_ok = _AsyncFrameWriter(w1, max_queue_frames=8)
    assert async_ok.submit(frame, repeat=3) is True
    written, dropped, err = async_ok.stop()
    assert written == 3
    assert dropped == 0
    assert err is None
    assert w1.released is True
    assert len(w1.frames) == 3

    # Backpressure drops excess frames without blocking.
    w2 = _FakeVideoWriter(
        str(tmp_path / "slow.mp4"), 0, 30.0, (16, 16), write_delay_s=0.03
    )
    async_slow = _AsyncFrameWriter(w2, max_queue_frames=4)
    submitted = [async_slow.submit(frame, repeat=1) for _ in range(30)]
    assert any(not ok for ok in submitted)
    written2, dropped2, err2 = async_slow.stop()
    assert err2 is None
    assert dropped2 > 0
    assert written2 >= 1
    assert w2.released is True

    # Writer exception is captured and VideoWriter is still released.
    w3 = _FakeVideoWriter(
        str(tmp_path / "err.mp4"),
        0,
        30.0,
        (16, 16),
        fail_on_write=OSError("disk full"),
    )
    async_err = _AsyncFrameWriter(w3, max_queue_frames=4)
    async_err.submit(frame, repeat=1)
    _, _, err3 = async_err.stop()
    assert err3 is not None and "disk full" in err3
    assert w3.released is True


# ---------------------------------------------------------------------------
# RecordingWidget lifecycle & UI tests
# ---------------------------------------------------------------------------


def test_recording_widget_cancel_dialog_unchecks_silently(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _FakeGrabTarget(lambda: _solid_pixmap(32, 20, (220, 100, 30)))
    rec = RecordingWidget(
        canvas=lambda: target, default_dir_getter=lambda: str(tmp_path)
    )

    warnings_shown: list[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *args, **kwargs: ("", "")),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings_shown.append(args)),
    )

    rec.record_action.setChecked(True)

    assert rec.is_recording is False
    assert rec.record_action.isChecked() is False
    assert rec.record_action.iconText() == "Record"
    assert warnings_shown == []


def test_recording_widget_full_lifecycle_pause_resume_resize_and_idempotent_stop(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current_pixmap = [_solid_pixmap(33, 21, (220, 100, 30))]
    target = _FakeGrabTarget(lambda: current_pixmap[0])
    clock = [100.0]
    monkeypatch.setattr(vr.time, "monotonic", lambda: clock[0])

    created_writers: list[_FakeVideoWriter] = []

    def _fake_open(output_path: Path, fps: float, size: tuple[int, int], **_kwargs):
        writer = _FakeVideoWriter(str(output_path), 0, fps, size)
        created_writers.append(writer)
        return writer, "mp4v"

    monkeypatch.setattr(vr, "open_video_writer_with_fallback", _fake_open)

    rec = RecordingWidget(
        canvas=lambda: target,
        fps=10.0,
        default_dir_getter=lambda: str(tmp_path),
        source_stem_getter=lambda: "mouse trial 01",
    )
    started_paths: list[str] = []
    stopped_events: list[tuple[str, int, float]] = []
    pause_events: list[bool] = []
    rec.recording_started.connect(started_paths.append)
    rec.recording_stopped.connect(
        lambda path, frames, dur: stopped_events.append((path, frames, dur))
    )
    rec.recording_paused_changed.connect(pause_events.append)

    out_path = tmp_path / "demo_clip.mp4"
    assert rec.start_recording(output_path=out_path) is True
    assert rec.is_recording is True
    assert rec.record_action.isChecked() is True
    assert rec.record_action.iconText() == "Stop\n00:00"
    assert rec.pause_action.isEnabled() is True
    assert rec.settings_action.isEnabled() is False
    assert started_paths == [str(out_path)]
    assert created_writers[0].size == (32, 20)

    # Stop Qt timer so deterministic manual capture_frame() ticks drive the test.
    assert rec.capture_timer is not None
    rec.capture_timer.stop()

    # Advance 1.1s and resize the viewport mid-recording -> letterboxed to (32, 20).
    current_pixmap[0] = _solid_pixmap(64, 20, (10, 200, 50))
    clock[0] = 101.1
    rec.capture_frame()
    assert rec.record_action.iconText() == "Stop\n00:01"

    # Pause recording: clock freezes and capture_frame does not emit frames.
    rec.pause_recording()
    assert rec.is_paused is True
    assert rec.record_action.iconText() == "Paused\n00:01"
    assert pause_events == [True]
    scheduled_before_pause = rec._scheduled_frames
    clock[0] = 111.1  # 10 seconds pass while paused
    rec.capture_frame()
    assert rec._scheduled_frames == scheduled_before_pause
    assert rec.elapsed_seconds() == pytest.approx(1.1, abs=1e-6)

    # Resume recording: elapsed continues cleanly from 1.1s, not 11.1s.
    rec.resume_recording()
    assert rec.is_paused is False
    assert pause_events == [True, False]
    assert rec.elapsed_seconds() == pytest.approx(1.1, abs=1e-6)
    clock[0] = 111.3
    rec.capture_frame()
    assert rec._scheduled_frames > scheduled_before_pause

    # Stop recording and verify BGR pixel order + letterboxing + idempotency.
    saved = rec.stop_recording(show_message=False)
    assert saved == str(out_path)
    assert rec.is_recording is False
    assert rec.record_action.isChecked() is False
    assert rec.record_action.iconText() == "Record"
    assert rec.pause_action.isEnabled() is False
    assert rec.settings_action.isEnabled() is True
    assert rec.open_last_folder_action.isEnabled() is True
    assert len(stopped_events) == 1
    assert created_writers[0].released is True

    frames = created_writers[0].frames
    assert len(frames) >= 3
    # Frame 0 is RGB (220, 100, 30) -> BGR (30, 100, 220).
    assert frames[0].shape == (20, 32, 3)
    assert frames[0][10, 16].tolist() == [30, 100, 220]
    # Resized 64x20 frame is letterboxed inside 32x20 (bar at top, green center).
    assert frames[-1].shape == (20, 32, 3)
    assert frames[-1][0, 16].tolist() == [30, 22, 18]
    assert frames[-1][10, 16].tolist() == [50, 200, 10]

    # Second stop_recording() is a safe no-op.
    assert rec.stop_recording(show_message=False) is None
    assert len(stopped_events) == 1


def test_recording_widget_real_cv2_video_roundtrip(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colors = [(220, 40, 20), (20, 200, 40), (30, 60, 230)]
    idx = [0]
    target = _FakeGrabTarget(lambda: _solid_pixmap(160, 90, colors[idx[0]]))
    clock = [50.0]
    monkeypatch.setattr(vr.time, "monotonic", lambda: clock[0])

    rec = RecordingWidget(canvas=lambda: target, fps=10.0)
    rec.set_config(
        RecordingConfig(
            fps=10.0,
            match_source_fps=False,
            codec_format="avi",
            show_overlay=True,
        )
    )
    out_path = tmp_path / "real_clip.avi"
    assert rec.start_recording(output_path=out_path) is True
    assert rec.capture_timer is not None
    rec.capture_timer.stop()

    for step in (1, 2):
        idx[0] = step
        clock[0] = 50.0 + step * 0.12
        rec.capture_frame()

    saved = rec.stop_recording(show_message=False)
    assert saved == str(out_path)
    assert out_path.exists() and out_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_path))
    try:
        assert cap.isOpened()
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (90, 160, 3)
            decoded += 1
        assert decoded >= 3
    finally:
        cap.release()


def test_recording_widget_failed_grab_and_writer_reset_ui(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", staticmethod(lambda *args, **kwargs: None)
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", staticmethod(lambda *args, **kwargs: None)
    )

    # 1. Null pixmap aborts start cleanly without leaving checked state.
    null_target = _FakeGrabTarget(QtGui.QPixmap)
    rec_null = RecordingWidget(canvas=lambda: null_target)
    failures: list[str] = []
    rec_null.recording_failed.connect(failures.append)
    assert rec_null.start_recording(output_path=tmp_path / "null.mp4") is False
    assert rec_null.is_recording is False
    assert rec_null.record_action.isChecked() is False
    assert rec_null.record_action.iconText() == "Record"
    assert len(failures) == 1

    # 2. Failed VideoWriter open resets UI cleanly.
    ok_target = _FakeGrabTarget(lambda: _solid_pixmap(32, 24, (10, 20, 30)))
    rec_fail = RecordingWidget(canvas=lambda: ok_target)
    monkeypatch.setattr(
        vr, "open_video_writer_with_fallback", lambda *args, **kwargs: (None, "")
    )
    assert rec_fail.start_recording(output_path=tmp_path / "fail.mp4") is False
    assert rec_fail.is_recording is False
    assert rec_fail.record_action.isChecked() is False


def test_recording_widget_writer_error_stops_before_modal(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _FakeGrabTarget(lambda: _solid_pixmap(32, 20, (50, 100, 150)))

    def _failing_open(output_path: Path, fps: float, size: tuple[int, int], **_kwargs):
        return (
            _FakeVideoWriter(
                str(output_path),
                0,
                fps,
                size,
                fail_on_write=RuntimeError("encoder exploded"),
            ),
            "mp4v",
        )

    monkeypatch.setattr(vr, "open_video_writer_with_fallback", _failing_open)

    rec = RecordingWidget(canvas=lambda: target, fps=10.0)
    modal_states: list[tuple[bool, object]] = []

    def _check_modal(*args, **kwargs):
        # Timer and recording state MUST already be stopped before modal opens!
        modal_states.append((rec.is_recording, rec.capture_timer))

    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(_check_modal))

    assert rec.start_recording(output_path=tmp_path / "err.mp4") is True
    assert rec.capture_timer is not None
    rec.capture_timer.stop()

    # Wait briefly for the background thread to process frame 0 and record the error.
    deadline = time.monotonic() + 2.0
    while rec._async_writer is not None and rec._async_writer.error is None:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    rec.capture_frame()
    assert modal_states == [(False, None)]
    assert rec.is_recording is False
    assert rec.record_action.isChecked() is False


def test_recording_widget_capture_source_routing_and_source_fps(
    qapp, tmp_path: Path
) -> None:
    canvas_view = object()
    active_3d_view = object()
    window_view = object()

    rec = RecordingWidget(
        canvas=lambda: canvas_view,
        fps=30.0,
        active_view_getter=lambda: active_3d_view,
        window_getter=lambda: window_view,
        source_fps_getter=lambda: 24.0,
        default_dir_getter=lambda: str(tmp_path),
        source_stem_getter=lambda: "clip/with:weird*chars",
    )

    assert rec._resolve_target_widget() is active_3d_view
    assert rec._resolve_effective_fps() == 24.0
    assert rec._resolve_default_directory() == str(tmp_path)
    assert rec._resolve_source_stem() == "clip_with_weird_chars"

    rec.set_config(
        RecordingConfig(fps=15.0, match_source_fps=False, capture_source="canvas")
    )
    assert rec._resolve_target_widget() is canvas_view
    assert rec._resolve_effective_fps() == 15.0

    rec.set_config(
        RecordingConfig(fps=15.0, match_source_fps=False, capture_source="window")
    )
    assert rec._resolve_target_widget() is window_view


def test_recording_widget_save_snapshot_atomic_png_and_jpeg_filter(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _FakeGrabTarget(lambda: _solid_pixmap(24, 16, (210, 80, 40)))
    rec = RecordingWidget(
        canvas=lambda: target, default_dir_getter=lambda: str(tmp_path)
    )

    # Direct atomic PNG output.
    snap_path = tmp_path / "shot.png"
    saved = rec.save_snapshot(output_path=snap_path)
    assert saved == str(snap_path)
    assert snap_path.exists()
    loaded = cv2.imread(str(snap_path))
    assert loaded is not None
    assert loaded.shape == (16, 24, 3)
    assert loaded[8, 12].tolist() == [40, 80, 210]  # BGR
    assert rec.open_last_folder_action.isEnabled() is True

    # Dialog JPEG filter infers .jpg when suffix is omitted.
    jpg_stem = tmp_path / "dialog_shot"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(
            lambda *args, **kwargs: (str(jpg_stem), "JPEG Image (*.jpg *.jpeg)")
        ),
    )
    saved_jpg = rec.save_snapshot()
    assert saved_jpg == str(tmp_path / "dialog_shot.jpg")
    assert Path(saved_jpg).exists()

    # Missing target during snapshot warns without touching record_action.
    warnings_shown: list[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings_shown.append(args)),
    )
    rec_missing = RecordingWidget(canvas=lambda: None)
    with QtCore.QSignalBlocker(rec_missing.record_action):
        rec_missing.record_action.setChecked(True)
    assert rec_missing.save_snapshot(output_path=tmp_path / "nope.png") is None
    assert len(warnings_shown) == 1
    assert rec_missing.record_action.isChecked() is True


def test_recording_settings_dialog_and_qsettings_persistence(
    qapp, tmp_path: Path
) -> None:
    ini_path = tmp_path / "recording_settings.ini"
    settings = QtCore.QSettings(str(ini_path), QtCore.QSettings.IniFormat)

    rec1 = RecordingWidget(canvas=lambda: None, settings_getter=lambda: settings)
    dlg = RecordingSettingsDialog(rec1.config)
    dlg.fps_spin.setValue(24.0)
    dlg.match_source_fps_cb.setChecked(False)
    dlg.source_combo.setCurrentIndex(dlg.source_combo.findData("window"))
    dlg.format_combo.setCurrentIndex(dlg.format_combo.findData("avi"))
    dlg.overlay_cb.setChecked(True)
    dlg.aspect_cb.setChecked(False)

    new_cfg = dlg.config()
    rec1.set_config(new_cfg)
    settings.sync()

    # Reload into a brand-new RecordingWidget backed by the same QSettings.
    rec2 = RecordingWidget(canvas=lambda: None, settings_getter=lambda: settings)
    assert rec2.config.fps == 24.0
    assert rec2.config.match_source_fps is False
    assert rec2.config.capture_source == "window"
    assert rec2.config.codec_format == "avi"
    assert rec2.config.show_overlay is True
    assert rec2.config.keep_aspect_ratio is False


# ---------------------------------------------------------------------------
# Toolbar rebuild & main-window close lifecycle integration tests
# ---------------------------------------------------------------------------


def test_populate_mode_actions_preserves_recording_label_and_context_menu(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _FakeGrabTarget(lambda: _solid_pixmap(32, 20, (100, 120, 140)))
    monkeypatch.setattr(
        vr,
        "open_video_writer_with_fallback",
        lambda path, fps, size, **_kw: (
            _FakeVideoWriter(str(path), 0, fps, size),
            "mp4v",
        ),
    )

    class _DummyHost(PlaybackDrawMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.tools = AnnolidToolBar("Tools", self)
            self.addToolBar(self.tools)
            self.recording_widget = RecordingWidget(canvas=lambda: target, parent=self)
            self.recording_menu = self.recording_widget.build_menu(self)
            dummy_action = QtWidgets.QAction("Create", self)
            self.actions = SimpleNamespace(
                tool=(dummy_action, self.recording_widget.record_action),
                menu=(),
                createMode=dummy_action,
                createRectangleMode=None,
                createCircleMode=None,
                createLineMode=None,
                createPointMode=None,
                createLineStripMode=None,
                editMode=None,
                editMenu=(),
            )
            self.canvas = SimpleNamespace(menus=[QtWidgets.QMenu(self)])
            self.menus = SimpleNamespace(edit=QtWidgets.QMenu(self))

    host = _DummyHost()
    assert (
        host.recording_widget.start_recording(output_path=tmp_path / "live.mp4") is True
    )
    assert host.recording_widget.capture_timer is not None
    host.recording_widget.capture_timer.stop()
    host.recording_widget._update_recording_action_label(12.0)
    assert host.recording_widget.record_action.iconText() == "Stop\n00:12"

    # Rebuild toolbar mid-recording: live clock label and right-click menu must survive!
    host.populateModeActions()
    assert host.recording_widget.record_action.iconText() == "Stop\n00:12"

    rec_buttons = [
        host.tools.widgetForAction(act)
        for act in host.tools.actions()
        if getattr(host.tools.widgetForAction(act), "defaultAction", lambda: None)()
        is host.recording_widget.record_action
    ]
    assert len(rec_buttons) == 1
    assert rec_buttons[0].contextMenuPolicy() == QtCore.Qt.CustomContextMenu

    host.recording_widget.stop_recording(show_message=False)


def test_window_lifecycle_close_event_finalizes_active_recording(qapp) -> None:
    events: list[str] = []

    class _RecordingStub:
        is_recording = True
        video_writer = None
        _async_writer = object()

        def stop_recording(self, show_message: bool = True) -> None:
            events.append(f"stop_recording(show_message={show_message})")
            self.is_recording = False
            self._async_writer = None

    class _DummyWindow(WindowLifecycleMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.recording_widget = _RecordingStub()
            self.settings = SimpleNamespace(setValue=lambda *a, **kw: None)

        def clean_up(self) -> None:
            events.append("clean_up")

        def stop_realtime_inference(self) -> None:
            events.append("stop_realtime")

        def _persist_window_geometry(self, force: bool = False) -> None:
            pass

    win = _DummyWindow()
    win.closeEvent(QtGui.QCloseEvent())
    assert events[:2] == ["stop_recording(show_message=False)", "clean_up"]


# ---------------------------------------------------------------------------
# GPU-surface capture, container fallback & silent zero-byte encoder guards
# ---------------------------------------------------------------------------


def test_capture_widget_pixmap_prefers_opengl_framebuffer(qapp) -> None:
    gl_img = QtGui.QImage(24, 16, QtGui.QImage.Format_RGB888)
    gl_img.fill(QtGui.QColor(15, 240, 80))
    sw_pm = _solid_pixmap(24, 16, (200, 10, 10))

    class _FakeGLWidget:
        def __init__(self, valid: bool = True, fail_fb: bool = False) -> None:
            self._valid = valid
            self._fail_fb = fail_fb

        def isValid(self) -> bool:
            return self._valid

        def isVisible(self) -> bool:
            return True

        def grabFramebuffer(self) -> QtGui.QImage:
            if self._fail_fb:
                raise RuntimeError("no GL context")
            return gl_img

        def grab(self) -> QtGui.QPixmap:
            return sw_pm

    gl_widget = _FakeGLWidget(valid=True)
    assert widget_uses_gpu_surface(gl_widget) is True
    pm = capture_widget_pixmap(gl_widget, allow_native_grab=False)
    assert pm is not None and not pm.isNull()
    assert pm.toImage().pixelColor(4, 4).getRgb()[:3] == (15, 240, 80)

    # Invalid or failing GL framebuffer falls back cleanly to software grab().
    invalid_gl = _FakeGLWidget(valid=False)
    pm_fallback = capture_widget_pixmap(invalid_gl, allow_native_grab=False)
    assert pm_fallback is not None
    assert pm_fallback.toImage().pixelColor(4, 4).getRgb()[:3] == (200, 10, 10)

    broken_gl = _FakeGLWidget(valid=True, fail_fb=True)
    pm_fallback2 = capture_widget_pixmap(broken_gl, allow_native_grab=False)
    assert pm_fallback2 is not None
    assert pm_fallback2.toImage().pixelColor(4, 4).getRgb()[:3] == (200, 10, 10)


def test_capture_widget_pixmap_webengine_native_grab_and_fallback(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    native_pm = _solid_pixmap(40, 30, (40, 180, 250))
    software_pm = _solid_pixmap(40, 30, (5, 5, 5))
    grab_calls: list[tuple[int, int, int, int, int]] = []

    class _FakeScreen:
        def __init__(self, result: QtGui.QPixmap) -> None:
            self._result = result

        def grabWindow(self, win_id: int, x: int, y: int, w: int, h: int):
            grab_calls.append((win_id, x, y, w, h))
            return self._result

    class _FakeTopWindow:
        def __init__(self, screen: _FakeScreen) -> None:
            self._screen = screen

        def winId(self) -> int:
            return 4242

        def windowHandle(self):
            return SimpleNamespace(screen=lambda: self._screen)

    class QWebEngineView:
        def isVisible(self) -> bool:
            return True

    class _FakeViewerHost:
        def __init__(self, top_win: _FakeTopWindow, visible_web: bool = True) -> None:
            self._top_win = top_win
            self._web_view = QWebEngineView() if visible_web else None

        def isVisible(self) -> bool:
            return True

        def width(self) -> int:
            return 40

        def height(self) -> int:
            return 30

        def winId(self) -> int:
            return 9001

        def window(self):
            return self._top_win

        def mapTo(self, _parent, _pt):
            return QtCore.QPoint(12, 34)

        def grab(self) -> QtGui.QPixmap:
            return software_pm

    # Live desktop mode uses screen.grabWindow with exact relative geometry.
    top_ok = _FakeTopWindow(_FakeScreen(native_pm))
    host = _FakeViewerHost(top_ok)
    assert widget_uses_gpu_surface(host) is True
    captured = capture_widget_pixmap(host, allow_native_grab=True)
    assert captured is not None
    assert captured.toImage().pixelColor(5, 5).getRgb()[:3] == (40, 180, 250)
    assert grab_calls == [(4242, 12, 34, 40, 30)]

    # If native grabWindow returns a null pixmap, falls back gracefully to grab().
    top_null = _FakeTopWindow(_FakeScreen(QtGui.QPixmap()))
    host_fallback = _FakeViewerHost(top_null)
    captured_fb = capture_widget_pixmap(host_fallback, allow_native_grab=True)
    assert captured_fb is not None
    assert captured_fb.toImage().pixelColor(5, 5).getRgb()[:3] == (5, 5, 5)

    # Headless QPA (allow_native_grab=False) bypasses native grab cleanly.
    grab_calls.clear()
    captured_headless = capture_widget_pixmap(host, allow_native_grab=False)
    assert captured_headless is not None
    assert captured_headless.toImage().pixelColor(5, 5).getRgb()[:3] == (5, 5, 5)
    assert grab_calls == []


def test_open_video_writer_for_recording_falls_back_to_unique_avi(
    tmp_path: Path,
) -> None:
    requested = tmp_path / "session.mp4"
    existing_avi = tmp_path / "session.avi"
    existing_avi.write_bytes(b"KEEP_EXISTING_USER_FILE")

    def _factory(path: str, fourcc: int, fps: float, size: tuple[int, int]):
        p = Path(path)
        if p.suffix.lower() == ".mp4":
            if fourcc == cv2.VideoWriter_fourcc(*"mp4v"):
                raise OSError("mp4v muxer unavailable")
            p.write_bytes(b"")
            return _FakeVideoWriter(path, fourcc, fps, size, opened=False)
        return _FakeVideoWriter(path, fourcc, fps, size, opened=True)

    writer, codec, actual_path = open_video_writer_for_recording(
        requested, 30.0, (64, 48), writer_factory=_factory
    )
    assert writer is not None
    assert codec == "MJPG"
    # Existing session.avi must never be overwritten; disambiguated to session_1.avi.
    assert actual_path == tmp_path / "session_1.avi"
    assert existing_avi.read_bytes() == b"KEEP_EXISTING_USER_FILE"
    assert not requested.exists()


def test_recording_widget_container_fallback_and_zero_byte_detection(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _FakeGrabTarget(lambda: _solid_pixmap(32, 20, (80, 140, 200)))

    # 1. MP4 unavailable -> falls back to AVI and notifies via status signal.
    def _mp4_fails_avi_works(
        output_path: Path, fps: float, size: tuple[int, int], **_kwargs
    ):
        if output_path.suffix.lower() == ".mp4":
            return None, ""
        return _FakeVideoWriter(str(output_path), 0, fps, size), "MJPG"

    monkeypatch.setattr(vr, "open_video_writer_with_fallback", _mp4_fails_avi_works)
    rec = RecordingWidget(canvas=lambda: target, fps=10.0)
    statuses: list[str] = []
    rec.recording_status_changed.connect(statuses.append)

    req = tmp_path / "demo.mp4"
    assert rec.start_recording(output_path=req) is True
    assert rec.capture_timer is not None
    rec.capture_timer.stop()
    assert rec.output_filename == str(tmp_path / "demo.avi")
    assert any("demo.avi" in s and "MP4" in s for s in statuses)
    saved = rec.stop_recording(show_message=False)
    assert saved == str(tmp_path / "demo.avi")

    # 2. Silent 0-byte encoder failure is caught and reported rather than masked.
    class _SilentZeroByteWriter(_FakeVideoWriter):
        def release(self) -> None:
            self.released = True
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b"")  # 0-byte corrupt output despite frames written

    monkeypatch.setattr(
        vr,
        "open_video_writer_with_fallback",
        lambda path, fps, size, **_kw: (
            _SilentZeroByteWriter(str(path), 0, fps, size),
            "mp4v",
        ),
    )
    rec2 = RecordingWidget(canvas=lambda: target, fps=10.0)
    failures: list[str] = []
    rec2.recording_failed.connect(failures.append)
    bad_path = tmp_path / "silent_zero.mp4"
    assert rec2.start_recording(output_path=bad_path) is True
    assert rec2.capture_timer is not None
    rec2.capture_timer.stop()

    result = rec2.stop_recording(show_message=False)
    assert result is None
    assert not bad_path.exists()
    assert any("empty file" in msg.lower() for msg in failures)
