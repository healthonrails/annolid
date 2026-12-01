"""Headless GUI tests for AudioAnalysisCanvas, AudioWidget, and MediaWorkflowMixin audio sync."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtGui, QtWidgets

from annolid.core.media.audio import AudioBuffer
from annolid.data.audios import AudioLoader
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.widgets import audio as audio_widget_mod
from annolid.gui.widgets.audio import AudioWidget, EventDetectionDialog
from annolid.gui.widgets.audio_canvas import (
    COLORMAP_NAMES,
    AudioAnalysisCanvas,
    spectrogram_to_qimage,
)
from annolid.services.audio_analysis import (
    EventDetectionConfig,
    SpectrogramConfig,
    compute_spectrogram,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_synthetic_loader(
    tmp_path: Path,
    monkeypatch,
    *,
    sr: int = 16_000,
    duration_s: float = 2.0,
    fps: float = 20.0,
) -> AudioLoader:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(11)
    y = 0.005 * rng.standard_normal(n)
    # Two clear 1500 Hz vocalization bouts at [0.30, 0.60] and [1.10, 1.45]
    for s0, s1 in ((0.30, 0.60), (1.10, 1.45)):
        i0, i1 = int(s0 * sr), int(s1 * sr)
        y[i0:i1] += 0.4 * np.sin(2.0 * np.pi * 1500.0 * t[i0:i1])
    buf = AudioBuffer(
        audio_data=y.astype(np.float32),
        sample_rate=sr,
        fps=fps,
        source_path=str(tmp_path / "demo.wav"),
    )
    monkeypatch.setattr(AudioBuffer, "from_file", staticmethod(lambda *_a, **_kw: buf))
    return AudioLoader(str(tmp_path / "demo.wav"), fps=fps)


def test_spectrogram_to_qimage_orientation_and_colormaps() -> None:
    sr = 16_000
    t = np.arange(sr, dtype=np.float64) / sr
    # High-frequency 6 kHz tone -> top half of image should be brighter than bottom in 'gray'
    sig = (0.6 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)
    spec = compute_spectrogram(sig, sr, config=SpectrogramConfig(nfft=512))
    assert spec is not None

    for cmap in COLORMAP_NAMES:
        img = spectrogram_to_qimage(spec, colormap=cmap)
        assert not img.isNull()
        assert img.width() == spec.power_db.shape[1]
        assert img.height() == spec.power_db.shape[0]

    gray_img = spectrogram_to_qimage(spec, colormap="gray")
    top_luma = QtGui.QColor(
        gray_img.pixel(gray_img.width() // 2, gray_img.height() // 4)
    ).red()
    bot_luma = QtGui.QColor(
        gray_img.pixel(gray_img.width() // 2, (3 * gray_img.height()) // 4)
    ).red()
    assert top_luma > bot_luma


def test_audio_analysis_canvas_zoom_pan_seek_and_png_export(
    qapp, tmp_path: Path
) -> None:
    sr = 16_000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    samples = (0.4 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    canvas = AudioAnalysisCanvas()
    try:
        canvas.resize(640, 260)
        canvas.set_audio(samples, float(sr), fps=25.0)
        assert canvas.has_audio
        assert canvas.view_range == pytest.approx((0.0, 2.0))
        assert canvas.h_scrollbar.isEnabled() is False

        canvas.set_selection((0.5, 1.0))
        canvas.zoom_to_selection()
        v0, v1 = canvas.view_range
        assert v0 > 0.0 and v1 < 2.0
        assert canvas.h_scrollbar.isEnabled() is True

        canvas.reset_zoom()
        assert canvas.view_range == pytest.approx((0.0, 2.0))

        # Mouse interaction: plain click away from selection handles seeks playhead
        # without overwriting selection; Shift+click requests 1-second preview;
        # dragging right handle resizes selection.
        seeks = []
        previews = []
        sel_final = []
        canvas.timeSeekRequested.connect(seeks.append)
        canvas.shiftPreviewRequested.connect(previews.append)
        canvas.selectionChanged.connect(lambda a, b: sel_final.append((a, b)))
        pane = canvas.waveform_view
        pane.resize(640, 120)
        rect = pane._plot_rect()
        seek_pt = QtCore.QPointF(rect.left() + 0.75 * rect.width(), rect.center().y())

        press_ev = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            seek_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
        rel_ev = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            seek_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
        pane.mousePressEvent(press_ev)
        pane.mouseReleaseEvent(rel_ev)
        assert len(seeks) == 1
        assert seeks[0] == pytest.approx(1.5, abs=0.05)
        assert canvas.selection == pytest.approx((0.5, 1.0))

        shift_press = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            seek_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.ShiftModifier,
        )
        shift_rel = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            seek_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.ShiftModifier,
        )
        pane.mousePressEvent(shift_press)
        pane.mouseReleaseEvent(shift_rel)
        assert len(previews) == 1
        assert previews[0] == pytest.approx(1.5, abs=0.05)

        # Drag right handle from t=1.0s (50%) to t=1.2s (60%)
        handle_pt = QtCore.QPointF(rect.left() + 0.50 * rect.width(), rect.center().y())
        drag_pt = QtCore.QPointF(rect.left() + 0.60 * rect.width(), rect.center().y())
        pane.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress,
                handle_pt,
                QtCore.Qt.LeftButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
        )
        pane.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                drag_pt,
                QtCore.Qt.NoButton,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoModifier,
            )
        )
        pane.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease,
                drag_pt,
                QtCore.Qt.LeftButton,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
            )
        )
        assert len(sel_final) == 1
        assert sel_final[0] == pytest.approx((0.5, 1.2), abs=0.03)

        png_out = tmp_path / "spec.png"
        assert canvas.save_png(png_out) is True
        assert png_out.exists() and png_out.stat().st_size > 100
    finally:
        canvas.close()


def test_audio_widget_workbench_detection_metrics_playback_and_exports(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    loader = _make_synthetic_loader(tmp_path, monkeypatch)
    played = []
    monkeypatch.setattr(
        audio_widget_mod,
        "play_audio_buffer",
        lambda arr, sr, blocking=False: (
            played.append((int(arr.shape[0]), int(sr))),
            True,
        )[1],
    )
    monkeypatch.setattr(audio_widget_mod, "stop_audio_playback", lambda: None)

    widget = AudioWidget(str(tmp_path / "demo.wav"), audio_loader=loader, fps=20.0)
    try:
        widget.resize(840, 340)
        assert "16.0 kHz" in widget.metadata_label.text()
        assert "RMS" in widget.metrics_label.text()

        # Select a bout and add a manual segment
        widget.segment_label_edit.setText("manual_call")
        widget._set_selection(0.30, 0.60)
        seg = widget.add_segment_from_selection()
        assert seg is not None
        assert seg.label == "manual_call"
        assert seg.metrics is not None
        assert seg.metrics.dominant_freq_hz == pytest.approx(1500.0, abs=80.0)
        assert widget.segments_list.count() == 1

        # Run event detection synchronously with replace_detected=True -> preserves manual segment
        dlg = EventDetectionDialog(
            nyquist_hz=8000.0,
            default_min_hz=500.0,
            default_max_hz=4000.0,
            default_label="vocalization",
        )
        cfg = dlg.build_config()
        dlg.close()
        assert isinstance(cfg, EventDetectionConfig)
        detected = widget.run_event_detection(
            cfg, replace_detected=True, synchronous=True
        )
        assert len(detected) == 2
        # 1 manual + 2 auto-detected segments
        assert len(widget.segments()) == 3
        assert any(s.source == "manual" for s in widget.segments())
        assert sum(1 for s in widget.segments() if s.source == "detected") == 2

        # Speed 0.5x + bandpass filter playback routes through prepare_playback_samples
        widget.speed_combo.setCurrentIndex(2)  # 0.5x
        widget.bandpass_checkbox.setChecked(True)
        widget._set_selection(0.30, 0.60)
        widget.play_selection()
        assert len(played) == 1
        assert played[-1][1] == 8_000  # 16 kHz * 0.5x = 8 kHz time-expanded!

        # Hardware playhead tick advances playhead and loops selection when playback ends
        monkeypatch.setattr(
            audio_widget_mod, "get_audio_playback_elapsed_sec", lambda **_kw: 0.2
        )
        monkeypatch.setattr(audio_widget_mod, "is_audio_playing", lambda **_kw: True)
        widget._on_playhead_tick()
        assert widget.canvas.playhead_time == pytest.approx(0.40, abs=1e-3)

        widget.loop_checkbox.setChecked(True)
        monkeypatch.setattr(audio_widget_mod, "is_audio_playing", lambda **_kw: False)
        before_loop = len(played)
        widget._on_playhead_tick()
        assert len(played) == before_loop + 1

        # Send segments to behavior timeline emits full segment list
        emitted = []
        widget.segmentsExportToBehaviorRequested.connect(
            lambda segs: emitted.append(segs)
        )
        widget.send_segments_to_timeline()
        assert len(emitted) == 1 and len(emitted[0]) == 3

        # Band preset switches frequency bounds cleanly
        speech_idx = widget.band_preset_combo.findText("Speech (0–8 kHz)")
        assert speech_idx >= 0
        widget.band_preset_combo.setCurrentIndex(speech_idx)
        assert widget.freq_max_spin.value() == pytest.approx(8000.0)

        # Async QThread event detection populates segments without blocking UI thread
        widget.clear_segments()
        widget.run_event_detection(cfg, replace_detected=True, synchronous=False)
        deadline = QtCore.QElapsedTimer()
        deadline.start()
        while widget._detect_thread is not None and deadline.elapsed() < 5000:
            qapp.processEvents()
        assert widget._detect_thread is None
        assert len(widget.segments()) == 2

        # Autoload=False avoids synchronous decoding
        lazy_w = AudioWidget(str(tmp_path / "missing.mp4"), autoload=False)
        assert lazy_w.audio_loader is None
        lazy_w.close()
    finally:
        widget.close()


def test_media_workflow_audio_dock_visibility_preserves_video_loader_and_syncs_timeline(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    loader = _make_synthetic_loader(
        tmp_path, monkeypatch, sr=16_000, duration_s=2.0, fps=20.0
    )

    class _FakeBehaviorController:
        def __init__(self) -> None:
            self.intervals = []

        def create_interval(self, **kwargs) -> None:
            self.intervals.append(kwargs)

    class _HostWindow(QtWidgets.QMainWindow, MediaWorkflowMixin):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(tmp_path / "demo.mp4")
            self.fps = 20.0
            self.num_frames = 40
            self.frame_number = 0
            self.seekbar = None
            self.audio_widget = None
            self.audio_dock = None
            self._audio_loader = loader
            self.behavior_controller = _FakeBehaviorController()
            self.jumped_frames = []

        def set_frame_number(self, frame_number: int) -> None:
            self.frame_number = int(frame_number)
            self.jumped_frames.append(int(frame_number))

    win = _HostWindow()
    try:
        win.openAudio()
        assert win.audio_dock is not None
        assert win.audio_widget is not None
        win.audio_widget._set_selection(0.25, 0.75)
        win.audio_widget.add_segment_from_selection("chirp")
        assert len(win.audio_widget.segments()) == 1

        # Hiding dock (e.g. PDF view / large-image mode / user hide) MUST NOT destroy
        # audio_dock, audio_widget, user segments, or the video's _audio_loader!
        win.audio_dock.hide()
        qapp.processEvents()
        assert win._audio_loader is loader
        assert win.audio_dock is not None
        assert win.audio_widget is not None
        assert len(win.audio_widget.segments()) == 1

        # Reopening reuses the exact dock & preserves user segments
        first_widget = win.audio_widget
        win.openAudio()
        assert win.audio_widget is first_widget
        assert len(win.audio_widget.segments()) == 1

        # Video -> Audio playhead sync
        win._update_audio_playhead(10)  # 10 / 20 fps = 0.5s
        assert win.audio_widget.canvas.playhead_time == pytest.approx(0.5, abs=1e-4)

        # Audio -> Video seek sync
        win.audio_widget.timeSeekRequested.emit(1.25)  # 1.25 * 20 fps = frame 25
        assert win.jumped_frames[-1] == 25

        # Audio -> Behavior Timeline interval sync
        win.audio_widget.send_segments_to_timeline()
        assert len(win.behavior_controller.intervals) == 1
        iv = win.behavior_controller.intervals[0]
        assert iv["behavior"] == "chirp"
        assert iv["start_frame"] == 5
        assert iv["end_frame"] == 15
        assert iv["category"] == "Audio"

        # Explicit cleanup (video change / closeFile) DOES tear everything down cleanly
        win._cleanup_audio_ui()
        assert win.audio_widget is None
        assert win.audio_dock is None
        assert win._audio_loader is None
    finally:
        win._cleanup_audio_ui()
        win.close()


def test_media_workflow_async_ready_and_failed_update_open_audio_widget(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    loader = _make_synthetic_loader(
        tmp_path, monkeypatch, sr=16_000, duration_s=1.0, fps=20.0
    )

    class _HostWindow(QtWidgets.QMainWindow, MediaWorkflowMixin):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(tmp_path / "demo.mp4")
            self.fps = 20.0
            self.num_frames = 20
            self.frame_number = 4
            self.isPlaying = False
            self.audio_widget = None
            self.audio_dock = None
            self._audio_loader = None
            self._pending_audio_video_path = self.video_file
            self._pending_audio_fps = 20.0
            self._pending_audio_request_token = "tok-async"
            self.async_started = 0

        def _ensure_audio_loader_async(self) -> None:
            self.async_started += 1

    win = _HostWindow()
    try:
        win.openAudio()
        assert win.async_started == 1
        assert win.audio_widget is not None
        assert win.audio_widget.audio_loader is None
        assert "decoding" in win.audio_widget.status_label.text().lower()

        # Async decode finishes -> attaches loader to open AudioWidget & aligns playhead
        win._on_audio_loader_async_ready(loader, "tok-async")
        assert win.audio_widget.audio_loader is loader
        assert win.audio_widget.canvas.has_audio is True
        assert win.audio_widget.canvas.playhead_time == pytest.approx(0.2, abs=1e-4)

        # Async decode failure on a silent video updates AudioWidget without crashing
        win._cleanup_audio_ui()
        win._pending_audio_video_path = str(tmp_path / "silent.mp4")
        win._pending_audio_fps = 20.0
        win._pending_audio_request_token = "tok-fail"
        win.openAudio()
        win._on_audio_loader_async_failed("no audio stream", "tok-fail")
        assert win.audio_widget is not None
        assert "external audio" in win.audio_widget.status_label.text().lower()
    finally:
        win._cleanup_audio_ui()
        win.close()
