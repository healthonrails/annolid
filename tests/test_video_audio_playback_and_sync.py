from __future__ import annotations

import builtins
import math
import os
import struct
import subprocess
from types import SimpleNamespace
import wave

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from annolid.core.media import audio as core_audio
from annolid.core.media.audio import (
    AudioBuffer,
    AudioLoadError,
    AudioTrackMixSpec,
    mix_synchronized_audio_buffers,
)
from annolid.core.media.video import PlaybackClock
from annolid.data.audios import AudioLoader
from annolid.gui.mixins.behavior_interaction_mixin import BehaviorInteractionMixin
from annolid.gui.mixins.core_interaction_mixin import CoreInteractionMixin
from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin
from annolid.gui.widgets import audio as audio_widget_mod
from annolid.gui.widgets.audio import AudioWidget, _downsample_waveform_envelope
from annolid.gui.widgets.boris_sync_dock import BorisSyncWidget
from annolid.utils import audio_playback


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture(autouse=True)
def _clean_audio_playback_state(monkeypatch):
    monkeypatch.delenv("ANNOLID_DISABLE_AUDIO", raising=False)
    audio_playback.stop_audio_playback()
    audio_playback.reset_audio_availability_cache()
    yield
    audio_playback.stop_audio_playback()
    audio_playback.reset_audio_availability_cache()


# ---------------------------------------------------------------------------
# 1. Hardware-clocked streaming audio_playback + PlaybackClock slaving
# ---------------------------------------------------------------------------


def test_audio_playback_output_stream_hardware_clock_fade_in_and_generation(
    monkeypatch,
):
    created = {}

    class _CallbackStop(Exception):
        pass

    class _FakeOutputStream:
        def __init__(self, *, samplerate, channels, dtype, callback, finished_callback):
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.callback = callback
            self.finished_callback = finished_callback
            self.started = False
            self.stopped = False
            self.closed = False
            created["stream"] = self

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    fake_sd = SimpleNamespace(
        OutputStream=_FakeOutputStream,
        CallbackStop=_CallbackStop,
        query_devices=lambda: [{"max_output_channels": 2}],
        play=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Should use OutputStream, not sd.play")
        ),
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", fake_sd)

    # Include NaN, Inf, and >1.0 peak to verify sanitization and clipping.
    samples = np.full(1000, 0.5, dtype=np.float32)
    samples[10] = np.nan
    samples[11] = np.inf
    samples[12] = 2.5

    assert audio_playback.play_audio_buffer(samples, 1000, blocking=False) is True
    stream = created["stream"]
    assert stream.started is True
    gen = audio_playback.current_playback_generation()
    assert audio_playback.is_audio_playing(expected_generation=gen) is True
    assert audio_playback.is_audio_playing(expected_generation=gen + 1) is False

    # Simulate PortAudio pulling 400 frames -> DAC elapsed = 0.4s.
    out = np.empty((400, 1), dtype=np.float32)
    stream.callback(out, 400, None, None)
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) <= 1.0 + 1e-6
    assert float(out[0, 0]) == 0.0  # 4 ms fade-in starts at 0 (click-free)
    assert float(out[10, 0]) == 0.0  # NaN sanitized to 0

    now = audio_playback._STREAM_STATE["last_callback_wall_s"]
    elapsed = audio_playback.get_audio_playback_elapsed_sec(
        expected_generation=gen, now_s=now + 0.02
    )
    assert elapsed is not None
    assert math.isclose(elapsed, 0.42, abs_tol=1e-4)
    # Wrong generation returns None.
    assert (
        audio_playback.get_audio_playback_elapsed_sec(
            expected_generation=gen + 99, now_s=now
        )
        is None
    )
    # Stalled callback (>0.5s without callback) returns None to prevent video freeze.
    assert (
        audio_playback.get_audio_playback_elapsed_sec(
            expected_generation=gen, now_s=now + 1.0
        )
        is None
    )

    # Pull final 700 frames (only 600 remain -> pads tail with 0 and raises CallbackStop).
    tail = np.full((700, 1), 9.0, dtype=np.float32)
    with pytest.raises(_CallbackStop):
        stream.callback(tail, 700, None, None)
    assert np.all(tail[600:, 0] == 0.0)
    stream.finished_callback()
    assert audio_playback.is_audio_playing(expected_generation=gen) is False

    audio_playback.stop_audio_playback()
    assert stream.stopped is True and stream.closed is True


def test_audio_playback_fallback_without_output_stream_and_dynamic_env_disable(
    monkeypatch,
):
    play_calls = []
    fake_sd = SimpleNamespace(
        query_devices=lambda: [{"max_output_channels": 2}],
        play=lambda arr, sr, blocking=False: play_calls.append(
            (arr.shape, sr, blocking)
        ),
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", fake_sd)

    samples = np.ones(100, dtype=np.float32)
    assert audio_playback.play_audio_buffer(samples, 1000, blocking=False) is True
    assert len(play_calls) == 1
    # Without OutputStream callbacks, DAC clock returns None (wall clock takes over cleanly).
    assert audio_playback.get_audio_playback_elapsed_sec() is None

    # Setting ANNOLID_DISABLE_AUDIO dynamically overrides cached availability.
    monkeypatch.setenv("ANNOLID_DISABLE_AUDIO", "1")
    assert audio_playback.audio_playback_available() is False
    assert audio_playback.play_audio_buffer(samples, 1000, blocking=False) is False

    # Missing Linux /dev/snd cleanly disables playback when availability is checked.
    monkeypatch.delenv("ANNOLID_DISABLE_AUDIO", raising=False)
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: False)
    audio_playback.reset_audio_availability_cache()
    assert audio_playback.audio_playback_available() is False


def test_playback_clock_slaves_to_hardware_audio_dac_clock_and_falls_back_on_end():
    wall_now = [0.0]
    dac_elapsed = [0.100]  # DAC says 0.100s (frame 3 @ 30fps)

    clock = PlaybackClock(
        time_fn=lambda: wall_now[0],
        audio_elapsed_fn=lambda gen: dac_elapsed[0] if gen == 7 else None,
    )
    clock.anchor(0, fps=30.0, speed=1.0, audio_generation=7)

    # Even if wall clock reads 0.0s, PlaybackClock slaves to hardware DAC (0.100s -> frame 3).
    assert clock.next_frame(0, last_frame=100) == 3

    # At 2x speed, 0.100s of DAC playback equals 0.200s of video (frame 6).
    clock.anchor(0, fps=30.0, speed=2.0, audio_generation=7)
    assert clock.next_frame(0, last_frame=100) == 6

    # Once audio finishes (DAC returns None), seamlessly falls back to wall clock.
    dac_elapsed[0] = None
    wall_now[0] = 0.250  # 0.25s * 2x * 30fps = frame 15
    assert clock.next_frame(6, last_frame=100) == 15


# ---------------------------------------------------------------------------
# 2. Core AudioBuffer: ffmpeg resolution, timeout, alignment, stereo, chunked mix
# ---------------------------------------------------------------------------


def test_audio_buffer_ffmpeg_discovery_alignment_timeout_and_zero_fps(
    monkeypatch, tmp_path
):
    fake_bin = tmp_path / "custom_ffmpeg"
    fake_bin.write_bytes(b"")
    monkeypatch.setenv("FFMPEG_BINARY", str(fake_bin))
    assert core_audio._resolve_ffmpeg_binary() == str(fake_bin)

    # Fall back to imageio_ffmpeg when PATH lacks ffmpeg.
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)
    monkeypatch.setattr(core_audio.shutil, "which", lambda _name: None)
    monkeypatch.setitem(
        __import__("sys").modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=lambda: str(fake_bin)),
    )
    assert core_audio._resolve_ffmpeg_binary() == str(fake_bin)

    # Truncated non-4-byte-aligned PCM + NaN sample decodes cleanly without ValueError.
    raw_pcm = struct.pack("<3f", 0.25, float("nan"), -0.5) + b"\xab"

    class _FakeProc:
        returncode = 0

        def __init__(self, *_a, **_kw):
            pass

        def communicate(self, timeout=None):
            assert timeout == 12.5
            return raw_pcm, b""

    monkeypatch.setattr(core_audio.subprocess, "Popen", _FakeProc)
    arr, sr = core_audio._load_audio_ffmpeg("demo.mp4", sample_rate=8000, timeout=12.5)
    assert sr == 8000
    assert arr.shape == (3,)
    assert np.isfinite(arr).all()
    assert math.isclose(float(arr[0]), 0.25, abs_tol=1e-6)
    assert float(arr[1]) == 0.0
    assert math.isclose(float(arr[2]), -0.5, abs_tol=1e-6)

    # Timeout raises AudioLoadError and kills subprocess.
    killed = {"count": 0}

    class _HangingProc:
        returncode = 0

        def __init__(self, *_a, **_kw):
            pass

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=timeout)
            return b"", b""

        def kill(self):
            killed["count"] += 1

    monkeypatch.setattr(core_audio.subprocess, "Popen", _HangingProc)
    with pytest.raises(AudioLoadError, match="timed out"):
        core_audio._load_audio_ffmpeg("demo.mp4", sample_rate=8000, timeout=0.1)
    assert killed["count"] == 1

    # Zero FPS does not raise ZeroDivisionError; duration_sec works.
    buf = AudioBuffer(
        audio_data=np.zeros(4000, dtype=np.float32), sample_rate=2000, fps=0.0
    )
    assert buf.frame_to_sample_index(10) == 0
    assert math.isclose(buf.duration_sec, 2.0, abs_tol=1e-6)


def test_mix_synchronized_audio_buffers_handles_stereo_and_multichunk_resampling():
    # Create a >300k-sample stereo ramp so chunked resampling spans multiple chunks.
    n = 300_000
    ramp = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    stereo_n_c = np.stack([ramp, ramp], axis=1)  # (N, 2)
    stereo_c_n = np.stack([ramp, ramp], axis=0)  # (2, N)

    buf1 = AudioBuffer(audio_data=stereo_n_c, sample_rate=48_000, fps=30.0)
    buf2 = AudioBuffer(audio_data=stereo_c_n, sample_rate=48_000, fps=30.0)

    mixed, sr = mix_synchronized_audio_buffers(
        [
            AudioTrackMixSpec(buffer=buf1, gain=0.4),
            AudioTrackMixSpec(buffer=buf2, gain=0.4),
        ],
        primary_start_sec=0.0,
        target_sample_rate=48_000,
        playback_speed=1.5,
    )
    assert sr == 48_000
    assert mixed.ndim == 1
    assert mixed.shape[0] == 200_000
    assert np.isfinite(mixed).all()
    assert math.isclose(float(mixed[0]), -0.4, abs_tol=1e-3)
    assert math.isclose(float(mixed[-1]), 0.4, abs_tol=1e-3)


# ---------------------------------------------------------------------------
# 3. Mixins: async ready respects speed/mix, failure clears pending, step_size sync
# ---------------------------------------------------------------------------


def test_media_workflow_async_audio_ready_uses_sync_player_and_failed_clears_pending():
    class _Host(MediaWorkflowMixin):
        def __init__(self):
            self.audio_widget = None
            self._audio_loader = None
            self.isPlaying = True
            self.frame_number = 24
            self._pending_audio_video_path = "/tmp/clip.mp4"
            self._pending_audio_fps = 30.0
            self._pending_audio_request_token = "tok-1"
            self.sync_play_calls = []
            self.anchored = []

        def _cancel_audio_loader_job(self):
            return None

        def _play_synchronized_video_audio(self, start_frame=None, ensure_ready=False):
            self.sync_play_calls.append(start_frame)

        def _anchor_playback_clock(self, frame_number=None, speed=None):
            self.anchored.append(frame_number)

    host = _Host()
    raw_play_calls = []
    loader = SimpleNamespace(
        play=lambda start_frame=None: raw_play_calls.append(start_frame),
        stop=lambda: None,
    )
    host._on_audio_loader_async_ready(loader, "tok-1")
    assert host.sync_play_calls == [24]
    assert raw_play_calls == []  # routed through _play_synchronized_video_audio
    assert host.anchored == [24]

    # Failure clears pending path so silent videos do not re-spawn ffmpeg on every Play.
    host._pending_audio_video_path = "/tmp/silent.mp4"
    host._pending_audio_fps = 30.0
    host._pending_audio_request_token = "tok-2"
    host._on_audio_loader_async_failed("no audio stream", "tok-2")
    assert host._pending_audio_video_path is None
    assert host._pending_audio_fps is None
    assert host._pending_audio_request_token is None


def test_synchronized_audio_handles_fast_forward_step_size_and_live_step_updates(
    monkeypatch,
):
    played = []
    stopped = {"count": 0}
    monkeypatch.setattr(
        audio_playback,
        "play_audio_buffer",
        lambda arr, sr, blocking=False: (played.append((arr.shape[0], sr)), True)[1],
    )
    monkeypatch.setattr(
        audio_playback,
        "stop_audio_playback",
        lambda: stopped.__setitem__("count", stopped["count"] + 1),
    )

    buf = AudioBuffer(
        audio_data=np.full(48_000 * 2, 0.2, dtype=np.float32),
        sample_rate=48_000,
        fps=30.0,
    )
    loader = SimpleNamespace(
        _buffer=buf,
        play=lambda start_frame=0: (played.append(("direct", start_frame)), True)[1],
        stop=lambda: None,
    )

    class _Host(BehaviorInteractionMixin, CoreInteractionMixin):
        def __init__(self):
            self.isPlaying = True
            self.frame_number = 0
            self._playback_speed = 1.0
            self.step_size = 5
            self.boris_sync_widget = None
            self.stepSizeWidget = SimpleNamespace(set_value=lambda _v: None)
            self.anchored = []

        def _active_audio_loader(self, ensure_ready=False):
            return loader

        def _estimate_recording_time(self, frame_idx):
            return float(frame_idx) / 30.0

        def _anchor_playback_clock(self, frame_number=None, speed=None):
            self.anchored.append(frame_number)

    host = _Host()
    # step_size=5 -> effective_speed=5.0 (>4.0) -> mutes/stops cleanly instead of 1x audio.
    host._play_synchronized_video_audio(0)
    assert stopped["count"] == 1
    assert played == []

    # step_size=2 -> effective_speed=2.0 -> mixes audio at 2x speed (1.0s = 48,000 samples).
    host.update_step_size(2)
    assert played == [(48_000, 48_000)]
    assert host.anchored == [0]

    # Dropping back to step_size=1 resumes direct 1x audio immediately.
    host.frame_number = 15
    host.update_step_size(1)
    assert played[-1] == ("direct", 15)
    assert host.anchored[-1] == 15


# ---------------------------------------------------------------------------
# 4. AudioWidget & BorisSyncWidget fixes
# ---------------------------------------------------------------------------


def test_audio_widget_downsampling_click_play_all_wav_fallback_and_lean_mode(
    qapp, monkeypatch, tmp_path
):
    # Waveform envelope downsampling bounds plotted vertices while preserving peaks.
    long_y = np.zeros(200_000, dtype=np.float32)
    long_y[50_000] = 0.95
    long_y[120_000] = -0.88
    plot_t, plot_y = _downsample_waveform_envelope(long_y, 48_000.0, max_bins=1000)
    assert plot_t.shape == plot_y.shape
    assert plot_y.shape[0] <= 2000
    assert float(np.max(plot_y)) == pytest.approx(0.95)
    assert float(np.min(plot_y)) == pytest.approx(-0.88)

    # AudioLoader backed by a 1.5s clip.
    buf = AudioBuffer(
        audio_data=np.linspace(-0.5, 0.5, 15_000, dtype=np.float32),
        sample_rate=10_000,
        fps=10.0,
    )
    monkeypatch.setattr(AudioBuffer, "from_file", staticmethod(lambda *_a, **_kw: buf))
    loader = AudioLoader(str(tmp_path / "clip.mp4"), fps=10.0)
    loader.set_playhead_frame(12)  # Move playhead near end

    play_calls = []
    stop_calls = {"count": 0}
    monkeypatch.setattr(
        audio_widget_mod,
        "play_audio_buffer",
        lambda arr, sr, blocking=False: (play_calls.append((arr.shape[0], sr)), True)[
            1
        ],
    )
    monkeypatch.setattr(
        loader,
        "play",
        lambda start_frame=None: (
            play_calls.append(("loader_play", start_frame)),
            False,
        )[1],
    )
    monkeypatch.setattr(
        loader, "stop", lambda: stop_calls.__setitem__("count", stop_calls["count"] + 1)
    )

    widget = AudioWidget(str(tmp_path / "clip.mp4"), audio_loader=loader)
    try:
        # play_all passes start_frame=0 and shows unavailable message when play returns False.
        widget.play_all()
        assert play_calls[-1] == ("loader_play", 0)
        assert "unavailable" in widget.status_label.text().lower()

        # Matplotlib MouseEvent with button=1 (int) works under PySide6 and clamps end_sec <= duration.
        widget._on_canvas_press(SimpleNamespace(button=1, xdata=1.2))
        widget._on_canvas_release(SimpleNamespace(button=1, xdata=1.2))
        assert widget._selection is not None
        assert widget._selection[0] == pytest.approx(1.2, abs=1e-3)
        assert widget._selection[1] <= widget._duration_sec + 1e-6

        # Saving .wav works without soundfile via stdlib wave fallback.
        out_wav = tmp_path / "saved_seg.wav"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *_a, **_kw: (str(out_wav), "WAV (*.wav)")),
        )
        orig_import = builtins.__import__

        def _block_soundfile(name, *args, **kwargs):
            if name == "soundfile":
                raise ImportError("no soundfile")
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_soundfile)
        widget.save_selected_or_current_segment()
        assert out_wav.exists()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getframerate() == 10_000
            assert wf.getnchannels() == 1
            assert wf.getnframes() > 0

        # Empty and very short (<256) audio plot without IndexError/ValueError.
        short_loader = SimpleNamespace(
            audio_data=np.zeros(32, dtype=np.float32),
            sample_rate=8000,
            stop=lambda: None,
        )
        widget.set_audio_loader(short_loader)
        empty_loader = SimpleNamespace(
            audio_data=np.empty(0, dtype=np.float32),
            sample_rate=8000,
            stop=lambda: None,
        )
        widget.set_audio_loader(empty_loader)
        assert widget._duration_sec == 0.0
    finally:
        before_close = stop_calls["count"]
        widget.close()
        assert stop_calls["count"] >= before_close

    # Lean install mode works natively without matplotlib (renders waveform + spectrogram via Qt).
    def _block_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("no matplotlib")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)
    lean_widget = AudioWidget(str(tmp_path / "clip.mp4"), audio_loader=loader)
    try:
        assert lean_widget._duration_sec > 0.0
        assert lean_widget.canvas.has_audio is True
        lean_widget.resize(640, 320)
        assert not lean_widget.canvas.splitter.grab().isNull()
    finally:
        lean_widget.close()


def test_boris_sync_widget_emits_audio_mix_changed_on_unmuted_tile_removal(
    qapp, tmp_path
):
    sec_vid = tmp_path / "cam2.avi"
    writer = cv2.VideoWriter(
        str(sec_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24)
    )
    for _ in range(5):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()

    sec_buf = AudioBuffer(
        audio_data=np.full(8000, 0.3, dtype=np.float32), sample_rate=8000, fps=10.0
    )
    sync_w = BorisSyncWidget()
    mix_events = []
    sync_w.audioMixChanged.connect(lambda: mix_events.append(1))
    try:
        tile = sync_w.add_secondary_video(
            sec_vid, player_id="2", offset_s=0.0, audio_buffer=sec_buf
        )
        tile.set_audio_muted(False)
        mix_events.clear()
        sync_w.remove_secondary_video(tile)
        assert len(mix_events) == 1
        assert tile._audio_buffer is None
    finally:
        sync_w.shutdown()
        sync_w.deleteLater()


# ---------------------------------------------------------------------------
# 5. Regression tests: PySide6 async audio bridge, default step_size, EOF
#    rewind, and output-device sample-rate / channel adaptation
# ---------------------------------------------------------------------------


def test_async_audio_loader_delivers_on_gui_thread_for_deep_mixin_window(
    qapp, monkeypatch
):
    import time

    from qtpy import QtCore

    from annolid.gui.mixins import media_workflow_mixin as mwm
    from annolid.gui.mixins.window_mixin_bundle import AnnolidWindowMixinBundle

    class _DeepMixinWindow(AnnolidWindowMixinBundle, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.audio_widget = None
            self.audio_dock = None
            self._audio_loader = None
            self.isPlaying = True
            self.frame_number = 7
            self.fps = 30.0
            self.video_file = "/tmp/sound_clip.mp4"
            self.played: list[tuple[int | None, bool]] = []
            self.anchored: list[int | None] = []

        def _play_synchronized_video_audio(
            self, start_frame=None, *, ensure_ready: bool = True
        ) -> None:
            _ = ensure_ready
            self.played.append(
                (start_frame, QtCore.QThread.currentThread() == qapp.thread())
            )

        def _anchor_playback_clock(self, frame_number=None, *, speed=None) -> None:
            _ = speed
            self.anchored.append(frame_number)

    class _FakeLoader:
        def __init__(self, path: str, fps: float = 29.97) -> None:
            self.path = path
            self.fps = fps
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(mwm, "AudioLoader", _FakeLoader)

    win = _DeepMixinWindow()
    try:
        win._configure_audio_for_video("/tmp/sound_clip.mp4", 30.0, eager=False)
        assert win._audio_loader is None

        win._ensure_audio_loader_async()
        deadline = time.monotonic() + 2.0
        while win._audio_loader is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert isinstance(win._audio_loader, _FakeLoader)
        assert win.played == [(7, True)]
        assert win.anchored == [7]
        assert getattr(win, "_pending_audio_video_path", None) is None

        # Failure delivery also runs on the GUI thread and clears pending path.
        def _failing_loader(_path: str, fps: float = 29.97):  # noqa: ARG001
            raise RuntimeError("no audio track")

        monkeypatch.setattr(mwm, "AudioLoader", _failing_loader)
        win._configure_audio_for_video("/tmp/silent_clip.mp4", 30.0, eager=False)
        win._ensure_audio_loader_async()
        deadline = time.monotonic() + 2.0
        while (
            getattr(win, "_pending_audio_video_path", None) is not None
            and time.monotonic() < deadline
        ):
            qapp.processEvents()
            time.sleep(0.01)
        assert getattr(win, "_pending_audio_video_path", None) is None
    finally:
        win._release_audio_loader()
        win.close()
        win.deleteLater()


def test_annolid_window_defaults_step_size_to_one_and_preserves_after_close(
    qapp, monkeypatch, tmp_path
):
    from annolid.gui.app import AnnolidWindow

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANNOLID_DISABLE_BOT_AUTOSTART", "1")
    win = AnnolidWindow(config={})
    try:
        assert win.step_size == 1
        assert win.stepSizeWidget.step_size_spin_box.value() == 1

        win.update_step_size(5)
        assert win.step_size == 5
        assert win.stepSizeWidget.step_size_spin_box.value() == 5

        assert win.closeFile(suppress_tracking_prompt=True) is True
        assert win.step_size == 1
        assert win.stepSizeWidget.step_size_spin_box.value() == 1
    finally:
        win.setClean()
        win.close()
        win.deleteLater()


def test_lowering_step_size_while_playing_triggers_lazy_audio_decode(monkeypatch):
    ensure_flags: list[bool] = []
    monkeypatch.setattr(audio_playback, "stop_audio_playback", lambda: None)

    class _Host(BehaviorInteractionMixin, CoreInteractionMixin):
        def __init__(self) -> None:
            self.isPlaying = True
            self.frame_number = 4
            self._playback_speed = 1.0
            self.step_size = 5
            self.boris_sync_widget = None
            self.stepSizeWidget = SimpleNamespace(set_value=lambda _v: None)

        def _active_audio_loader(self, ensure_ready: bool = False):
            ensure_flags.append(bool(ensure_ready))
            return None

        def _anchor_playback_clock(self, frame_number=None, speed=None) -> None:
            _ = (frame_number, speed)

    host = _Host()
    host._play_synchronized_video_audio(4, ensure_ready=True)
    assert ensure_flags == []  # muted while step_size=5 (>4x)

    host.update_step_size(1)
    assert ensure_flags == [True]


def test_play_video_at_eof_rewinds_to_frame_zero_before_starting_audio():
    from annolid.gui.mixins.playback_draw_mixin import PlaybackDrawMixin

    class _FakeTimer:
        def __init__(self) -> None:
            self.active = False

        def isActive(self) -> bool:
            return self.active

        def start(self, _interval: int) -> None:
            self.active = True

        def stop(self) -> None:
            self.active = False

    class _Host(PlaybackDrawMixin):
        def __init__(self) -> None:
            self.video_loader = object()
            self.timer = _FakeTimer()
            self.fps = 30.0
            self._playback_speed = 1.0
            self.num_frames = 60
            self.frame_number = 59
            self.isPlaying = False
            self._suppress_audio_seek = False
            self.reject_seek = False
            self.audio_starts: list[int | None] = []
            self.button_states: list[bool] = []

        def set_frame_number(self, frame_idx: int) -> None:
            if not self.reject_seek:
                self.frame_number = int(frame_idx)

        def _play_synchronized_video_audio(
            self, start_frame=None, *, ensure_ready: bool = True
        ) -> None:
            _ = ensure_ready
            self.audio_starts.append(start_frame)

        def _stop_synchronized_video_audio(self) -> None:
            return None

        def _set_play_button_state(self, playing: bool) -> None:
            self.button_states.append(bool(playing))

    host = _Host()
    host.startPlaying()
    assert host.isPlaying is True
    assert host.frame_number == 0
    assert host.audio_starts == [0]
    assert host.timer.active is True

    # If rewind is rejected (e.g. unsaved changes cancel), abort playback cleanly.
    host.stopPlaying()
    host.frame_number = 59
    host.reject_seek = True
    host.audio_starts.clear()
    host.startPlaying()
    assert host.isPlaying is False
    assert host.frame_number == 59
    assert host.audio_starts == []
    assert host.timer.active is False
    assert host.button_states[-1] is False


def test_audio_playback_adapts_2d_mono_and_unsupported_device_rate_or_channels(
    monkeypatch,
):
    attempts: list[tuple[int, int]] = []
    created: dict[str, object] = {}

    class _PortAudioError(Exception):
        pass

    class _CallbackStop(Exception):
        pass

    class _StrictStereo48kStream:
        def __init__(self, *, samplerate, channels, dtype, callback, finished_callback):
            attempts.append((int(samplerate), int(channels)))
            if int(samplerate) != 48_000 or int(channels) != 2:
                raise _PortAudioError("Invalid sample rate or channel count")
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.callback = callback
            self.finished_callback = finished_callback
            self.started = False
            created["stream"] = self

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    def _query_devices(*_args, **kwargs):
        if kwargs.get("kind") == "output":
            return {"max_output_channels": 2, "default_samplerate": 48_000.0}
        return [{"max_output_channels": 2, "default_samplerate": 48_000.0}]

    fake_sd = SimpleNamespace(
        OutputStream=_StrictStereo48kStream,
        PortAudioError=_PortAudioError,
        CallbackStop=_CallbackStop,
        query_devices=_query_devices,
        play=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Should succeed via adapted OutputStream")
        ),
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", fake_sd)

    # 2D single-channel (N, 1) at 24 kHz for 0.1s -> resamples to 48 kHz and duplicates to stereo.
    mono_2d = np.full((2400, 1), 0.25, dtype=np.float32)
    assert audio_playback.play_audio_buffer(mono_2d, 24_000, blocking=False) is True
    assert attempts == [(24_000, 1), (48_000, 1), (48_000, 2)]
    stream = created["stream"]
    assert stream.started is True
    assert audio_playback._STREAM_STATE["sample_rate"] == 48_000
    assert audio_playback._STREAM_STATE["total_frames"] == 4800

    # Callback fills stereo outdata without shape mismatch.
    out = np.empty((256, 2), dtype=np.float32)
    stream.callback(out, 256, None, None)
    assert np.allclose(out[:, 0], out[:, 1])
    assert np.isfinite(out).all()
    audio_playback.stop_audio_playback()

    # Also verify 2D single-channel (N, 1) plays cleanly on a normal mono-capable OutputStream.
    mono_created: dict[str, object] = {}

    class _MonoStream:
        def __init__(self, *, samplerate, channels, dtype, callback, finished_callback):
            self.samplerate = samplerate
            self.channels = channels
            self.callback = callback
            self.finished_callback = finished_callback
            mono_created["stream"] = self

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    fake_sd_mono = SimpleNamespace(
        OutputStream=_MonoStream,
        CallbackStop=_CallbackStop,
        query_devices=_query_devices,
        play=lambda *_a, **_kw: None,
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "sd", fake_sd_mono)
    assert audio_playback.play_audio_buffer(mono_2d, 24_000, blocking=False) is True
    mono_out = np.empty((128, 1), dtype=np.float32)
    mono_created["stream"].callback(mono_out, 128, None, None)
    assert np.isfinite(mono_out).all()
    audio_playback.stop_audio_playback()


def test_blocking_audio_playback_stop_does_not_deadlock(monkeypatch):
    import threading
    import time

    # 1) OutputStream path: blocking=True must release _STREAM_LOCK while waiting
    #    so stop_audio_playback() immediately wakes the worker thread.
    started_os = threading.Event()
    stream_events: dict[str, bool] = {"stopped": False, "closed": False}

    class _BlockingOutputStream:
        def __init__(self, *, samplerate, channels, dtype, callback, finished_callback):
            self.callback = callback
            self.finished_callback = finished_callback

        def start(self) -> None:
            started_os.set()

        def stop(self) -> None:
            stream_events["stopped"] = True

        def close(self) -> None:
            stream_events["closed"] = True

    fake_sd_stream = SimpleNamespace(
        OutputStream=_BlockingOutputStream,
        CallbackStop=StopIteration,
        query_devices=lambda *_a, **_k: [
            {"max_output_channels": 2, "default_samplerate": 24_000.0}
        ],
        play=lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("Should use OutputStream when available")
        ),
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", fake_sd_stream)

    worker_result: list[bool] = []
    t_stream = threading.Thread(
        target=lambda: worker_result.append(
            audio_playback.play_audio_buffer(
                np.zeros(24_000, dtype=np.float32), 24_000, blocking=True
            )
        ),
        daemon=True,
    )
    t_stream.start()
    assert started_os.wait(2.0), "OutputStream never started"

    t0 = time.perf_counter()
    audio_playback.stop_audio_playback()
    stop_elapsed = time.perf_counter() - t0
    t_stream.join(timeout=2.0)

    assert stop_elapsed < 0.5, f"stop_audio_playback() blocked for {stop_elapsed:.2f}s"
    assert not t_stream.is_alive(), (
        "blocking OutputStream playback did not wake on stop"
    )
    assert worker_result == [True]
    assert stream_events["stopped"] is True and stream_events["closed"] is True

    # 2) Fallback sd.play path (without OutputStream): blocking=True must NOT
    #    hold _STREAM_LOCK across sd.play(..., blocking=True).
    started_fb = threading.Event()
    stopped_fb = threading.Event()

    class _FallbackSD:
        def query_devices(self, *_a, **_k):
            return [{"max_output_channels": 2, "default_samplerate": 24_000.0}]

        def play(self, _arr, _sr, blocking=False):
            started_fb.set()
            if blocking:
                stopped_fb.wait(timeout=5.0)

        def stop(self):
            stopped_fb.set()

    audio_playback.reset_audio_availability_cache()
    monkeypatch.setattr(audio_playback, "sd", _FallbackSD())

    fb_result: list[bool] = []
    t_fb = threading.Thread(
        target=lambda: fb_result.append(
            audio_playback.play_audio_buffer(
                np.zeros(24_000, dtype=np.float32), 24_000, blocking=True
            )
        ),
        daemon=True,
    )
    t_fb.start()
    assert started_fb.wait(2.0), "Fallback sd.play never started"

    t1 = time.perf_counter()
    audio_playback.stop_audio_playback()
    fb_stop_elapsed = time.perf_counter() - t1
    t_fb.join(timeout=2.0)

    assert fb_stop_elapsed < 0.5, (
        f"Fallback stop_audio_playback() blocked for {fb_stop_elapsed:.2f}s"
    )
    assert not t_fb.is_alive(), "Fallback blocking sd.play did not wake on stop"
    assert fb_result == [True]
