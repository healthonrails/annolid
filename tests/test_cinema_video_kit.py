"""Regression tests for ``annolid.services.cinema_video_kit``."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from annolid.services import cinema_video_kit as ckit


def _write_test_wav(path: Path, stereo: np.ndarray, sr: int = 44100) -> Path:
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _read_test_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return arr.reshape(-1, ch), sr


def test_cinema_video_kit_lean_import_has_no_heavy_top_level_deps() -> None:
    code = (
        "import sys; import annolid.services.cinema_video_kit as m; "
        "heavy = [k for k in ('qtpy','cv2','scipy','torch','matplotlib','playwright') if k in sys.modules]; "
        "assert not heavy, f'unexpected heavy imports: {heavy}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr


def test_synthesize_studio_soundtrack_and_reactive_metadata(tmp_path: Path) -> None:
    wav_path = tmp_path / "track.wav"
    reactive_path = tmp_path / "reactive.json"

    reactive = ckit.synthesize_studio_soundtrack(
        wav_path,
        reactive_path,
        duration_s=2.5,
        bpm=120.0,
        energy="sizzle",
        seed=42,
        fps=30,
    )

    assert wav_path.exists()
    assert reactive_path.exists()
    stereo, sr = _read_test_wav(wav_path)
    assert sr == ckit.STUDIO_SAMPLE_RATE
    assert stereo.shape[1] == 2
    assert stereo.shape[0] == int(round(2.5 * sr))
    assert float(np.max(np.abs(stereo))) > 0.05

    loaded = json.loads(reactive_path.read_text(encoding="utf-8"))
    assert loaded["fps"] == 30
    assert loaded["bpm"] == pytest.approx(120.0)
    assert len(loaded["bands"]) == len(reactive["bands"]) == 75
    assert len(loaded["bands"][0]) == 16
    assert all(0.0 <= p <= 1.0 for p in loaded["beat_pulse"])


def test_synthesize_studio_soundtrack_works_without_scipy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _block_scipy(name: str, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("simulated lean install without scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_scipy)
    wav_path = tmp_path / "lean_track.wav"
    reactive = ckit.synthesize_studio_soundtrack(
        wav_path,
        duration_s=1.2,
        bpm=118.0,
        energy="documentary",
        seed=7,
    )
    assert wav_path.exists()
    assert len(reactive["bands"]) == 36


def test_mix_voiceover_with_ducked_music_attenuates_during_speech(
    tmp_path: Path,
) -> None:
    sr = ckit.STUDIO_SAMPLE_RATE
    dur_s = 3.0
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr

    # Constant steady music bed at 1.0 amplitude (220 Hz sine)
    music_sig = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    music_wav = _write_test_wav(
        tmp_path / "music.wav", np.column_stack([music_sig, music_sig]), sr
    )

    # Voice active only in middle [1.0s, 2.0s] using a distinct 880 Hz tone
    voice_sig = np.zeros(n, dtype=np.float64)
    voice_sig[sr : 2 * sr] = 0.4 * np.sin(2.0 * np.pi * 880.0 * t[sr : 2 * sr])
    voice_wav = _write_test_wav(
        tmp_path / "voice.wav", np.column_stack([voice_sig, voice_sig]), sr
    )

    out_wav = tmp_path / "mixed.wav"
    ckit.mix_voiceover_with_ducked_music(
        voice_wav,
        music_wav,
        out_wav,
        music_idle_gain=0.60,
        music_duck_gain=0.10,
        voice_gain=0.0,  # Zero voice in output so we directly measure ducked music energy
        sr=sr,
    )
    mixed, out_sr = _read_test_wav(out_wav)
    assert out_sr == sr

    # Measure RMS in silent-voice window [0.1s..0.6s] vs active-voice window [1.2s..1.8s]
    rms_idle = float(np.sqrt(np.mean(mixed[int(0.1 * sr) : int(0.6 * sr), 0] ** 2)))
    rms_ducked = float(np.sqrt(np.mean(mixed[int(1.2 * sr) : int(1.8 * sr), 0] ** 2)))
    assert rms_idle > 0.15
    assert rms_ducked < rms_idle * 0.35


def test_video_clip_reader_and_asset_store(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("qtpy")

    from annolid.services.explainer_video_kit import ensure_offscreen_qt_app

    ensure_offscreen_qt_app()

    clip_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        30.0,
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for i in range(6):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, :, 2] = 30 + i * 35  # Distinct red channel per frame
            writer.write(frame)
    finally:
        writer.release()

    with ckit.VideoClipReader(clip_path) as reader:
        assert reader.frame_count == 6
        q0 = reader.get_qimage(0)
        q5 = reader.get_at_frac(1.0)
        qt = reader.get_at_time(0.10, fps=30.0)
        assert (q0.width(), q0.height()) == (64, 48)
        assert (q5.width(), q5.height()) == (64, 48)
        assert (qt.width(), qt.height()) == (64, 48)
        assert q5.pixelColor(32, 24).red() > q0.pixelColor(32, 24).red() + 100

    tel_path = tmp_path / "telemetry.json"
    tel_path.write_text(
        json.dumps(
            {
                "tasks": {
                    "novel_object": {
                        "frames": [{"behavior": "sniff", "speed_cms": 4.2}]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    store = ckit.CinemaAssetStore(clips_dir=tmp_path, telemetry_path=tel_path)
    try:
        assert store.clip(clip_path).frame_count == 6
        assert store.task_frame_meta("novel_object", 0)["behavior"] == "sniff"
        assert store.task_frame_meta("unknown_task", 0)["behavior"] == "explore"
    finally:
        store.close()


def test_wipe_comparison_preserves_intersect_clip_between_left_and_right() -> None:
    qtpy = pytest.importorskip("qtpy")
    from qtpy import QtCore, QtGui

    _ = qtpy
    from annolid.services.explainer_video_kit import ensure_offscreen_qt_app

    ensure_offscreen_qt_app()

    # Pure amber image on the left, pure cyan image on the right
    left_img = QtGui.QImage(200, 120, QtGui.QImage.Format_RGB888)
    left_img.fill(QtGui.QColor(240, 160, 20))
    right_img = QtGui.QImage(200, 120, QtGui.QImage.Format_RGB888)
    right_img.fill(QtGui.QColor(20, 180, 240))

    canvas = QtGui.QImage(320, 220, QtGui.QImage.Format_RGB888)
    canvas.fill(QtGui.QColor("#090E1A"))
    painter = QtGui.QPainter(canvas)
    try:
        rect = QtCore.QRectF(20, 20, 280, 160)
        ckit.draw_wipe_comparison(
            painter,
            left_img,
            right_img,
            rect,
            0.5,
            left_label="LEFT",
            right_label="RIGHT",
        )
        ckit.draw_vignette(painter, top_h=20, bot_h=20, canvas_w=320, canvas_h=220)
        ckit.draw_chapter_bar(painter, 1, 4, "Test", canvas_w=320)
        ckit.draw_cinema_lower_third(
            painter,
            eyebrow="TEST",
            title="Title",
            subtitle="Sub",
            y=150,
            max_w=240,
        )
        ckit.draw_callout_chip(painter, 20, 120, 200, "Heading", "Detail")
        ckit.draw_audio_spectrum(painter, 0.5, x=220, y=190, w=80, h=20)
    finally:
        painter.end()

    # Regression check: left half (x=80, y=100) must show LEFT amber, right half (x=240, y=100) RIGHT cyan!
    c_left = canvas.pixelColor(80, 100)
    c_right = canvas.pixelColor(240, 100)
    assert c_left.red() > 180 and c_left.blue() < 80
    assert c_right.blue() > 180 and c_right.red() < 80


def test_glass_box_and_cinema_badge_ignore_leaked_painter_brush() -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtGui

    from annolid.services.explainer_video_kit import ensure_offscreen_qt_app

    ensure_offscreen_qt_app()

    canvas = QtGui.QImage(320, 220, QtGui.QImage.Format_RGB888)
    canvas.fill(QtGui.QColor("#0B1221"))
    painter = QtGui.QPainter(canvas)
    try:
        # Simulate a caller leaving a bright amber fill brush active on the painter
        painter.setBrush(QtGui.QColor("#FBBF24"))
        ckit.draw_glass_box(
            painter, QtCore.QRectF(20, 20, 140, 80), accent_hex="#38BDF8", bg_alpha=240
        )
        ckit.draw_cinema_badge(painter, 20, 120, "TEST BADGE", accent_hex="#34D399")
        ckit.draw_card_vignette(painter, QtCore.QRectF(180, 20, 120, 120), radius=14.0)
        ckit.draw_progress_bar(painter, 180, 160, 120, 16, 0.75, "#38BDF8")
        ckit.draw_fitted_text(
            painter,
            QtCore.QRectF(20, 170, 140, 28),
            "Very Long Text That Shrinks Cleanly Inside Its Box",
            size=24,
            min_size=10,
        )
    finally:
        painter.end()

    # Interior of glass box & badge must stay dark obsidian, never overwritten by bright amber!
    box_center = canvas.pixelColor(90, 60)
    assert box_center.red() < 40 and box_center.green() < 40 and box_center.blue() < 60
    badge_bg = canvas.pixelColor(110, 137)
    assert badge_bg.red() < 60 or badge_bg.green() > 100
    bar_filled = canvas.pixelColor(210, 168)
    assert bar_filled.blue() > 150


def test_synthesize_narrated_ducked_audio_silent_preview(tmp_path: Path) -> None:
    from annolid.services.explainer_video_kit import BeatSpec, ExplainerSceneSpec

    scenes = [
        ExplainerSceneSpec(
            id="s1",
            chapter_title="Intro",
            short_tab="Intro",
            beats=[BeatSpec("b1", "Short test narration beat.")],
        )
    ]
    res = ckit.synthesize_narrated_ducked_audio(
        scenes,
        tmp_path,
        bpm=116.0,
        energy="documentary",
        seed=123,
        silent=True,
    )
    assert res["duration_s"] > 0.5
    assert Path(res["master_audio_path"]).is_file()
    assert Path(res["music_wav_path"]).is_file()
    assert Path(res["reactive_json_path"]).is_file()


def test_write_cinema_publish_bundle_creates_youtube_and_x_post(tmp_path: Path) -> None:
    bundle = ckit.write_cinema_publish_bundle(
        out_dir=tmp_path,
        title="Digital Mouse Twin Showcase",
        output_filename="digital_mouse_twin.mp4",
        duration_s=95.0,
        chapters=[
            (0.0, "Hero Orbit"),
            (32.0, "Macro Whisker & Fur Sweep"),
            (68.0, "Live MuJoCo Locomotion"),
        ],
        description_summary="Full-bleed 3D mouse digital twin rendered in Annolid.",
        key_takeaways=[
            "Real-time WebGL + MuJoCo capture at 30 FPS.",
            "EBU R128 broadcast loudnorm stereo soundtrack.",
        ],
        x_hashtags=["#Annolid", "#DigitalTwin", "#Neuroscience"],
    )
    assert bundle.youtube_description_path.is_file()
    assert bundle.x_post_path.is_file()
    assert bundle.readme_path.is_file()
    yt_text = bundle.youtube_description_path.read_text(encoding="utf-8")
    x_text = bundle.x_post_path.read_text(encoding="utf-8")
    assert "00:32 Macro Whisker & Fur Sweep" in yt_text
    assert "Digital Mouse Twin Showcase" in x_text
    assert "#Annolid #DigitalTwin #Neuroscience" in x_text
    assert "x_post.txt" in bundle.readme_path.read_text(encoding="utf-8")
