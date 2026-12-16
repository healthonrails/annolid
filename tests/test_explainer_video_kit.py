"""Regression tests for ``annolid.services.explainer_video_kit``."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from annolid.services import explainer_video_kit as kit
from annolid.services.voice_service import SpeechSynthesisResult
from annolid.utils import tts_settings


@pytest.fixture
def isolated_tts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate Annolid TTS settings & voice profiles so tests never touch ~/.annolid."""
    cfg_dir = tmp_path / ".annolid"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", cfg_dir)
    monkeypatch.setattr(tts_settings, "_SETTINGS_FILE", cfg_dir / "tts_settings.json")
    return cfg_dir


def test_resolve_voice_settings_inherits_active_pdf_speech_defaults(
    isolated_tts_env: Path,
) -> None:
    tts_settings.save_tts_settings(
        {
            "engine": "kokoro",
            "voice": "am_michael",
            "speed": 0.96,
            "lang": "en-us",
        }
    )

    resolved = kit.resolve_explainer_voice_settings()
    assert resolved["engine"] == "kokoro"
    assert resolved["voice"] == "am_michael"
    assert resolved["speed"] == pytest.approx(0.96)
    assert resolved["lang"] == "en-us"
    assert "am_michael" in kit.describe_explainer_voice(resolved)

    # Explicit override applies only to the requested field without mutating disk config.
    overridden = kit.resolve_explainer_voice_settings(speed=1.10)
    assert overridden["voice"] == "am_michael"
    assert overridden["speed"] == pytest.approx(1.10)
    assert tts_settings.load_tts_settings()["speed"] == pytest.approx(0.96)


def test_resolve_voice_settings_inherits_pocket_profile_with_prompt(
    isolated_tts_env: Path,
) -> None:
    prompt_wav = isolated_tts_env / "voice_prompts" / "professor.wav"
    prompt_wav.parent.mkdir(parents=True, exist_ok=True)
    prompt_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    tts_settings.save_tts_settings(
        {
            "engine": "pocket",
            "pocket_voice": "marius",
            "pocket_prompt_path": str(prompt_wav),
            "pocket_speed": 1.05,
        }
    )

    resolved = kit.resolve_explainer_voice_settings()
    assert resolved["engine"] == "pocket"
    assert resolved["pocket_voice"] == "marius"
    assert resolved["pocket_prompt_path"] == str(prompt_wav)
    assert resolved["pocket_speed"] == pytest.approx(1.05)


def test_normalize_tts_acronyms_preserves_regular_words() -> None:
    text = (
        "Let's map out mAP@0.5:0.95 and mAP@0.5 using IoU, AP, TP, FP, FN, "
        "PASCAL VOC, and a PR curve — score 0.86 is capable of mapping."
    )
    spoken = kit.normalize_tts_acronyms(text)
    assert "M A-P at zero point five to zero point nine five" in spoken
    assert "M A-P at zero point five" in spoken
    assert "I O U" in spoken
    assert "A-P" in spoken
    assert "T P" in spoken and "F P" in spoken and "F N" in spoken
    assert "PASCAL V O C" in spoken
    assert "P R curve" in spoken
    assert "zero point eight six" in spoken
    # Ordinary lowercase words must remain untouched.
    assert "Let's map out" in spoken
    assert "capable of mapping" in spoken

    custom = kit.normalize_tts_acronyms(
        "Use OKS and HRNet here.",
        extra_pronunciations={"HRNet": "H R Net"},
    )
    assert "O K S" in custom
    assert "H R Net" in custom


def test_synthesize_beat_narration_uses_default_voice_and_reuses_cache(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.02, "lang": "en-us"}
    )

    calls: list[tuple[str, dict[str, object]]] = []

    def fake_synthesize_text(text: str, *, settings=None, **_kwargs):
        calls.append((text, dict(settings or {})))
        sr = 24000
        t = np.linspace(0.0, 0.40, int(sr * 0.40), dtype=np.float32)
        wav = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        return SpeechSynthesisResult(
            samples=wav,
            sample_rate=sr,
            duration_s=0.40,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr(
        "annolid.services.voice_service.synthesize_text",
        fake_synthesize_text,
    )

    scenes = [
        kit.ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Intro to mAP",
            short_tab="Intro",
            beats=[
                kit.BeatSpec("b1", "Compute IoU and mAP at 0.50."),
                kit.BeatSpec("b2", "Then check TP and FP."),
            ],
        )
    ]
    out_dir = tmp_path / "video_out"
    res = kit.synthesize_beat_narration(scenes, out_dir)

    assert len(calls) == 2
    assert calls[0][1]["voice"] == "af_heart"
    assert calls[0][1]["speed"] == pytest.approx(1.02)
    assert "I O U" in calls[0][0] and "M A-P" in calls[0][0]

    # Clean technical captions stay in captions.srt.
    srt_text = res.captions_path.read_text(encoding="utf-8")
    assert "Compute IoU and mAP at 0.50." in srt_text
    assert "Then check TP and FP." in srt_text

    # Timeline carries exact per-beat timings.
    tl = json.loads(res.timeline_path.read_text(encoding="utf-8"))
    beats = tl["scenes"][0]["beats"]
    assert len(beats) == 2
    assert (
        beats[0]["start_s"]
        < beats[0]["end_s"]
        < beats[1]["start_s"]
        < beats[1]["end_s"]
    )
    assert res.master_audio_path.is_file()

    # Reuse skips TTS entirely.
    calls.clear()
    reused = kit.synthesize_beat_narration(scenes, out_dir, reuse_existing=True)
    assert calls == []
    assert reused.total_duration_s == pytest.approx(res.total_duration_s)


def test_geometry_and_beat_timing_helpers() -> None:
    iou_exact, _ = kit.compute_box_iou_xywh((0, 0, 100, 100), (0, 0, 100, 100))
    assert iou_exact == pytest.approx(1.0)
    iou_disjoint, _ = kit.compute_box_iou_xywh((0, 0, 10, 10), (50, 50, 10, 10))
    assert iou_disjoint == pytest.approx(0.0)
    iou_half, _ = kit.compute_box_iou_xywh((0, 0, 100, 100), (20, 16.6667, 100, 100))
    assert iou_half == pytest.approx(0.50, abs=0.002)

    beats = {"b1": {"local_start_s": 1.0, "duration_s": 4.0}}
    assert kit.beat_prog(0.5, beats, "b1") == 0.0
    assert kit.beat_prog(2.0, beats, "b1") == 1.0
    assert kit.beat_span(1.0, beats, "b1", 0.25, 0.75) == 0.0
    assert kit.beat_span(3.0, beats, "b1", 0.25, 0.75) == pytest.approx(0.5)
    assert kit.beat_span(4.5, beats, "b1", 0.25, 0.75) == 1.0


def test_render_explainer_video_qa_and_mp4_pipeline(
    isolated_tts_env: Path,
    tmp_path: Path,
) -> None:
    scenes = [
        kit.ExplainerSceneSpec(
            id="01_demo",
            chapter_title="Demo Scene",
            short_tab="Demo",
            lead_in_s=0.1,
            tail_pad_s=0.1,
            beats=[kit.BeatSpec("b1", "Short demo beat.")],
        )
    ]

    def draw_demo(p, t, beats) -> None:
        kit.draw_scene_header(p, "DEMO · TEST", "Reusable Studio Board")
        prog = kit.beat_prog(t, beats, "b1")
        kit.draw_hand_underline(p, 80, 400, 220, prog)

    out_dir = tmp_path / "demo_video"
    qa_res = kit.render_explainer_video(
        scenes,
        {"01_demo": draw_demo},
        out_dir,
        title="Demo Explainer",
        output_filename="demo_explainer.mp4",
        qa_only=True,
        silent=True,
    )
    assert qa_res.video_path is None
    assert len(qa_res.qa_stills) == 1 and qa_res.qa_stills[0].is_file()
    assert qa_res.thumbnail_path is not None and qa_res.thumbnail_path.is_file()
    assert qa_res.youtube_description_path.is_file()
    assert "00:00 Demo Scene" in qa_res.youtube_description_path.read_text(
        encoding="utf-8"
    )
    assert qa_res.x_post_path is not None and qa_res.x_post_path.is_file()
    x_text = qa_res.x_post_path.read_text(encoding="utf-8")
    assert "Demo Explainer" in x_text
    assert "00:00 Demo Scene" in x_text
    assert qa_res.to_dict()["x_post_path"] == str(qa_res.x_post_path)
    assert "x_post.txt" in qa_res.readme_path.read_text(encoding="utf-8")

    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        full_res = kit.render_explainer_video(
            scenes,
            {"01_demo": draw_demo},
            out_dir,
            title="Demo Explainer",
            output_filename="demo_explainer.mp4",
            qa_only=False,
            reuse_voiceover=True,
            silent=True,
            fps=10,
            preset="ultrafast",
            verify=True,
        )
        assert full_res.video_path is not None and full_res.video_path.is_file()
        assert full_res.verification is not None and full_res.verification.ok
        assert full_res.verification.width == 1920
        assert full_res.verification.height == 1080
        assert full_res.x_post_path is not None and full_res.x_post_path.is_file()


def test_write_explainer_publish_bundle_writes_x_post_and_keeps_tuple_compat(
    tmp_path: Path,
) -> None:
    timeline = {
        "total_duration_s": 185.0,
        "voice_description": "Test Voice",
        "scenes": [
            {"id": "01_intro", "start_s": 0.0, "chapter_title": "Why It Matters"},
            {"id": "02_math", "start_s": 72.0, "chapter_title": "Core Formula"},
        ],
    }
    bundle = kit.write_explainer_publish_bundle(
        out_dir=tmp_path,
        title="Precision and Recall Explained",
        timeline=timeline,
        output_filename="pr_explained.mp4",
        description_summary="Visual derivation of Precision, Recall, and F1.",
        key_takeaways=[
            "Precision slices predicted positives.",
            "Recall slices actual positives.",
        ],
        x_hashtags=["#MachineLearning", "#Annolid"],
    )
    # Backwards-compatible 2-tuple unpacking still yields (youtube_description, README).
    yt_path, readme_path = bundle
    assert yt_path == tmp_path / "youtube_description.txt"
    assert readme_path == tmp_path / "README.txt"
    assert bundle.youtube_description_path == yt_path
    assert bundle.readme_path == readme_path
    assert bundle.x_post_path == tmp_path / "x_post.txt"
    assert yt_path.is_file()
    assert bundle.x_post_path.is_file()
    assert readme_path.is_file()

    x_body = bundle.x_post_path.read_text(encoding="utf-8")
    assert "Precision and Recall Explained" in x_body
    assert "Precision slices predicted positives." in x_body
    assert "#MachineLearning #Annolid" in x_body
    assert "00:00 Why It Matters" in x_body
    assert "01:12 Core Formula" in x_body

    # Explicit x_post_text override writes custom X copy cleanly.
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    custom_bundle = kit.write_explainer_publish_bundle(
        out_dir=custom_dir,
        title="Custom Post Demo",
        timeline=timeline,
        output_filename="custom.mp4",
        x_post_text="Custom launch post for X #Annolid",
    )
    assert (
        custom_bundle.x_post_path.read_text(encoding="utf-8").strip()
        == "Custom launch post for X #Annolid"
    )


def test_draw_latex_and_matrix_render_cached_qimages() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtGui

    im1 = kit.render_latex_qimage(
        r"\frac{\partial I}{\partial x} u + I_t = 0", font_size=22
    )
    im2 = kit.render_latex_qimage(
        r"\frac{\partial I}{\partial x} u + I_t = 0", font_size=22
    )
    assert not im1.isNull()
    assert im1.width() > 20 and im1.height() > 10
    assert im1 is im2  # cached QImage hit

    canvas = QtGui.QImage(640, 240, QtGui.QImage.Format_RGB888)
    canvas.fill(QtGui.QColor("#0B1221"))
    painter = QtGui.QPainter(canvas)
    try:
        eq_rect = kit.draw_latex(
            painter, 320, 60, r"\mathbf{v} = (A^T A)^{-1} A^T \mathbf{b}", max_width=500
        )
        assert eq_rect.width() > 0 and eq_rect.width() <= 500.1
        mat_rect = kit.draw_latex_matrix(
            painter,
            320,
            165,
            [
                [(r"\sum I_x^2", "#38BDF8"), (r"\sum I_x I_y", "#38BDF8")],
                [r"\sum I_x I_y", r"\sum I_y^2"],
            ],
        )
        assert mat_rect.width() > 40 and mat_rect.height() > 30
    finally:
        painter.end()


def test_explainer_video_kit_import_stays_lean() -> None:
    code = (
        "import sys; import annolid.services.explainer_video_kit; "
        "bad = [m for m in ('qtpy', 'PySide6', 'cv2', 'torch', 'matplotlib', 'pandas', 'kokoro_onnx') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported optional modules: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
