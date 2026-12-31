"""Regression tests for TTS pronunciation normalization, language locking, and pre-flight audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from annolid.agents.neutts_catalog import detect_neutts_language
from annolid.agents.pocket_tts import _clean_text_for_tts
from annolid.domain.tutorial_video import (
    TutorialSceneSpec,
    TutorialVideoSpec,
    VoiceConfig,
)
from annolid.services.explainer_video_bookends import synthesize_bookend_outro_voice
from annolid.services.explainer_video_cli import main as explainer_cli_main
from annolid.services.explainer_video_kit import (
    BeatSpec,
    ExplainerSceneSpec,
    normalize_tts_acronyms,
    synthesize_beat_narration,
)
from annolid.services.tts_pronunciation import (
    audit_narration_pronunciation,
    detect_document_language,
    is_english_language,
    normalize_tts_text,
)
from annolid.services.tutorial_video_cli import main as tutorial_cli_main
from annolid.services.tutorial_video_service import synthesize_tutorial_voiceover
from annolid.services.voice_service import (
    NarrationScene,
    chunk_text_for_speech,
    narrate_scenes,
)


# ---------------------------------------------------------------------------
# 1. Pocket / NeuTTS shared text cleaner — em-dash word-gluing regression
# ---------------------------------------------------------------------------
def test_pocket_tts_clean_text_never_glues_em_or_en_dash_words() -> None:
    cleaned = _clean_text_for_tts(
        "Draw a polygon — all locally — in Engine — backed by ONNX."
    )
    assert "polygonall" not in cleaned
    assert "Enginebacked" not in cleaned
    assert "Draw a polygon, all locally, in Engine, backed by ONNX." == cleaned

    en_cleaned = _clean_text_for_tts("Fast editing – zero cloud uploads.")
    assert "editingzero" not in en_cleaned
    assert en_cleaned == "Fast editing, zero cloud uploads."


def test_pocket_tts_clean_text_still_repairs_pdf_linebreaks_and_keeps_hyphens() -> None:
    # Real PDF line-break hyphenation should still rejoin cleanly
    assert _clean_text_for_tts("gen-\n  eral purpose") == "general purpose"
    assert _clean_text_for_tts("gen-   eral purpose") == "general purpose"
    # Normal compound hyphen stays intact
    assert _clean_text_for_tts("full-frame real-time tracking") == (
        "full-frame real-time tracking"
    )


# ---------------------------------------------------------------------------
# 2. NeuTTS language detection — English surname & possessive protection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sentence",
    [
        "Schrödinger's equation and Poincaré's map use Bézier curves.",
        "Gödel proved incompleteness using arithmetic.",
        "A Möbius strip has only one surface and one edge.",
        "The d's and s's in the table mark standard deviations.",
        "Ampère's law links magnetic circulation to electric current.",
        "Open the dock, click Run, and watch the preview update.",
    ],
)
def test_neutts_language_detection_keeps_english_on_european_surnames(
    sentence: str,
) -> None:
    lang, _conf = detect_neutts_language(sentence, fallback_lang="en")
    assert lang == "en", f"Expected 'en' for {sentence!r}, got {lang!r}"


def test_neutts_language_detection_still_detects_non_english_languages() -> None:
    samples = {
        "zh": "你好，欢迎使用 Annolid 进行动物行为追踪与分析。",
        "ja": "こんにちは、Annolidで動画のトラッキングを実行します。",
        "ko": "안녕하세요, Annolid로 동물 행동 영상을 분석합니다.",
        "fr": "Bonjour, nous utilisons Annolid pour analyser les vidéos avec précision.",
        "de": "Hallo, wir nutzen Annolid für die Analyse und Verfolgung von Bewegungen.",
        "es": "¡Hola! Esta herramienta permite analizar los vídeos con mucha precisión.",
        "it": "Ciao, questa applicazione permette di analizzare i video con precisione.",
        "pt": "Olá, esta ferramenta permite analisar os vídeos com precisão e facilidade.",
    }
    for expected, text in samples.items():
        lang, conf = detect_neutts_language(text, fallback_lang="en")
        assert lang == expected, f"Expected {expected!r} for {text!r}, got {lang!r}"
        assert conf >= 0.55


# ---------------------------------------------------------------------------
# 3. Shared language-aware TTS pronunciation normalization
# ---------------------------------------------------------------------------
def test_normalize_tts_text_english_acronyms_symbols_units_and_names() -> None:
    src = (
        "Press ⌘/Ctrl+Enter to export fish.mp4 at 1920×1080 (16:9, 30 fps) "
        "with ONNX, FFmpeg, and H.264 — 3.16× faster and 1.39 GB smaller in v1.6.10."
    )
    out = normalize_tts_text(src, lang="en-us")
    assert "Command or Control Enter" in out
    assert "fish dot M P four" in out
    assert "1920 by 1080" in out
    assert "16 by 9" in out
    assert "30 frames per second" in out
    assert "onyx" in out
    assert "F F mpeg" in out
    assert "H two sixty four" in out
    assert "three point one six times" in out
    assert "one point three nine gigabytes" in out
    assert "version 1 point 6 point 10" in out
    assert "—" not in out
    assert (
        normalize_tts_text("Resize with the [ / ] bracket keys.", lang="en")
        == "Resize with the left and right bracket keys."
    )

    math_src = (
        "Euler, Cauchy, Poincaré, Schrödinger, Bayes, and L'Hôpital studied "
        "α → β where x² ≤ ±5 at 37 °C and 50 μm (Before / After)."
    )
    math_out = normalize_tts_text(math_src, lang="en")
    for expected in (
        "Oiler",
        "Koh-shee",
        "Pwan-kah-ray",
        "Shroh-ding-er",
        "Bayz",
        "Loh-pee-tahl",
        "alpha to beta",
        "x squared less than or equal to plus or minus 5",
        "37 degrees Celsius",
        "50 micrometers",
        "Before and After",
    ):
        assert expected in math_out, f"Missing {expected!r} in {math_out!r}"


def test_normalize_tts_text_protects_non_english_scripts() -> None:
    zh = "我们测试了 98.5% 的样本 — 欧拉和 Schrödinger 公式在 v1.6 中运行。"
    zh_out = normalize_tts_text(
        zh,
        lang="zh",
        extra_pronunciations={"Schrödinger": "薛定谔"},
    )
    assert "percent" not in zh_out
    assert "point" not in zh_out
    assert "version" not in zh_out
    assert "Shroh-ding-er" not in zh_out
    assert "薛定谔" in zh_out
    assert "—" not in zh_out

    fr = "La méthode de Poincaré atteint 95.2% — sans erreur."
    fr_out = normalize_tts_text(fr, lang="fr")
    assert "Pwan-kah-ray" not in fr_out
    assert "percent" not in fr_out
    assert "point" not in fr_out
    assert "Poincaré" in fr_out
    assert "—" not in fr_out


def test_normalize_tts_text_respects_extra_pronunciations_longest_first() -> None:
    out = normalize_tts_text(
        "FastNet2 exports ONNX models via Annolid v2.0.",
        lang="en",
        extra_pronunciations={
            "FastNet2": "Fast Net Two",
            "FastNet": "Wrong Shorter Match",
            "ONNX": "custom-on-ix",
        },
    )
    assert "Fast Net Two" in out
    assert "Wrong Shorter Match" not in out
    assert "custom-on-ix" in out
    assert "version 2 point 0" in out


def test_is_english_language_variants() -> None:
    assert is_english_language(None)
    assert is_english_language("")
    assert is_english_language("auto")
    assert is_english_language("en")
    assert is_english_language("en-us")
    assert is_english_language("en_GB")
    assert not is_english_language("zh")
    assert not is_english_language("fr-FR")
    assert not is_english_language("ja")


def test_audit_narration_pronunciation_flags_hazards_and_language_drift() -> None:
    report = audit_narration_pronunciation(
        [
            {
                "id": "s1",
                "caption": "Visit https://example.com and run --use-fast with my_var_name.",
            },
            {
                "id": "s2",
                "caption": "Compute $\\frac{1}{2}$ using XYZQ scores.",
            },
            {
                "id": "s3",
                "caption": "Bonjour, nous utilisons Annolid pour analyser les vidéos avec précision.",
            },
            {
                "id": "s4",
                "caption": "Clean English narration with ONNX and 30 fps works smoothly.",
            },
        ]
    )
    assert report["document_lang"] == "en"
    assert report["items_count"] == 4
    by_id = {it["id"]: it for it in report["items"]}

    s1_warns = " ".join(by_id["s1"]["warnings"])
    assert "URL" in s1_warns
    assert "--flag" in s1_warns
    assert "snake_case" in s1_warns

    s2_warns = " ".join(by_id["s2"]["warnings"])
    assert "LaTeX" in s2_warns
    assert "XYZQ" in s2_warns

    s3_warns = " ".join(by_id["s3"]["warnings"])
    assert "differs from document language" in s3_warns

    assert by_id["s4"]["warnings"] == []
    assert "onyx" in by_id["s4"]["spoken"]
    assert "30 frames per second" in by_id["s4"]["spoken"]


def test_normalize_tts_acronyms_backwards_compatible_with_lang_kwarg() -> None:
    en_out = normalize_tts_acronyms("mAP@0.5:0.95 with IoU 0.86", lang="en")
    assert "M A-P at zero point five to zero point nine five" in en_out
    assert "I O U" in en_out
    assert "zero point eight six" in en_out

    zh_out = normalize_tts_acronyms("精确度达到 0.86", lang="zh")
    assert "point" not in zh_out
    assert "0.86" in zh_out


# ---------------------------------------------------------------------------
# 4. Speech chunking — abbreviations & CJK punctuation
# ---------------------------------------------------------------------------
def test_chunk_text_for_speech_protects_abbreviations_and_splits_cjk() -> None:
    abbreviated = (
        "Dr. Euler compared FP16 vs. FP32 in Fig. 3, e.g. faster inference. "
        "Next we measure accuracy."
    )
    chunks = chunk_text_for_speech(abbreviated, max_chunk_chars=80)
    # Must NOT split right after "Dr.", "vs.", "Fig.", or "e.g."
    assert len(chunks) == 2
    assert chunks[0].startswith("Dr. Euler compared FP16 vs. FP32")
    assert "Fig. 3, e.g. faster inference." in chunks[0]
    assert chunks[1] == "Next we measure accuracy."

    zh_long = (
        "第一句话介绍如何使用 Annolid 进行视频标注。"
        + "第二句话演示实时跟踪和导出功能。" * 4
    )
    zh_chunks = chunk_text_for_speech(zh_long, max_chunk_chars=45)
    assert len(zh_chunks) >= 2
    assert all(len(c) <= 45 for c in zh_chunks)
    assert zh_chunks[0].endswith("。")


# ---------------------------------------------------------------------------
# 5. Document-level language locking & clean caption vs TTS separation
# ---------------------------------------------------------------------------
def test_narrate_scenes_locks_document_language_and_separates_caption_from_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_synthesize_tts(chunk: str, settings: dict[str, Any]):
        captured_calls.append((chunk, dict(settings)))
        return np.ones(4800, dtype=np.float32) * 0.1, 24000

    monkeypatch.setattr(
        "annolid.agents.tts_router.synthesize_tts", _fake_synthesize_tts
    )

    result = narrate_scenes(
        [
            NarrationScene(
                id="s1",
                text="Open Annolid and run ONNX at 30 fps.",
                caption="Open Annolid and run ONNX at 30 fps.",
            ),
            NarrationScene(
                id="s2",
                text="Schrödinger and Poincaré inspired this curve.",
                caption="Schrödinger and Poincaré inspired this curve.",
            ),
        ],
        tmp_path / "vo",
        settings={
            "engine": "neutts",
            "neutts_speaker": "jo",
            "neutts_auto_detect_language": True,
        },
        normalize_pronunciations=True,
        lock_document_language=True,
    )

    assert len(captured_calls) == 2
    # Both calls locked to "en" with per-chunk auto-detect disabled
    for _chunk, used in captured_calls:
        assert used["lang"] == "en"
        assert used["neutts_auto_detect_language"] is False

    # Spoken TTS got normalized pronunciation
    assert "onyx" in captured_calls[0][0]
    assert "30 frames per second" in captured_calls[0][0]
    assert "Shroh-ding-er" in captured_calls[1][0]

    # captions.srt and manifest.text stay clean & human-readable
    srt_text = (tmp_path / "vo" / "captions.srt").read_text(encoding="utf-8")
    assert "ONNX at 30 fps." in srt_text
    assert "Schrödinger and Poincaré" in srt_text
    assert "onyx" not in srt_text
    assert "Shroh-ding-er" not in srt_text

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["clips"][0]["text"] == "Open Annolid and run ONNX at 30 fps."
    assert "onyx" in manifest["clips"][0]["spoken_text"]


def test_synthesize_beat_narration_locks_doc_language_and_records_neutts_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_settings: list[dict[str, Any]] = []
    captured_texts: list[str] = []

    def _fake_synthesize_text(text: str, *, settings: dict[str, Any], **_kw: Any):
        captured_texts.append(text)
        captured_settings.append(dict(settings))

        class _Res:
            samples = np.ones(4800, dtype=np.float32) * 0.1
            sample_rate = 24000

        return _Res()

    monkeypatch.setattr(
        "annolid.services.voice_service.synthesize_text", _fake_synthesize_text
    )

    scenes = [
        ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Intro",
            short_tab="Intro",
            beats=(
                BeatSpec("b1", "Euler and Schrödinger shaped wave mechanics."),
                BeatSpec("b2", "We measure ONNX speed at 30 fps."),
            ),
        )
    ]
    res = synthesize_beat_narration(
        scenes,
        tmp_path,
        settings={
            "engine": "neutts",
            "neutts_speaker": "dave",
            "neutts_speed": 1.05,
            "neutts_auto_detect_language": True,
        },
        add_chimes=False,
    )

    assert len(captured_settings) == 2
    for st in captured_settings:
        assert st["lang"] == "en"
        assert st["neutts_auto_detect_language"] is False

    assert "Oiler" in captured_texts[0]
    assert "Shroh-ding-er" in captured_texts[0]
    assert "onyx" in captured_texts[1]

    # Timeline records NeuTTS speaker & speed accurately, while SRT stays clean
    assert res.timeline["engine"] == "neutts"
    assert res.timeline["voice"] == "dave"
    assert res.timeline["speed"] == pytest.approx(1.05)
    srt_text = res.captions_path.read_text(encoding="utf-8")
    assert "Euler and Schrödinger" in srt_text
    assert "ONNX speed at 30 fps" in srt_text
    assert "Oiler" not in srt_text


def test_tutorial_video_voiceover_separates_clean_captions_from_normalized_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils import tts_settings

    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", fake_home / ".annolid")
    monkeypatch.setattr(
        tts_settings, "_SETTINGS_FILE", fake_home / ".annolid" / "tts_settings.json"
    )

    captured_chunks: list[str] = []

    def _fake_synthesize_tts(chunk: str, settings: dict[str, Any]):
        captured_chunks.append(chunk)
        return np.ones(4800, dtype=np.float32) * 0.1, 24000

    monkeypatch.setattr(
        "annolid.agents.tts_router.synthesize_tts", _fake_synthesize_tts
    )

    spec = TutorialVideoSpec.from_dict(
        {
            "title": "Demo",
            "extra_pronunciations": {"FastNet2": "Fast Net Two"},
            "voice": {
                "engine": "neutts",
                "voice": "jo",
                "add_chimes": False,
            },
            "scenes": [
                {
                    "id": "01_open",
                    "layout": "full_media",
                    "title": "Open",
                    "narration": "Run FastNet2 with ONNX — export fish.mp4 at 30 fps.",
                },
                {
                    "id": "02_custom",
                    "layout": "full_media",
                    "title": "Custom Override",
                    "narration": "Press ⌘/Ctrl+Enter to run.",
                    "tts": "Hit Command or Control Enter right away.",
                },
            ],
        }
    )
    assert spec.voice.extra_pronunciations == {"FastNet2": "Fast Net Two"}

    vo = synthesize_tutorial_voiceover(spec, tmp_path)
    assert len(captured_chunks) == 2
    assert "Fast Net Two" in captured_chunks[0]
    assert "onyx" in captured_chunks[0]
    assert "fish dot M P four" in captured_chunks[0]
    assert "30 frames per second" in captured_chunks[0]
    assert captured_chunks[1] == "Hit Command or Control Enter right away."

    assert vo.srt_path is not None
    srt = vo.srt_path.read_text(encoding="utf-8")
    assert "Run FastNet2 with ONNX — export fish.mp4 at 30 fps." in srt
    assert "Press ⌘/Ctrl+Enter to run." in srt
    assert "onyx" not in srt


def test_bookend_outro_voice_invalidates_cache_on_neutts_changes_and_protects_default_lang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_synthesize_text(text: str, *, settings: dict[str, Any], **_kw: Any):
        calls.append((text, dict(settings)))

        class _Res:
            samples = np.ones(4800, dtype=np.float32) * 0.1
            sample_rate = 24000

        return _Res()

    monkeypatch.setattr(
        "annolid.services.voice_service.synthesize_text", _fake_synthesize_text
    )

    base = {"engine": "neutts", "neutts_speaker": "jo", "neutts_speed": 1.0}
    # 1. First synthesis with default English outro even if video lang="zh"
    wav1, dur1 = synthesize_bookend_outro_voice(
        tmp_path, settings=base, lang="zh", reuse_existing=True
    )
    assert wav1 is not None and dur1 > 0.0
    assert len(calls) == 1
    assert calls[0][1]["lang"] == "en"

    # 2. Same voice settings -> cache hit (no new synthesis)
    wav2, _ = synthesize_bookend_outro_voice(
        tmp_path, settings=base, lang="zh", reuse_existing=True
    )
    assert wav2 == wav1
    assert len(calls) == 1

    # 3. Switching NeuTTS speaker must invalidate cache
    changed = {"engine": "neutts", "neutts_speaker": "dave", "neutts_speed": 1.0}
    synthesize_bookend_outro_voice(
        tmp_path, settings=changed, lang="zh", reuse_existing=True
    )
    assert len(calls) == 2

    # 4. Custom outro text gets pronunciation normalization
    synthesize_bookend_outro_voice(
        tmp_path,
        text="Export ONNX at 30 fps with Annolid!",
        settings=changed,
        reuse_existing=False,
    )
    assert len(calls) == 3
    assert "onyx" in calls[2][0]
    assert "30 frames per second" in calls[2][0]


# ---------------------------------------------------------------------------
# 6. CLI --check-tts integration (tutorial-video & explainer-video)
# ---------------------------------------------------------------------------
def test_tutorial_video_cli_validate_check_tts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "storyboard.json"
    spec = TutorialVideoSpec(
        title="Test Tutorial",
        voice=VoiceConfig(extra_pronunciations={"FastNet2": "Fast Net Two"}),
        scenes=[
            TutorialSceneSpec(
                id="01_intro",
                layout="hero_intro",
                title="Intro",
                narration="Use FastNet2 with ONNX at 30 fps.",
            )
        ],
    )
    spec_path.write_text(
        json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rc = tutorial_cli_main(
        [
            "validate",
            "--spec",
            str(spec_path),
            "--no-check-assets",
            "--check-tts",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "tts_audit" in payload
    assert payload["tts_audit"]["document_lang"] == "en"
    assert payload["tts_audit"]["warning_count"] == 0
    assert "Fast Net Two" in payload["tts_audit"]["items"][0]["spoken"]
    assert "onyx" in payload["tts_audit"]["items"][0]["spoken"]

    rc_text = tutorial_cli_main(
        ["validate", "--spec", str(spec_path), "--no-check-assets", "--check-tts"]
    )
    assert rc_text == 0
    human_out = capsys.readouterr().out
    assert "TTS Audit:" in human_out
    assert "Fast Net Two" in human_out


def test_explainer_video_cli_validate_check_tts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "explainer.json"
    rc_scaf = explainer_cli_main(
        [
            "scaffold",
            "--preset",
            "concept_starter",
            "--topic",
            "Fourier Intuition",
            "--out",
            str(spec_path),
        ]
    )
    assert rc_scaf == 0
    capsys.readouterr()

    rc_val = explainer_cli_main(
        ["validate", "--spec", str(spec_path), "--check-tts", "--json"]
    )
    assert rc_val == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "tts_audit" in payload
    assert payload["tts_audit"]["document_lang"] == "en"
    assert payload["tts_audit"]["items_count"] >= 1


def test_detect_document_language_combined_english_with_surnames() -> None:
    lang, conf = detect_document_language(
        [
            "In this chapter we examine Schrödinger's wave equation.",
            "Poincaré and Euler laid the geometric foundations.",
            "Press Command Enter to render the animation.",
        ]
    )
    assert lang == "en"
    assert conf >= 0.55


@pytest.mark.parametrize(
    ("sample", "expected_lang"),
    [
        ("Größe, Lösung und Übersicht in Mode.", "de"),
        ("Änderungen in diesem Schritt.", "de"),
        ("On utilise le mode rapide.", "fr"),
        ("Écoutez le son en mode clair.", "fr"),
        ("In questo caso funziona.", "it"),
    ],
)
def test_neutts_language_detection_preserves_german_french_and_italian(
    sample: str, expected_lang: str
) -> None:
    lang, conf = detect_neutts_language(sample, fallback_lang="en")
    assert lang == expected_lang
    assert conf >= 0.55


def test_normalize_tts_text_edge_cases_shortcuts_colons_and_extra_protection() -> None:
    assert "Command S" in normalize_tts_text("Press ⌘+S to save.")
    assert "by" not in normalize_tts_text("Step 1: 1 second pause.")
    assert "by" not in normalize_tts_text("Scene 4: 3 steps remain.")
    assert "16 by 9" in normalize_tts_text("Render in 16:9 widescreen.")
    assert (
        normalize_tts_text(
            "Run ONNX locally with foo.",
            extra_pronunciations={"ONNX": "ONNX Runtime", "foo": r"bar\1baz"},
        )
        == r"Run ONNX Runtime locally with bar\1baz."
    )


def test_bookend_outro_voice_preserves_saved_british_english_lang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_settings: list[dict[str, Any]] = []

    def _fake_synthesize_text(text: str, *, settings: dict[str, Any], **_kw: Any):
        _ = text
        captured_settings.append(dict(settings))

        class _Res:
            samples = np.ones(2400, dtype=np.float32) * 0.1
            sample_rate = 24000

        return _Res()

    monkeypatch.setattr(
        "annolid.services.voice_service.synthesize_text", _fake_synthesize_text
    )
    synthesize_bookend_outro_voice(
        tmp_path,
        settings={"engine": "kokoro", "voice": "bf_emma", "lang": "en-gb"},
        reuse_existing=False,
    )
    assert len(captured_settings) == 1
    assert captured_settings[0]["lang"] == "en-gb"
