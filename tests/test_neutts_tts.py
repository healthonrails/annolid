from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType
import zipfile

import numpy as np
import pytest

from annolid.agents import neutts_tts, tts_router
from annolid.services import voice_cli, voice_service
from annolid.utils import tts_settings


def _isolate_tts_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings_dir = tmp_path / ".annolid"
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", settings_dir)
    monkeypatch.setattr(
        tts_settings, "_SETTINGS_FILE", settings_dir / "tts_settings.json"
    )
    return settings_dir


def test_neutts_model_family_classification() -> None:
    assert neutts_tts.classify_model_family("neutts-mini") == "mini"
    assert neutts_tts.classify_model_family("neuphonic/neutts-mini-1") == "mini"
    assert neutts_tts.classify_model_family("") == "mini"
    assert neutts_tts.classify_model_family("neutts-2e") == "2e"
    assert neutts_tts.classify_model_family("neuphonic/neutts-2e-q8-gguf") == "2e"
    assert (
        neutts_tts.classify_model_family("neuphonic/neutts-air-q4-gguf") == "backbone"
    )
    assert (
        neutts_tts.classify_model_family("neuphonic/neutts-nano-q8-gguf") == "backbone"
    )


def test_neutts_mini_builtin_cloning_sidecar_and_mtv_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    neutts_tts.clear_caches()

    init_calls: list[dict] = []
    add_voice_calls: list[dict] = []
    infer_calls: list[dict] = []

    class _FakeNeuTTSMini:
        sample_rate = 24000

        def __init__(self, telemetry: bool = True) -> None:
            init_calls.append({"telemetry": telemetry})

        def add_voice(
            self,
            name: str,
            audio_path: str,
            transcript: str,
            save_as: str | None = None,
            language: str | None = None,
        ) -> None:
            add_voice_calls.append(
                {
                    "name": name,
                    "audio_path": audio_path,
                    "transcript": transcript,
                    "save_as": save_as,
                    "language": language,
                }
            )
            if save_as:
                Path(save_as).write_bytes(b"MTV1-CACHED")

        def infer(
            self,
            text: str,
            speaker: str | None = None,
            language: str | None = None,
        ) -> np.ndarray:
            infer_calls.append({"text": text, "speaker": speaker, "language": language})
            return np.full(1200, 0.2, dtype=np.float32)

    fake_mod = ModuleType("neutts")
    fake_mod.NeuTTSMini = _FakeNeuTTSMini  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neutts", fake_mod)

    # 1. Built-in voice synthesis with hyphenated PDF text cleanup and telemetry=False
    res = neutts_tts.text_to_speech(
        "Behav-\nioral tracking in Annolid.",
        model="neutts-mini",
        speaker="arthur",
        lang="en-gb",
    )
    assert res is not None
    samples, sr = res
    assert sr == 24000
    assert samples.shape == (1200,)
    assert init_calls == [{"telemetry": False}]
    assert infer_calls[-1] == {
        "text": "Behavioral tracking in Annolid.",
        "speaker": "arthur",
        "language": "en",
    }

    # 2. Voice cloning from WAV + auto-discovered sidecar .txt caches a .mtv file
    ref_wav = tmp_path / "narrator.wav"
    ref_wav.write_bytes(b"RIFF0000WAVE")
    (tmp_path / "narrator.txt").write_text("Hello from the lab.", encoding="utf-8")

    res_clone = neutts_tts.text_to_speech(
        "Second sentence.",
        model="neutts-mini",
        ref_audio_path=str(ref_wav),
        lang="en-us",
    )
    assert res_clone is not None
    assert len(add_voice_calls) == 1
    assert add_voice_calls[0]["transcript"] == "Hello from the lab."
    saved_mtv = Path(str(add_voice_calls[0]["save_as"]))
    assert saved_mtv.is_file()
    assert infer_calls[-1]["speaker"] == add_voice_calls[0]["name"]

    # 3. Reusing the same reference hits the in-memory voice cache (no re-encode)
    assert (
        neutts_tts.text_to_speech(
            "Third sentence.",
            model="neutts-mini",
            ref_audio_path=str(ref_wav),
            lang="en-us",
        )
        is not None
    )
    assert len(add_voice_calls) == 1

    # 4. Clearing memory cache reloads the persisted .mtv instead of re-encoding WAV
    neutts_tts.clear_caches()
    assert (
        neutts_tts.text_to_speech(
            "Fourth sentence.",
            model="neutts-mini",
            ref_audio_path=str(ref_wav),
            lang="en-us",
        )
        is not None
    )
    assert len(add_voice_calls) == 2
    assert add_voice_calls[-1]["audio_path"] == str(saved_mtv)
    assert add_voice_calls[-1]["save_as"] is None

    neutts_tts.clear_caches()


def test_neutts_2e_and_backbone_models_with_safe_pt_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    neutts_tts.clear_caches()

    e2_calls: list[dict] = []
    backbone_init: list[dict] = []
    backbone_infer: list[tuple] = []
    encoded_paths: list[str] = []

    class _FakeNeuTTS2E:
        sample_rate = 24000

        def __init__(self, backbone_repo: str = "neuphonic/neutts-2e-q8-gguf") -> None:
            self.backbone_repo = backbone_repo

        def infer(
            self, text: str, speaker: str = "emily", emotion: str = "neutral"
        ) -> np.ndarray:
            e2_calls.append({"text": text, "speaker": speaker, "emotion": emotion})
            return np.full(800, 0.15, dtype=np.float32)

    class _FakeNeuTTS:
        sample_rate = 24000

        def __init__(
            self,
            backbone_repo: str,
            backbone_device: str,
            codec_repo: str,
            codec_device: str,
        ) -> None:
            backbone_init.append(
                {
                    "backbone_repo": backbone_repo,
                    "backbone_device": backbone_device,
                    "codec_repo": codec_repo,
                    "codec_device": codec_device,
                }
            )

        def encode_reference(self, path: str) -> list[int]:
            encoded_paths.append(path)
            return [11, 22, 33]

        def infer(self, text: str, ref_codes: object, ref_text: str) -> np.ndarray:
            backbone_infer.append((text, ref_codes, ref_text))
            return np.full(960, 0.25, dtype=np.float32)

    fake_mod = ModuleType("neutts")
    fake_mod.NeuTTS2E = _FakeNeuTTS2E  # type: ignore[attr-defined]
    fake_mod.NeuTTS = _FakeNeuTTS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neutts", fake_mod)

    # Expressive 2E path
    res_2e = neutts_tts.text_to_speech(
        "Tracking finished!",
        model="neutts-2e",
        speaker="paul",
        emotion="happy",
    )
    assert res_2e is not None
    assert e2_calls == [
        {"text": "Tracking finished!", "speaker": "paul", "emotion": "happy"}
    ]

    # Backbone path requires ref audio + transcript
    assert (
        neutts_tts.text_to_speech(
            "Missing reference.",
            model="neuphonic/neutts-air-q4-gguf",
            device="cpu",
        )
        is None
    )

    ref_wav = tmp_path / "dave.wav"
    ref_wav.write_bytes(b"RIFF0000WAVE")
    res_air = neutts_tts.text_to_speech(
        "Air synthesis.",
        model="neuphonic/neutts-air-q4-gguf",
        ref_audio_path=str(ref_wav),
        ref_text="My name is Dave.",
        codec_repo="neuphonic/distill-neucodec",
        device="cpu",
    )
    assert res_air is not None
    assert backbone_init == [
        {
            "backbone_repo": "neuphonic/neutts-air-q4-gguf",
            "backbone_device": "cpu",
            "codec_repo": "neuphonic/distill-neucodec",
            "codec_device": "cpu",
        }
    ]
    assert len(encoded_paths) == 1
    assert backbone_infer[-1] == ("Air synthesis.", [11, 22, 33], "My name is Dave.")

    # Pre-encoded .pt uses safe_torch_load instead of encode_reference
    ref_pt = tmp_path / "dave.pt"
    ref_pt.write_bytes(b"dummy-pt")
    safe_load_calls: list[Path] = []
    monkeypatch.setattr(
        "annolid.utils.safe_torch_load.safe_torch_load",
        lambda path, map_location=None: safe_load_calls.append(Path(path)) or [99, 100],
    )
    res_pt = neutts_tts.text_to_speech(
        "Pre-encoded synthesis.",
        model="neuphonic/neutts-air-q4-gguf",
        ref_audio_path=str(ref_pt),
        ref_text="My name is Dave.",
        codec_repo="neuphonic/distill-neucodec",
        device="cpu",
    )
    assert res_pt is not None
    assert safe_load_calls == [ref_pt.resolve()]
    assert backbone_infer[-1] == (
        "Pre-encoded synthesis.",
        [99, 100],
        "My name is Dave.",
    )

    neutts_tts.clear_caches()


def test_tts_router_auto_and_explicit_neutts_and_portable_mtv_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)

    seen_calls: list[dict] = []

    def _fake_neutts(text: str, **kwargs) -> tuple[np.ndarray, int]:
        seen_calls.append({"text": text, **kwargs})
        return np.full(2400, 0.2, dtype=np.float32), 24000

    monkeypatch.setattr("annolid.agents.neutts_tts.text_to_speech", _fake_neutts)
    monkeypatch.setattr(tts_router, "_synthesize_kokoro", lambda *_a, **_kw: None)
    monkeypatch.setattr(tts_router, "_synthesize_pocket", lambda *_a, **_kw: None)

    out = tts_router.synthesize_tts(
        "Hello NeuTTS",
        {
            "engine": "auto",
            "neutts_model": "neutts-mini",
            "neutts_speaker": "arthur",
            "neutts_speed": 1.0,
            "lang": "en-us",
        },
    )
    assert out is not None
    assert out[1] == 24000
    assert seen_calls[-1]["speaker"] == "arthur"

    # Portable .zip export/import supports .mtv NeuTTS reference voices cleanly
    src_mtv = tmp_path / "machine_a" / "lab_voice.mtv"
    src_mtv.parent.mkdir(parents=True, exist_ok=True)
    src_mtv.write_bytes(b"MTV1-DATA")

    tts_settings.save_voice_profile(
        "NeuTTS Lab",
        {
            "engine": "neutts",
            "neutts_model": "neutts-mini",
            "neutts_ref_audio_path": str(src_mtv),
            "neutts_ref_text": "Lab voice transcript.",
            "neutts_speed": 1.05,
        },
    )
    bundle = tmp_path / "neutts_lab.zip"
    tts_settings.export_voice_profile_bundle("NeuTTS Lab", bundle)
    with zipfile.ZipFile(bundle, "r") as zf:
        meta = json.loads(zf.read("voice_profile.json").decode("utf-8"))
        assert meta["settings"]["neutts_ref_audio_path"].startswith("prompts/")
        assert str(tmp_path) not in json.dumps(meta)

    fresh_home = tmp_path / "machine_b"
    _isolate_tts_store(fresh_home, monkeypatch)
    imported = tts_settings.import_voice_profile_bundle(bundle, activate=True)
    extracted = Path(imported["settings"]["neutts_ref_audio_path"])
    assert extracted.is_file()
    assert extracted.suffix == ".mtv"
    assert fresh_home in extracted.parents

    # Voice service & CLI integration
    resolved = voice_service.resolve_voice_settings(
        engine="neutts",
        voice="emily",
        speed=1.1,
    )
    assert resolved["engine"] == "neutts"
    assert resolved["neutts_speaker"] == "emily"
    assert resolved["neutts_ref_audio_path"] == ""
    assert resolved["neutts_speed"] == pytest.approx(1.1)

    engines = voice_service.list_available_engines()
    assert "neutts" in engines
    assert "chatterbox" not in engines

    cmd = voice_service.build_voice_cli_command(resolved)
    assert "--engine neutts" in cmd
    assert "--voice emily" in cmd

    parser = voice_cli.build_parser()
    parsed = parser.parse_args(
        ["speak", "hello", "--engine", "neutts", "--voice", "arthur"]
    )
    assert parsed.engine == "neutts"
    assert parsed.voice == "arthur"


def test_tts_controls_neutts_page_roundtrip_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    monkeypatch.setenv("ANNOLID_DISABLE_AUDIO", "1")
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    from annolid.gui.widgets.tts_controls import TtsControlsWidget

    widget = TtsControlsWidget()
    try:
        widget.apply_settings(
            {
                "engine": "neutts",
                "neutts_model": "neutts-2e",
                "neutts_speaker": "sophie",
                "neutts_emotion": "surprised",
                "neutts_ref_audio_path": str(tmp_path / "sample.mtv"),
                "neutts_ref_text": "Sample text",
                "neutts_codec_repo": "neuphonic/distill-neucodec",
                "neutts_device": "cpu",
                "neutts_speed": 1.25,
            },
            persist=True,
        )
        assert widget.pages.currentWidget() is widget.page_neutts
        cur = widget.current_settings()
        assert cur["engine"] == "neutts"
        assert cur["neutts_model"] == "neutts-2e"
        assert cur["neutts_speaker"] == "sophie"
        assert cur["neutts_emotion"] == "surprised"
        assert cur["neutts_ref_text"] == "Sample text"
        assert cur["neutts_codec_repo"] == "neuphonic/distill-neucodec"
        assert cur["neutts_device"] == "cpu"
        assert cur["neutts_speed"] == pytest.approx(1.25)

        widget._reset_defaults_for_engine()
        reset_cur = widget.current_settings()
        assert reset_cur["neutts_model"] == neutts_tts.DEFAULT_MODEL
        assert reset_cur["neutts_speaker"] == ""
        assert reset_cur["neutts_emotion"] == neutts_tts.DEFAULT_EMOTION
        assert reset_cur["neutts_ref_audio_path"] == ""
        assert reset_cur["neutts_ref_text"] == ""
        assert reset_cur["neutts_speed"] == pytest.approx(1.0)
        assert reset_cur["neutts_auto_detect_language"] is True
        # Switching model updates the selectable voice dropdown dynamically
        assert (
            widget.neutts_speaker_combo.count()
            >= len(neutts_tts.MINI_VOICE_CATALOG) + 1
        )
        widget.neutts_model_combo.setCurrentText("neutts-2e")
        assert widget.neutts_emotion_combo.isEnabled() is True
        assert widget.neutts_codec_combo.isEnabled() is False
        assert widget.neutts_speaker_combo.findData("emily") >= 0
    finally:
        widget.shutdown_workers(timeout_ms=500)
        widget.close()
        widget.deleteLater()


def test_neutts_language_detection_all_nine_languages_and_speaker_matching() -> None:
    samples = {
        "en": "Hello, welcome to Annolid for behavioral tracking and video analysis.",
        "fr": "Bonjour, nous utilisons Annolid pour analyser les comportements dans cette vidéo.",
        "de": "Hallo, wir nutzen Annolid für die Analyse und Verfolgung von Bewegungen.",
        "es": "¡Hola! Esta herramienta permite analizar los vídeos con mucha precisión.",
        "it": "Ciao, questo strumento permette di analizzare tutti gli esperimenti nella sala.",
        "pt": "Olá, não podemos esquecer que você pode analisar os vídeos com precisão.",
        "ja": "こんにちは、アノリッドで行動解析を行います。",
        "ko": "안녕하세요, 아놀리드로 행동 추적 분석을 시작합니다.",
        "zh": "你好，欢迎使用 Annolid 进行动物行为追踪与分析。",
    }
    for expected_lang, text in samples.items():
        detected, conf = neutts_tts.detect_neutts_language(text, fallback_lang="en")
        assert detected == expected_lang, (
            f"Expected {expected_lang} for {text!r}, got {detected}"
        )
        assert conf >= 0.55

    # Ambiguous/short strings safely keep the configured fallback language
    fallback_lang, conf = neutts_tts.detect_neutts_language(
        "OK 123", fallback_lang="fr"
    )
    assert fallback_lang == "fr"
    assert conf == 0.0

    # Auto-detect selects matching native voice even when a different-language built-in speaker was set
    lang, spk, was_detected = neutts_tts.resolve_neutts_language_and_speaker(
        samples["ja"],
        model="neutts-mini",
        lang="en-us",
        speaker="arthur",
        auto_detect_language=True,
    )
    assert lang == "ja"
    assert spk == "haruka"
    assert was_detected is True

    # Explicit custom cloned voice is NOT overridden by auto-detected stock voice
    lang_clone, spk_clone, _ = neutts_tts.resolve_neutts_language_and_speaker(
        samples["fr"],
        model="neutts-mini",
        lang="en-us",
        speaker="arthur",
        auto_detect_language=True,
        has_custom_ref=True,
    )
    assert lang_clone == "fr"
    assert spk_clone == "arthur"

    # Disabling auto-detect strictly honors the configured language & speaker
    lang_fixed, spk_fixed, detected_flag = (
        neutts_tts.resolve_neutts_language_and_speaker(
            samples["fr"],
            model="neutts-mini",
            lang="en-us",
            speaker="nora",
            auto_detect_language=False,
        )
    )
    assert lang_fixed == "en"
    assert spk_fixed == "nora"
    assert detected_flag is False


def test_neutts_auto_install_capability_and_explicit_router_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.infrastructure.capabilities import CAPABILITIES, check_capability

    assert "neutts" in CAPABILITIES
    assert "neutts_gguf" in CAPABILITIES
    assert neutts_tts.required_capability_for_model("neutts-mini") == "neutts"
    assert (
        neutts_tts.required_capability_for_model("neuphonic/neutts-air-q4-gguf")
        == "neutts_gguf"
    )
    assert check_capability("neutts", find_spec=lambda _n: None).available is False
    assert check_capability("neutts", find_spec=lambda _n: object()).available is True

    _isolate_tts_store(tmp_path, monkeypatch)
    neutts_tts.clear_caches()

    install_calls: list[tuple[str, bool]] = []
    installed_state = {"ready": False}

    class _FakeAutoInstalledMini:
        sample_rate = 24000

        def __init__(self, telemetry: bool = True) -> None:
            self.telemetry = telemetry

        def infer(
            self, text: str, speaker: str | None = None, language: str | None = None
        ) -> np.ndarray:
            return np.full(600, 0.1, dtype=np.float32)

    def _fake_ensure_cap(name: str, *, reason: str = "", auto_install: bool = True):
        install_calls.append((name, auto_install))
        installed_state["ready"] = True
        fake_mod = ModuleType("neutts")
        fake_mod.NeuTTSMini = _FakeAutoInstalledMini  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "neutts", fake_mod)
        return ("neutts",)

    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.ensure_capability",
        _fake_ensure_cap,
    )
    monkeypatch.setattr(
        "annolid.infrastructure.capabilities.check_capability",
        lambda name, **_kw: type("_S", (), {"available": installed_state["ready"]})(),
    )
    monkeypatch.setattr(
        neutts_tts,
        "is_neutts_installed",
        lambda _model=neutts_tts.DEFAULT_MODEL: installed_state["ready"],
    )
    monkeypatch.delitem(sys.modules, "neutts", raising=False)
    monkeypatch.delitem(sys.modules, "neuttsair", raising=False)
    monkeypatch.setattr(
        neutts_tts,
        "_import_neutts_classes",
        lambda: {"NeuTTSMini": _FakeAutoInstalledMini}
        if installed_state["ready"]
        else {},
    )

    # Engine='auto' probes without unexpectedly installing missing optional neutts
    monkeypatch.setattr(tts_router, "_synthesize_kokoro", lambda *_a, **_kw: None)
    monkeypatch.setattr(tts_router, "_synthesize_pocket", lambda *_a, **_kw: None)
    monkeypatch.setattr(tts_router, "_synthesize_gtts", lambda *_a, **_kw: None)
    assert tts_router.synthesize_tts("Hello world", {"engine": "auto"}) is None
    assert install_calls == []

    # Explicit engine='neutts' auto-installs neutts and synthesizes immediately
    out = tts_router.synthesize_tts(
        "Bonjour, voici une démonstration locale.",
        {"engine": "neutts", "neutts_model": "neutts-mini"},
    )
    assert out is not None
    assert out[1] == 24000
    assert install_calls == [("neutts", True)]
    neutts_tts.clear_caches()


def test_neutts_voice_catalog_sample_download_cli_and_gui_ready_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    _isolate_tts_store(tmp_path, monkeypatch)
    neutts_tts.clear_caches()

    # 1. Sample voice downloader enforces HTTPS + caches .wav/.txt atomically
    requested_urls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def _fake_safe_urlopen(url: str, **kwargs):
        requested_urls.append(url)
        assert kwargs.get("allowed_schemes") == ("https",)
        assert kwargs.get("allowed_hosts") == ("raw.githubusercontent.com",)
        if url.endswith(".wav"):
            return _FakeResp(b"RIFF0000WAVEfmt ")
        return _FakeResp(b"My name is Dave from London.\n")

    monkeypatch.setattr("annolid.utils.safe_http.safe_urlopen", _fake_safe_urlopen)

    wav_p, transcript = neutts_tts.download_backbone_sample_voice("dave")
    assert wav_p.is_file()
    assert transcript == "My name is Dave from London."
    assert len(requested_urls) == 2

    # Second call hits local cache (zero extra HTTP calls)
    wav_p2, transcript2 = neutts_tts.download_backbone_sample_voice("dave")
    assert wav_p2 == wav_p
    assert transcript2 == transcript
    assert len(requested_urls) == 2

    # Catalog reflects downloaded sample state
    backbone_voices = voice_service.list_neutts_voices(
        model="neuphonic/neutts-air-q4-gguf"
    )
    dave_entry = next(v for v in backbone_voices if v["id"] == "dave")
    assert dave_entry["downloaded"] is True

    # 2. Voice download pack + activate updates active settings and CLI works cleanly
    class _FakeMini:
        sample_rate = 24000

        def __init__(self, telemetry: bool = False) -> None:
            self.telemetry = telemetry

    fake_mod = ModuleType("neutts")
    fake_mod.NeuTTSMini = _FakeMini  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neutts", fake_mod)
    monkeypatch.setattr(neutts_tts, "is_neutts_installed", lambda _m=None: True)

    dl_res = voice_service.download_neutts_voice_pack(
        "haruka", model="neutts-mini", language="ja", activate=True
    )
    assert dl_res["ok"] is True
    assert dl_res["voice"] == "haruka"
    assert dl_res["language"] == "ja"
    assert dl_res["activated"] is True
    assert tts_settings.load_tts_settings()["engine"] == "neutts"
    assert tts_settings.load_tts_settings()["neutts_speaker"] == "haruka"

    # CLI neutts-voices --lang ja --json
    assert (
        voice_cli.main(
            ["neutts-voices", "--model", "neutts-mini", "--lang", "ja", "--json"]
        )
        == 0
    )
    cli_payload = json.loads(capsys.readouterr().out)
    assert {v["id"] for v in cli_payload["voices"]} == {"haruka", "ren"}

    # GUI ensure_neutts_gui_ready triggers ensure_gui_capability when missing
    gui_caps: list[str] = []
    monkeypatch.setattr(
        "annolid.gui.widgets.tts_controls.is_neutts_installed", lambda _m: False
    )
    monkeypatch.setattr(
        "annolid.gui.runtime_installer.ensure_gui_capability",
        lambda _parent, cap, **_kw: gui_caps.append(cap) or True,
    )
    from annolid.gui.widgets.tts_controls import ensure_neutts_gui_ready

    assert (
        ensure_neutts_gui_ready(
            None, {"engine": "neutts", "neutts_model": "neutts-mini"}
        )
        is True
    )
    assert gui_caps == ["neutts"]

    # Non-neutts engine skips NeuTTS installer completely
    assert ensure_neutts_gui_ready(None, {"engine": "kokoro"}) is True
    assert gui_caps == ["neutts"]

    neutts_tts.clear_caches()


def test_neutts_pause_trimming_auto_transcribe_cross_lingual_and_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    neutts_tts.clear_caches()

    # 1. Leading/trailing silence trimming and internal >1.4s pause collapsing
    sr = 16000
    t_speech = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False)
    speech = (0.3 * np.sin(2.0 * np.pi * 220.0 * t_speech)).astype(np.float32)
    long_pause = np.zeros(int(sr * 2.5), dtype=np.float32)
    lead_sil = np.zeros(int(sr * 0.6), dtype=np.float32)
    raw = np.concatenate([lead_sil, speech, long_pause, speech, lead_sil])
    cleaned, out_sr, modified = neutts_tts._prepare_reference_audio_for_cloning(raw, sr)
    assert out_sr == sr
    assert modified is True
    # Original was 4.7s; after trimming silence + collapsing 2.5s pause -> ~1.55s
    assert 1.1 < (cleaned.size / sr) < 2.1

    # 2. Auto-transcribe when ref_text is blank + cross-lingual voice cloning
    # (Chinese reference recording speaking an English sentence)
    ref_wav = tmp_path / "zh_speaker.wav"
    voice_service.write_wav_file(ref_wav, np.concatenate([speech, speech]), sr)

    add_calls: list[dict] = []
    infer_calls: list[dict] = []

    class _FakeCrossLingualMini:
        sample_rate = 24000

        def __init__(self, telemetry: bool = False) -> None:
            self.telemetry = telemetry

        def add_voice(
            self,
            name: str,
            audio,
            transcript: str,
            language: str | None = None,
            save_as: str | None = None,
        ) -> None:
            add_calls.append(
                {
                    "name": name,
                    "audio": audio,
                    "transcript": transcript,
                    "language": language,
                    "save_as": save_as,
                }
            )
            if save_as:
                Path(save_as).write_bytes(b"MTV1-ZH")

        def infer(
            self, text: str, speaker: str | None = None, language: str | None = None
        ) -> np.ndarray:
            infer_calls.append({"text": text, "speaker": speaker, "language": language})
            return np.full(1200, 0.2, dtype=np.float32)

    fake_mod = ModuleType("neutts")
    fake_mod.NeuTTSMini = _FakeCrossLingualMini  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neutts", fake_mod)
    monkeypatch.setattr(neutts_tts, "is_neutts_installed", lambda _m=None: True)
    monkeypatch.setattr(
        neutts_tts,
        "_transcribe_with_transformers_whisper",
        lambda _mono, **_kw: "你好，欢迎使用动物行为追踪系统。",
    )

    out = neutts_tts.text_to_speech(
        "Hello, this is a test of Annolid voice synthesis.",
        model="neutts-mini",
        ref_audio_path=str(ref_wav),
        ref_text="",
        auto_install=False,
    )
    assert out is not None
    assert len(add_calls) == 1
    assert add_calls[0]["transcript"] == "你好，欢迎使用动物行为追踪系统。"
    assert add_calls[0]["language"] == "zh"
    assert infer_calls[-1]["language"] == "en"
    # Transcript was cached on disk for immediate GUI autofill / reuse
    assert (
        neutts_tts.lookup_cached_reference_transcript(str(ref_wav))
        == "你好，欢迎使用动物行为追踪系统。"
    )

    # 3. Actionable error propagation through voice_service.synthesize_text
    missing_wav = tmp_path / "does_not_exist.wav"
    with pytest.raises(RuntimeError) as exc_info:
        voice_service.synthesize_text(
            "First test chunk.",
            settings={
                "engine": "neutts",
                "neutts_model": "neutts-mini",
                "neutts_ref_audio_path": str(missing_wav),
                "neutts_ref_text": "",
            },
        )
    assert "reference voice file not found" in str(exc_info.value).lower()

    # 4. Catalog excludes deprecated 'replaced_by' aliases and includes 'jun'
    catalog_ids = {v.id for v in neutts_tts.get_voice_catalog(model="neutts-mini")}
    assert "jun" in catalog_ids
    assert "amelia" not in catalog_ids
    assert "oscar" not in catalog_ids

    neutts_tts.clear_caches()
