from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import wave
import zipfile

import numpy as np
import pytest

from annolid.services import voice_cli, voice_service
from annolid.utils import tts_settings


def _isolate_tts_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings_dir = tmp_path / ".annolid"
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", settings_dir)
    monkeypatch.setattr(
        tts_settings, "_SETTINGS_FILE", settings_dir / "tts_settings.json"
    )
    return settings_dir


def _make_dummy_wav(
    path: Path, *, sample_rate: int = 24000, dur_s: float = 0.25
) -> Path:
    n = int(round(sample_rate * dur_s))
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    voice_service.write_wav_file(path, sig, sample_rate)
    return path


def _fake_synthesize_tts(text: str, settings: dict) -> tuple[np.ndarray, int]:
    sr = 24000
    n = max(2400, min(12000, len(text) * 80))
    t = np.linspace(0.0, n / float(sr), n, endpoint=False)
    freq = 330.0 if settings.get("engine") == "pocket" else 440.0
    return (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32), sr


# ---------------------------------------------------------------------------
# Settings Snapshot, Profiles, and Portable Bundle Sharing
# ---------------------------------------------------------------------------


def test_get_tts_settings_snapshot_profile_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    prompt = _make_dummy_wav(tmp_path / "custom_voice.wav")

    tts_settings.save_voice_profile(
        "Lab Narrator",
        {
            "engine": "pocket",
            "pocket_voice": "marius",
            "pocket_prompt_path": str(prompt),
            "pocket_speed": 1.1,
        },
        description="Custom cloned lab voice",
    )

    snap = tts_settings.get_tts_settings_snapshot(profile="lab narrator")
    assert snap["engine"] == "pocket"
    assert snap["pocket_voice"] == "marius"
    assert snap["pocket_prompt_path"] == str(prompt)
    assert snap["pocket_speed"] == pytest.approx(1.1)

    overridden = tts_settings.get_tts_settings_snapshot(
        {"pocket_speed": 0.95}, profile="Lab Narrator"
    )
    assert overridden["pocket_speed"] == pytest.approx(0.95)
    assert "Pocket (Kyutai)" in tts_settings.describe_tts_settings(overridden)
    assert "custom_voice.wav" in tts_settings.describe_tts_settings(overridden)


def test_voice_profile_zip_bundle_roundtrip_is_portable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    src_prompt = _make_dummy_wav(tmp_path / "source_machine" / "narrator.wav")

    tts_settings.save_voice_profile(
        "Pocket Narrator",
        {
            "engine": "pocket",
            "pocket_voice": "marius",
            "pocket_prompt_path": str(src_prompt),
            "pocket_speed": 1.05,
        },
        description="Portable Pocket bundle",
    )

    bundle_zip = tmp_path / "shared" / "pocket_narrator.zip"
    tts_settings.export_voice_profile_bundle("Pocket Narrator", bundle_zip)
    assert bundle_zip.is_file()

    # Verify the exported archive never leaks absolute host paths.
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
        assert "voice_profile.json" in names
        prompt_members = [n for n in names if n.startswith("prompts/")]
        assert len(prompt_members) == 1
        meta = json.loads(zf.read("voice_profile.json").decode("utf-8"))
        assert str(tmp_path) not in json.dumps(meta)
        assert meta["settings"]["pocket_prompt_path"] == prompt_members[0]

    # Simulate importing on another machine with a fresh ~/.annolid store.
    fresh_home = tmp_path / "machine_b"
    _isolate_tts_store(fresh_home, monkeypatch)

    imported = tts_settings.import_voice_profile_bundle(bundle_zip, activate=True)
    assert imported["name"] == "Pocket Narrator"
    extracted_prompt = Path(imported["settings"]["pocket_prompt_path"])
    assert extracted_prompt.is_file()
    assert fresh_home in extracted_prompt.parents
    assert tts_settings.load_tts_settings()["engine"] == "pocket"
    assert tts_settings.load_tts_settings()["pocket_prompt_path"] == str(
        extracted_prompt
    )


def test_voice_profile_zip_import_rejects_path_traversal_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    base_meta = json.dumps(
        {
            "schema_version": 1,
            "name": "evil",
            "settings": {"engine": "pocket", "pocket_voice": "alba"},
        }
    )

    traversal_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal_zip, "w") as zf:
        zf.writestr("voice_profile.json", base_meta)
        zf.writestr("../escape.wav", b"RIFF0000WAVE")

    with pytest.raises(ValueError, match="unsafe path"):
        tts_settings.import_voice_profile_bundle(traversal_zip)

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("voice_profile.json", base_meta)
        info = zipfile.ZipInfo("prompts/link.wav")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="symlink"):
        tts_settings.import_voice_profile_bundle(symlink_zip)


def test_json_export_strips_local_prompt_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    src_prompt = _make_dummy_wav(tmp_path / "local.wav")
    out_json = tmp_path / "share.json"

    tts_settings.export_voice_profile_bundle(
        {
            "engine": "pocket",
            "pocket_voice": "alba",
            "pocket_prompt_path": str(src_prompt),
        },
        out_json,
        name="clean_json",
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["settings"]["pocket_prompt_path"] == ""
    assert str(tmp_path) not in out_json.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Voice Service: Chunking, Resolution, Audio Export & Multi-Scene Narration
# ---------------------------------------------------------------------------


def test_resolve_voice_settings_maps_generic_overrides_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    tts_settings.save_tts_settings(
        {
            "engine": "pocket",
            "pocket_voice": "marius",
            "pocket_prompt_path": str(tmp_path / "missing.wav"),
            "pocket_speed": 1.0,
        }
    )
    resolved = voice_service.resolve_voice_settings(speed=1.2)
    assert resolved["engine"] == "pocket"
    assert resolved["pocket_speed"] == pytest.approx(1.2)
    # Missing local prompt falls back cleanly to built-in voice.
    assert resolved["pocket_prompt_path"] == ""
    assert resolved["pocket_voice"] == "marius"


def test_export_speech_audio_and_narrate_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "annolid.agents.tts_router.synthesize_tts", _fake_synthesize_tts
    )

    wav_out = tmp_path / "single.wav"
    res = voice_service.export_speech_audio(
        "First sentence. Second sentence!",
        wav_out,
        engine="pocket",
        voice="marius",
    )
    assert wav_out.is_file()
    assert res.output_path == wav_out
    assert res.chunks_count == 2
    assert res.duration_s > 0.2
    with wave.open(str(wav_out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000

    script_md = tmp_path / "tutorial.md"
    script_md.write_text(
        "## Intro\nWelcome to Annolid.\n\n## Step One\nTrain and track with FastPose.\n",
        encoding="utf-8",
    )
    scenes = voice_service.load_narration_script(script_md)
    assert [s.id for s in scenes] == ["intro", "step_one"]

    batch = voice_service.narrate_scenes(
        scenes,
        tmp_path / "narration_out",
        engine="pocket",
        write_master_wav=True,
        write_srt=True,
        add_chimes=True,
    )
    assert len(batch.clips) == 2
    assert batch.manifest_path.is_file()
    assert batch.master_audio_path is not None and batch.master_audio_path.is_file()
    assert batch.srt_path is not None and batch.srt_path.is_file()
    with wave.open(str(batch.master_audio_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
    srt_text = batch.srt_path.read_text(encoding="utf-8")
    assert "00:00:" in srt_text
    assert "Welcome to Annolid." in srt_text
    assert "Train and track with FastPose." in srt_text


# ---------------------------------------------------------------------------
# CLI: annolid-run voice ...
# ---------------------------------------------------------------------------


def test_voice_cli_end_to_end_profiles_speak_and_narrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "annolid.agents.tts_router.synthesize_tts", _fake_synthesize_tts
    )
    prompt_wav = _make_dummy_wav(tmp_path / "voice_ref.wav")

    # 1. Save profile & activate
    rc = voice_cli.main(
        [
            "profile",
            "save",
            "lab-pocket",
            "--engine",
            "pocket",
            "--voice",
            "marius",
            "--prompt",
            str(prompt_wav),
            "--speed",
            "1.05",
            "--activate",
        ]
    )
    assert rc == 0

    # 2. Status JSON
    capsys.readouterr()
    rc = voice_cli.main(["status", "--json"])
    assert rc == 0
    status = json.loads(capsys.readouterr().out)
    assert status["settings"]["engine"] == "pocket"
    assert "lab-pocket" in status["profiles"]

    # 3. Export & re-import portable zip bundle
    bundle = tmp_path / "lab-pocket.zip"
    assert voice_cli.main(["profile", "export", "lab-pocket", str(bundle)]) == 0
    assert bundle.is_file()
    assert (
        voice_cli.main(
            ["profile", "import", str(bundle), "--name", "lab-copy", "--activate"]
        )
        == 0
    )

    # 4. Speak to WAV using imported profile
    out_wav = tmp_path / "hello.wav"
    capsys.readouterr()
    rc = voice_cli.main(
        [
            "speak",
            "Hello from Annolid CLI.",
            "--profile",
            "lab-copy",
            "--out",
            str(out_wav),
            "--json",
        ]
    )
    assert rc == 0
    speak_out = json.loads(capsys.readouterr().out)
    assert speak_out["ok"] is True
    assert Path(speak_out["output_path"]).is_file()

    # 5. Narrate JSON script via `annolid-run voice narrate`
    script_json = tmp_path / "scenes.json"
    script_json.write_text(
        json.dumps(
            [{"id": "s1", "text": "Scene one."}, {"id": "s2", "text": "Scene two."}]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "vo_pack"
    capsys.readouterr()
    rc = voice_cli.main(
        ["narrate", "--script", str(script_json), "--out-dir", str(out_dir), "--json"]
    )
    assert rc == 0
    narr_out = json.loads(capsys.readouterr().out)
    assert narr_out["clips_count"] == 2
    assert Path(narr_out["master_audio_path"]).is_file()
    assert Path(narr_out["srt_path"]).is_file()

    # 6. Delete profile
    assert voice_cli.main(["profile", "delete", "lab-copy"]) == 0


def test_engine_cli_delegates_voice_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _isolate_tts_store(tmp_path, monkeypatch)
    from annolid.engine import cli as engine_cli

    rc = engine_cli.main(["voice", "status", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "active_summary" in payload
    assert "engines" in payload


# ---------------------------------------------------------------------------
# Headless Qt GUI: Upgraded TtsControlsWidget & VoiceStudioDialog
# ---------------------------------------------------------------------------


def test_tts_controls_and_voice_studio_dialog_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ANNOLID_DISABLE_AUDIO"] = "1"
    _isolate_tts_store(tmp_path, monkeypatch)

    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    from annolid.gui.widgets.tts_controls import TtsControlsWidget
    from annolid.gui.widgets.voice_studio_dialog import VoiceStudioDialog

    prompt = _make_dummy_wav(tmp_path / "studio_ref.wav")
    tts_settings.save_voice_profile(
        "Pocket Demo",
        {
            "engine": "pocket",
            "pocket_voice": "marius",
            "pocket_prompt_path": str(prompt),
            "pocket_speed": 1.0,
        },
    )

    widget = TtsControlsWidget(show_studio_button=False)
    try:
        # Profile combo should include saved profile
        idx = widget.profile_combo.findData("Pocket Demo")
        assert idx >= 0
        widget.profile_combo.setCurrentIndex(idx)
        cur = widget.current_settings()
        assert cur["engine"] == "pocket"
        assert cur["pocket_prompt_path"] == str(prompt)
        assert "Pocket (Kyutai)" in widget.status_badge.text()

        # Missing prompt path should display warning cleanly
        widget.apply_settings(
            {
                "engine": "pocket",
                "pocket_voice": "alba",
                "pocket_prompt_path": str(tmp_path / "gone.wav"),
            },
            persist=False,
        )
        assert "not found" in widget.status_badge.text().lower()
    finally:
        widget.close()

    dlg = VoiceStudioDialog(initial_tab="narrate")
    try:
        assert dlg.studio.tabs.currentIndex() == 2
        assert "annolid-run voice speak" in dlg.studio.cli_preview_edit.text()
        assert dlg.studio.speak_profile_combo.findData("Pocket Demo") >= 0
        assert dlg.studio.narrate_profile_combo.findData("Pocket Demo") >= 0
    finally:
        dlg.close()


def test_tts_controls_open_studio_button_handles_connected_and_fallback_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ANNOLID_DISABLE_AUDIO"] = "1"
    _isolate_tts_store(tmp_path, monkeypatch)

    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    import annolid.gui.widgets.voice_studio_dialog as vsd
    from annolid.gui.widgets.tts_controls import TtsControlsWidget

    created_dialogs: list[object] = []

    class _FakeStudioDialog(QtWidgets.QDialog):
        def __init__(self, *, initial_tab: str = "voice", parent=None) -> None:
            super().__init__(parent)
            self.initial_tab = initial_tab
            self.shown = 0
            self.refreshed = 0
            self.selected_tabs: list[str] = []
            self.studio = type(
                "_FakeStudio",
                (),
                {
                    "tts_controls": TtsControlsWidget(
                        self, show_profiles=False, show_studio_button=False
                    ),
                    "refresh": lambda _self: setattr(
                        self, "refreshed", self.refreshed + 1
                    ),
                    "select_tab": lambda _self, tab: self.selected_tabs.append(tab),
                },
            )()
            created_dialogs.append(self)

        def show(self) -> None:
            self.shown += 1

    monkeypatch.setattr(vsd, "VoiceStudioDialog", _FakeStudioDialog)

    # 1. Connected parent handler: must NOT raise PySide6 QObject.receivers TypeError
    #    and must NOT open a duplicate fallback dialog.
    widget_connected = TtsControlsWidget(show_studio_button=True)
    handled: list[str] = []
    widget_connected.openVoiceStudioRequested.connect(lambda: handled.append("opened"))
    try:
        widget_connected.btn_open_studio.click()
        assert handled == ["opened"]
        assert created_dialogs == []
    finally:
        widget_connected.close()

    # 2. Unconnected standalone widget: opens fallback dialog and reuses it on repeat click.
    widget_standalone = TtsControlsWidget(show_studio_button=True)
    try:
        widget_standalone.btn_open_studio.click()
        assert len(created_dialogs) == 1
        assert created_dialogs[0].shown == 1
        widget_standalone.btn_open_studio.click()
        assert len(created_dialogs) == 1
        assert created_dialogs[0].shown == 2
        assert created_dialogs[0].refreshed == 1
        assert created_dialogs[0].selected_tabs == ["voice"]
    finally:
        for dlg in created_dialogs:
            dlg.close()
        widget_standalone.close()
