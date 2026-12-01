"""Regression tests for Google Gemini OpenAI-compat endpoint and reasoning_effort support."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import types
from typing import Any, Dict

import pytest

from annolid.behavior.segment_labeling import (
    behavior_grid_system_prompt,
    behavior_label_model_controls,
)
from annolid.core.agent.providers.background_chat import run_gemini_chat
from annolid.core.agent.providers.openai_compat import (
    OpenAICompatProvider,
    resolve_openai_compat,
)
from annolid.core.agent.providers.registry import find_by_name
from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider
from annolid.core.models.adapters.llm_chat import LLMChatAdapter
from annolid.core.models.base import ModelRequest
from annolid.utils.llm_settings import (
    DEFAULT_GEMINI_OPENAI_BASE_URL,
    LLMConfig,
    default_settings,
    normalize_reasoning_effort,
    resolve_llm_config,
)


def test_normalize_reasoning_effort_aliases() -> None:
    assert normalize_reasoning_effort("xhigh") == "xhigh"
    assert normalize_reasoning_effort("Extra High") == "xhigh"
    assert normalize_reasoning_effort("extra-high") == "xhigh"
    assert normalize_reasoning_effort("X_High") == "xhigh"
    assert normalize_reasoning_effort("HIGH") == "high"
    assert normalize_reasoning_effort("medium") == "medium"
    assert normalize_reasoning_effort("low") == "low"
    assert normalize_reasoning_effort("minimal") == "minimal"
    assert normalize_reasoning_effort("none") == "none"
    assert normalize_reasoning_effort("default") == ""
    assert normalize_reasoning_effort("auto") == ""
    assert normalize_reasoning_effort("unknown_value") == ""


def test_gemini_registry_and_resolve_openai_compat_default_base_url() -> None:
    spec = find_by_name("gemini")
    assert spec is not None
    assert spec.default_api_base == DEFAULT_GEMINI_OPENAI_BASE_URL

    cfg = LLMConfig(
        provider="gemini",
        model="gemini-4-neon",
        params={
            "api_key": "test-gemini-key",
            "reasoning_effort": "Extra High",
        },
    )
    resolved = resolve_openai_compat(cfg)
    assert resolved.provider == "gemini"
    assert resolved.model == "gemini-4-neon"
    assert resolved.base_url == DEFAULT_GEMINI_OPENAI_BASE_URL
    assert resolved.reasoning_effort == "xhigh"


def test_resolve_llm_config_upgrades_legacy_empty_gemini_base_url_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_dir = tmp_path / ".annolid"
    settings_dir.mkdir(parents=True, exist_ok=True)
    settings_file = settings_dir / "llm_settings.json"
    monkeypatch.setattr("annolid.utils.llm_settings._SETTINGS_DIR", settings_dir)
    monkeypatch.setattr("annolid.utils.llm_settings._SETTINGS_FILE", settings_file)
    monkeypatch.setattr(
        "annolid.utils.llm_settings._GLOBAL_DOTENV_FILE", settings_dir / ".env"
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-env-key")

    legacy_payload = {
        "provider": "gemini",
        "provider_definitions": {
            "gemini": {
                "label": "Google Gemini",
                "kind": "gemini",
                "env_keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                "api_key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                "base_url_default": "",
                "base_url_env": "",
            }
        },
        "gemini": {
            "preferred_models": ["gemini-4-neon"],
            "reasoning_effort": "high",
        },
        "last_models": {"gemini": "gemini-4-neon"},
        "profiles": {
            "behavior_agent": {
                "provider": "gemini",
                "model": "gemini-4-neon",
                "reasoning_effort": "xhigh",
            }
        },
        "agent": {"reasoning_effort": "low"},
    }
    settings_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    # Provider-level reasoning_effort overrides agent default
    cfg_default = resolve_llm_config(persist=False)
    assert cfg_default.provider == "gemini"
    assert cfg_default.model == "gemini-4-neon"
    assert cfg_default.params["base_url"] == DEFAULT_GEMINI_OPENAI_BASE_URL
    assert cfg_default.params["reasoning_effort"] == "high"

    # Profile-level reasoning_effort overrides provider default
    cfg_profile = resolve_llm_config(profile="behavior_agent", persist=False)
    assert cfg_profile.params["reasoning_effort"] == "xhigh"

    # Explicit parameter overrides profile
    cfg_explicit = resolve_llm_config(
        profile="behavior_agent", reasoning_effort="medium", persist=False
    )
    assert cfg_explicit.params["reasoning_effort"] == "medium"


def test_openai_compat_provider_forwards_reasoning_effort_for_gemini_only() -> None:
    captured_gemini: Dict[str, Any] = {}

    class _FakeCompletions:
        def __init__(self, sink: Dict[str, Any]) -> None:
            self._sink = sink

        async def create(self, **kwargs: Any) -> Any:
            self._sink.update(kwargs)
            msg = types.SimpleNamespace(
                content="OK", tool_calls=None, reasoning_content=None
            )
            choice = types.SimpleNamespace(message=msg, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice], usage=None)

    def _make_client(sink: Dict[str, Any]) -> Any:
        return types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=_FakeCompletions(sink))
        )

    gem_resolved = resolve_openai_compat(
        LLMConfig(
            provider="gemini",
            model="gemini-4-neon",
            params={"api_key": "fake-key", "reasoning_effort": "xhigh"},
        )
    )
    gem_provider = OpenAICompatProvider(
        resolved=gem_resolved,
        client_factory=lambda _res: _make_client(captured_gemini),
    )
    resp = asyncio.run(
        gem_provider.chat(messages=[{"role": "user", "content": "Hello"}])
    )
    assert resp.content == "OK"
    assert captured_gemini["model"] == "gemini-4-neon"
    assert captured_gemini["reasoning_effort"] == "xhigh"

    captured_ollama: Dict[str, Any] = {}
    ollama_resolved = resolve_openai_compat(
        LLMConfig(
            provider="ollama",
            model="qwen3-vl",
            params={"host": "http://localhost:11434", "reasoning_effort": "xhigh"},
        )
    )
    ollama_provider = OpenAICompatProvider(
        resolved=ollama_resolved,
        client_factory=lambda _res: _make_client(captured_ollama),
    )
    asyncio.run(ollama_provider.chat(messages=[{"role": "user", "content": "Hello"}]))
    assert "reasoning_effort" not in captured_ollama


def test_unified_provider_forwards_reasoning_effort_only_on_openai_compat() -> None:
    captured_openai: Dict[str, Any] = {}
    captured_anthropic: Dict[str, Any] = {}

    class _FakeOpenAICompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_openai.update(kwargs)
            msg = types.SimpleNamespace(
                content="done", tool_calls=None, reasoning_content=None
            )
            choice = types.SimpleNamespace(message=msg, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice], usage=None)

    class _FakeAnthropicMessages:
        async def create(self, **kwargs: Any) -> Any:
            captured_anthropic.update(kwargs)
            block = types.SimpleNamespace(type="text", text="done")
            return types.SimpleNamespace(
                content=[block], stop_reason="end_turn", usage=None
            )

    gem_unified = UnifiedLLMProvider(
        provider_name="gemini",
        api_key="fake-key",
        api_base=DEFAULT_GEMINI_OPENAI_BASE_URL,
        default_model="gemini-4-neon",
        reasoning_effort="Extra High",
    )
    gem_unified._openai_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_FakeOpenAICompletions())
    )
    asyncio.run(gem_unified.chat(messages=[{"role": "user", "content": "Hi"}]))
    assert captured_openai["reasoning_effort"] == "xhigh"

    ant_unified = UnifiedLLMProvider(
        provider_name="anthropic",
        api_key="fake-key",
        default_model="claude-sonnet-4-5",
        reasoning_effort="xhigh",
    )
    ant_unified._anthropic_client = types.SimpleNamespace(
        messages=_FakeAnthropicMessages()
    )
    asyncio.run(ant_unified.chat(messages=[{"role": "user", "content": "Hi"}]))
    assert "reasoning_effort" not in captured_anthropic


def test_llm_chat_adapter_and_segment_controls_for_gemini_xhigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controls = behavior_label_model_controls(
        "gemini", "gemini-4-neon", reasoning_effort="Extra High"
    )
    assert controls["reasoning_effort"] == "xhigh"
    assert controls["max_tokens"] == 4096

    sys_prompt = behavior_grid_system_prompt(["walking"], allow_reasoning=True)
    assert "Do not spend tokens on hidden reasoning" not in sys_prompt

    monkeypatch.setattr(
        "annolid.core.models.adapters.llm_chat.resolve_llm_config",
        lambda **_kwargs: LLMConfig(
            provider="gemini",
            model="gemini-4-neon",
            params={
                "api_key": "fake-key",
                "base_url": DEFAULT_GEMINI_OPENAI_BASE_URL,
                "reasoning_effort": "xhigh",
            },
        ),
    )

    captured: Dict[str, Any] = {}

    class _FakeSyncCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            msg = types.SimpleNamespace(content='{"label":"walking"}')
            choice = types.SimpleNamespace(message=msg, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice])

    adapter = LLMChatAdapter(
        provider="gemini",
        model="gemini-4-neon",
        client_factory=lambda _cfg: types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=_FakeSyncCompletions())
        ),
    )
    resp = adapter.predict(
        ModelRequest(
            task="chat",
            text="Classify",
            params={"max_tokens": 512, "use_annolid_bot_system": False},
        )
    )
    assert resp.text == '{"label":"walking"}'
    assert captured["reasoning_effort"] == "xhigh"
    assert captured["max_tokens"] == 4096


def test_run_gemini_chat_uses_openai_compat_when_reasoning_effort_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: Dict[str, Any] = {}

    class _FakeCompatProvider:
        def __init__(self, *, resolved: Any) -> None:
            captured["resolved"] = resolved

        async def chat_with_retry(self, **kwargs: Any) -> Any:
            captured["chat_kwargs"] = kwargs
            return types.SimpleNamespace(
                content="Gemini xhigh reply", finish_reason="stop"
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        "annolid.core.agent.providers.background_chat.OpenAICompatProvider",
        _FakeCompatProvider,
    )
    settings = default_settings()
    settings["gemini"]["api_key"] = "fake-gemini-key"
    settings["gemini"]["reasoning_effort"] = "xhigh"

    prompt, reply = run_gemini_chat(
        prompt="Analyze OFT_54",
        image_path="",
        model="gemini-4-neon",
        provider_name="gemini",
        settings=settings,
    )
    assert prompt == "Analyze OFT_54"
    assert reply == "Gemini xhigh reply"
    assert captured["resolved"].base_url == DEFAULT_GEMINI_OPENAI_BASE_URL
    assert captured["resolved"].reasoning_effort == "xhigh"
    assert captured["chat_kwargs"]["max_tokens"] >= 4096


def test_llm_settings_dialog_gemini_base_url_and_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from annolid.gui.widgets.llm_settings_dialog import LLMSettingsDialog

    monkeypatch.setattr("annolid.utils.llm_settings._SETTINGS_DIR", tmp_path)
    monkeypatch.setattr(
        "annolid.utils.llm_settings._SETTINGS_FILE", tmp_path / "llm_settings.json"
    )
    monkeypatch.setattr(
        "annolid.utils.llm_settings._GLOBAL_DOTENV_FILE", tmp_path / ".env"
    )
    monkeypatch.setattr("annolid.utils.tts_settings._SETTINGS_DIR", tmp_path)
    monkeypatch.setattr(
        "annolid.utils.tts_settings._SETTINGS_FILE", tmp_path / "tts_settings.json"
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.llm_settings_dialog.save_config", lambda _cfg: None
    )

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = default_settings()
    settings["provider"] = "gemini"
    settings["gemini"]["reasoning_effort"] = "xhigh"

    dlg = LLMSettingsDialog(settings=settings)
    try:
        assert hasattr(dlg, "gemini_base_url_edit")
        assert dlg.gemini_base_url_edit.text().strip() == DEFAULT_GEMINI_OPENAI_BASE_URL
        assert hasattr(dlg, "gemini_reasoning_effort_combo")
        assert dlg.gemini_reasoning_effort_combo.currentData() == "xhigh"
        dlg.accept()
        saved = dlg.get_settings()
        assert saved["provider"] == "gemini"
        assert saved["gemini"]["base_url"] == DEFAULT_GEMINI_OPENAI_BASE_URL
        assert saved["gemini"]["reasoning_effort"] == "xhigh"
    finally:
        dlg.close()


def test_antigravity_cli_model_and_effort_normalization() -> None:
    from annolid.core.agent.providers.antigravity_cli_provider import (
        normalize_antigravity_model_and_effort,
        parse_antigravity_cli_json_envelope,
    )

    assert normalize_antigravity_model_and_effort("gemini-4-neon", "Extra High") == (
        "gemini-4-neon-xhigh",
        "",
    )
    assert normalize_antigravity_model_and_effort(
        "antigravity_cli/gemini-4-neon-xhigh", "xhigh"
    ) == ("gemini-4-neon-xhigh", "")
    assert normalize_antigravity_model_and_effort("gemini-4-carbon", "high") == (
        "gemini-4-carbon-high",
        "",
    )
    assert normalize_antigravity_model_and_effort("custom-model", "high") == (
        "custom-model",
        "high",
    )

    env = parse_antigravity_cli_json_envelope(
        'warning: banner line\n{"status":"SUCCESS","response":"ok","usage":{"thinking_tokens":42}}'
    )
    assert env["status"] == "SUCCESS"
    assert env["usage"]["thinking_tokens"] == 42


def test_antigravity_cli_provider_and_llm_chat_adapter_no_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.providers.antigravity_cli_provider import (
        AntigravityCLIProvider,
        resolve_antigravity_cli,
    )

    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_agy.chmod(0o755)

    img_file = tmp_path / "grid.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    captured: Dict[str, Any] = {}

    def _fake_runner(**kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        return {
            "text": '{"label":"supported_rearing","confidence":0.95,"description":"Upright on wall."}',
            "model": kwargs["model"],
            "usage": {"input_tokens": 100, "output_tokens": 40, "thinking_tokens": 25},
            "duration_seconds": 3.2,
            "raw": {"status": "SUCCESS"},
        }

    cfg = LLMConfig(
        provider="antigravity_cli",
        model="gemini-4-neon",
        params={"cli_path": str(fake_agy), "reasoning_effort": "Extra High"},
    )
    resolved = resolve_antigravity_cli(cfg)
    assert resolved.model == "gemini-4-neon-xhigh"

    provider = AntigravityCLIProvider(resolved=resolved, runner=_fake_runner)
    resp = asyncio.run(
        provider.chat(
            messages=[
                {"role": "system", "content": "Classify mouse behavior."},
                {
                    "role": "user",
                    "content": "Label this segment.",
                    "image_path": str(img_file),
                },
            ]
        )
    )
    assert resp.finish_reason == "stop"
    assert "supported_rearing" in (resp.content or "")
    assert resp.usage["thinking_tokens"] == 25
    assert str(img_file.resolve()) in captured["image_paths"]
    assert captured["model"] == "gemini-4-neon-xhigh"

    # Also verify LLMChatAdapter routes antigravity_cli without requiring OpenAI client or API key.
    monkeypatch.setattr(
        "annolid.core.models.adapters.llm_chat.resolve_llm_config",
        lambda **_kwargs: cfg,
    )
    monkeypatch.setattr(
        "annolid.core.models.adapters.llm_chat.run_antigravity_cli_prompt",
        _fake_runner,
    )
    adapter = LLMChatAdapter(provider="antigravity_cli", model="gemini-4-neon-xhigh")
    adapter_resp = adapter.predict(
        ModelRequest(
            task="caption",
            image_path=str(img_file),
            text="Classify grid",
            params={"use_annolid_bot_system": False},
        )
    )
    assert adapter_resp.meta["transport"] == "antigravity_cli"
    assert adapter_resp.meta["model"] == "gemini-4-neon-xhigh"
    assert "supported_rearing" in str(adapter_resp.text or "")


def test_llm_settings_dialog_antigravity_cli_tab_no_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from annolid.gui.widgets.llm_settings_dialog import LLMSettingsDialog

    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_agy.chmod(0o755)

    monkeypatch.setattr("annolid.utils.llm_settings._SETTINGS_DIR", tmp_path)
    monkeypatch.setattr(
        "annolid.utils.llm_settings._SETTINGS_FILE", tmp_path / "llm_settings.json"
    )
    monkeypatch.setattr(
        "annolid.utils.llm_settings._GLOBAL_DOTENV_FILE", tmp_path / ".env"
    )
    monkeypatch.setattr("annolid.utils.tts_settings._SETTINGS_DIR", tmp_path)
    monkeypatch.setattr(
        "annolid.utils.tts_settings._SETTINGS_FILE", tmp_path / "tts_settings.json"
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.llm_settings_dialog.save_config", lambda _cfg: None
    )

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = default_settings()
    settings["provider"] = "antigravity_cli"
    settings["antigravity_cli"]["cli_path"] = str(fake_agy)
    settings["antigravity_cli"]["reasoning_effort"] = "xhigh"

    dlg = LLMSettingsDialog(settings=settings)
    try:
        state = dlg._provider_widgets["antigravity_cli"]
        assert state["key_edit"] is None
        assert state["cli_path_edit"].text().strip() == str(fake_agy)
        assert "no API key required" in state["cli_status_label"].text()
        assert state["reasoning_effort_combo"].currentData() == "xhigh"
        dlg.accept()
        saved = dlg.get_settings()
        assert saved["provider"] == "antigravity_cli"
        assert saved["antigravity_cli"]["cli_path"] == str(fake_agy)
        assert saved["antigravity_cli"]["reasoning_effort"] == "xhigh"
    finally:
        dlg.close()
