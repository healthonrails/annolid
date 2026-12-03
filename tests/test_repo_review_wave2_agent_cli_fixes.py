"""Focused deterministic regression tests for Wave 2C agent/CLI/channel/provider fixes."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import socket
import stat
import subprocess
import sys
import threading
import types
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_home = tmp_path / "_isolated_home"
    isolated_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setenv("USERPROFILE", str(isolated_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: isolated_home))


# ---------------------------------------------------------------------------
# 1. Shared shell_guard.py consolidation across shell.py & shell_sessions.py
# ---------------------------------------------------------------------------


def test_shared_shell_guard_powers_exec_tool_and_shell_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools import shell_guard
    from annolid.core.agent.tools.shell import ExecTool
    from annolid.core.agent.tools.shell_sessions import (
        ExecStartTool,
        ShellSessionManager,
    )

    ws = tmp_path / "workspace"
    ws.mkdir()

    assert shell_guard.normalize_for_deny_scan(r"r\m ' -rf' .") == "rm  -rf ."
    assert shell_guard.normalize_for_path_scan("/e''tc/\\passwd") == "/etc/passwd"
    assert "/etc/passwd" in shell_guard.extract_absolute_paths("cat</etc/passwd")
    assert "~/secret" in shell_guard.extract_absolute_paths("cat --file=~/secret")

    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)
    mgr = ShellSessionManager()

    assert tuple(tool.deny_patterns) == shell_guard.DEFAULT_DENY_PATTERNS
    assert tuple(mgr._deny_patterns) == shell_guard.DEFAULT_DENY_PATTERNS  # noqa: SLF001
    assert tool._normalize_for_deny_scan("r''m -rf .") == "rm -rf ."  # noqa: SLF001
    assert mgr._normalize_for_deny_scan("r''m -rf .") == "rm -rf ."  # noqa: SLF001
    assert tool._extract_absolute_paths("cat</etc/passwd") == ["/etc/passwd"]  # noqa: SLF001

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", "sign-secret")
    monkeypatch.setenv("SAFE_TEST_VAR", "keep-me")

    env_exec = tool._build_sanitized_env(ws)  # noqa: SLF001
    env_guard = shell_guard.build_sanitized_env(ws)
    assert env_exec == env_guard
    assert "OPENAI_API_KEY" not in env_exec
    assert "ANNOLID_SKILL_SIGNING_KEY" not in env_exec
    assert env_exec["SAFE_TEST_VAR"] == "keep-me"
    assert env_exec["HOME"] == str(ws)

    # ExecStartTool in workspace mode must also strip sensitive env vars.
    start_tool = ExecStartTool(allowed_dir=ws, restrict_to_workspace=True)
    raw = asyncio.run(
        start_tool.execute(
            command='sh -c \'printf "%s %s\\n" "${OPENAI_API_KEY:-MISSING}" "${SAFE_TEST_VAR:-}"\'',
            background=False,
            timeout_s=5.0,
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert "MISSING keep-me" in str(payload.get("output") or "")


# ---------------------------------------------------------------------------
# 2. Shared openai_stream_utils.py across openai_compat.py & unified_provider.py
# ---------------------------------------------------------------------------


def test_shared_openai_stream_utils_accumulates_chunks_and_reasoning_effort() -> None:
    from annolid.core.agent.providers.openai_compat import (
        OpenAICompatProvider,
        resolve_openai_compat,
    )
    from annolid.core.agent.providers.openai_stream_utils import (
        apply_reasoning_effort,
        consume_openai_chat_stream,
    )
    from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider
    from annolid.utils.llm_settings import LLMConfig

    payload_cloud: dict[str, Any] = {}
    assert (
        apply_reasoning_effort(
            payload_cloud, reasoning_effort="Extra High", provider_name="openai"
        )
        == "xhigh"
    )
    assert payload_cloud["reasoning_effort"] == "xhigh"

    payload_local: dict[str, Any] = {}
    assert (
        apply_reasoning_effort(
            payload_local, reasoning_effort="xhigh", provider_name="ollama"
        )
        == ""
    )
    assert "reasoning_effort" not in payload_local

    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "reasoning_content": "step1",
                        "content": "He",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {"name": "echo", "arguments": '{"x":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "content": "llo",
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": ' "hi"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        },
    ]

    async def _make_stream():
        for item in chunks:
            yield item

    tokens_direct: list[str] = []
    direct = asyncio.run(
        consume_openai_chat_stream(_make_stream(), on_token=tokens_direct.append)
    )
    assert direct.content == "Hello"
    assert direct.reasoning_content == "step1"
    assert direct.finish_reason == "tool_calls"
    assert direct.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert len(direct.tool_calls) == 1
    assert direct.tool_calls[0].id == "call_a"
    assert direct.tool_calls[0].name == "echo"
    assert direct.tool_calls[0].arguments == {"x": "hi"}
    assert tokens_direct == ["<think>step1</think>", "He", "llo"]

    class _FakeStreamCompletions:
        async def create(self, **kwargs: Any):
            assert kwargs.get("stream") is True
            return _make_stream()

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeStreamCompletions())
    )

    resolved = resolve_openai_compat(
        LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            params={"api_key": "sk-test", "base_url": "https://api.openai.com/v1"},
        )
    )
    compat = OpenAICompatProvider(
        resolved=resolved, client_factory=lambda _res: fake_client
    )
    tokens_compat: list[str] = []
    resp_compat = asyncio.run(
        compat.chat(
            messages=[{"role": "user", "content": "hi"}],
            on_token=tokens_compat.append,
        )
    )
    assert resp_compat.content == "Hello"
    assert resp_compat.tool_calls[0].arguments == {"x": "hi"}
    assert tokens_compat == tokens_direct

    unified = UnifiedLLMProvider(
        provider_name="openai",
        api_key="sk-test",
        default_model="gpt-4o-mini",
    )
    unified._openai_client = fake_client  # noqa: SLF001
    tokens_unified: list[str] = []
    resp_unified = asyncio.run(
        unified.chat(
            messages=[{"role": "user", "content": "hi"}],
            on_token=tokens_unified.append,
        )
    )
    assert resp_unified.content == "Hello"
    assert resp_unified.tool_calls[0].arguments == {"x": "hi"}
    assert tokens_unified == tokens_direct


# ---------------------------------------------------------------------------
# 3. annolid/engine/cli.py operator routing & missing-_handler fallback guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected_snippet"),
    [
        (["agent", "skills", "--help"], "annolid-run agent skills"),
        (["agent", "skills"], "refresh"),
        (["help", "agent", "skills"], "annolid-run agent skills"),
        (["agent", "skills", "refresh", "--help"], "--workspace"),
        (["agent", "eval", "--help"], "annolid-run agent eval"),
        (["agent", "secrets", "--help"], "annolid-run agent secrets"),
        (["agent", "memory", "--help"], "annolid-run agent memory"),
        (["agent", "meta-learning", "--help"], "annolid-run agent meta-learning"),
        (
            ["agent", "meta-learning", "maintenance", "--help"],
            "annolid-run agent meta-learning maintenance",
        ),
        (["agent", "acp", "--help"], "annolid-run agent acp"),
        (["agent", "feedback", "--help"], "annolid-run agent feedback"),
        (["agent", "config", "--help"], "annolid-run agent config"),
        (["agent", "security", "--help"], "annolid-run agent security"),
    ],
)
def test_cli_agent_operator_group_help_routes_cleanly(
    argv: list[str],
    expected_snippet: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.engine import cli

    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 0
    assert expected_snippet in captured.out
    assert "unrecognized arguments" not in captured.err.lower()


def test_cli_agent_operator_unknown_action_does_not_fall_through_to_video_agent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.engine import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["agent", "skills", "nonexistent-action"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "annolid-run agent skills" in err
    assert "--video" not in err


def test_cli_missing_handler_without_model_prints_help_and_returns_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.engine import cli

    def _fake_root_parser() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(prog="annolid-run")
        sub = p.add_subparsers(dest="command", required=True)
        sub.add_parser("orphan-cmd", help="Command missing _handler.")
        return p

    monkeypatch.setattr(cli, "_build_root_parser", _fake_root_parser)
    rc = cli.main(["orphan-cmd"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "annolid-run" in out
    assert "orphan-cmd" in out


# ---------------------------------------------------------------------------
# 4. codex_cli_provider.py dynamic home, atomic 0o600, latest user images only
# ---------------------------------------------------------------------------


def test_codex_cli_provider_dynamic_home_atomic_0600_and_latest_user_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.providers.codex_cli_provider as codex_cli_mod

    # Dynamic Path.home() resolution without monkeypatching module globals.
    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_a))
    assert (
        codex_cli_mod._session_file_path()  # noqa: SLF001
        == home_a / ".annolid" / "codex_cli_sessions.json"
    )

    codex_cli_mod._save_codex_thread_id(  # noqa: SLF001
        session_id="s1",
        model="gpt-5.3-codex",
        workdir=str(tmp_path),
        thread_id="thread_abc",
    )
    saved_a = home_a / ".annolid" / "codex_cli_sessions.json"
    assert saved_a.is_file()
    assert stat.S_IMODE(saved_a.stat().st_mode) == 0o600
    assert (
        codex_cli_mod._load_codex_thread_id(  # noqa: SLF001
            session_id="s1",
            model="gpt-5.3-codex",
            workdir=str(tmp_path),
        )
        == "thread_abc"
    )

    # Switching HOME dynamically resolves to home_b without re-importing.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_b))
    assert (
        codex_cli_mod._session_file_path()  # noqa: SLF001
        == home_b / ".annolid" / "codex_cli_sessions.json"
    )
    assert (
        codex_cli_mod._load_codex_thread_id(  # noqa: SLF001
            session_id="s1",
            model="gpt-5.3-codex",
            workdir=str(tmp_path),
        )
        == ""
    )

    # Explicit monkeypatch on _CODEX_CLI_SESSION_FILE is still honored.
    override_file = tmp_path / "override_sessions.json"
    monkeypatch.setattr(codex_cli_mod, "_CODEX_CLI_SESSION_FILE", override_file)
    assert codex_cli_mod._session_file_path() == override_file  # noqa: SLF001

    # _extract_latest_user_images extracts ONLY from the latest user message.
    old_img = tmp_path / "old.png"
    new_img = tmp_path / "new.png"
    old_img.write_bytes(b"old")
    new_img.write_bytes(b"new")

    messages_with_new = [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_path": str(old_img)}],
        },
        {"role": "assistant", "content": "noted"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "inspect latest"},
                {"type": "input_image", "image_path": str(new_img)},
            ],
        },
    ]
    assert codex_cli_mod._extract_latest_user_images(messages_with_new) == [  # noqa: SLF001
        str(new_img)
    ]

    messages_text_only_latest = [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_path": str(old_img)}],
        },
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "follow-up text only"},
    ]
    assert codex_cli_mod._extract_latest_user_images(messages_text_only_latest) == []  # noqa: SLF001


# ---------------------------------------------------------------------------
# 5. bus/service.py idempotency cache on transient failure & @ in password
# ---------------------------------------------------------------------------


def test_bus_service_skips_idempotency_cache_for_transient_failure_and_strips_at_password() -> (
    None
):
    from annolid.core.agent.bus import AgentBusService, InboundMessage, MessageBus
    from annolid.core.agent.loop import AgentLoop
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry

    # Passwords containing `@` must be stripped completely without leaking fragments.
    assert (
        AgentBusService._strip_url_credentials("admin:p@ss@word@cam.example.org:554")  # noqa: SLF001
        == "cam.example.org:554"
    )
    redacted = AgentBusService._redact_sensitive_text(  # noqa: SLF001
        "stream at rtsp://admin:p@ss@word@cam.example.org:554/live"
    )
    assert "p@ss" not in redacted
    assert "word@" not in redacted
    assert "rtsp://cam.example.org:554/live" in redacted

    attempts = {"count": 0}

    async def flaky_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Mapping[str, Any]:
        del messages, tools, model, on_token
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise TimeoutError("upstream timed out")
        return {"content": "recovered reply"}

    async def _run() -> None:
        bus = MessageBus()
        loop = AgentLoop(
            tools=FunctionToolRegistry(),
            llm_callable=flaky_llm,
            model="fake",
        )
        svc = AgentBusService(
            bus=bus,
            loop=loop,
            transient_retry_attempts=1,
            transient_retry_initial_backoff_s=0.0,
            transient_retry_max_backoff_s=0.0,
        )
        msg = InboundMessage(
            channel="telegram",
            sender_id="alice",
            chat_id="chat-1",
            content="ping",
            metadata={"idempotency_key": "idem-transient-1"},
        )
        # First call exhausts retries (2 attempts -> terminal transient error).
        await svc._process_inbound(msg)  # noqa: SLF001
        first_out = await bus.consume_outbound(timeout_s=0.5)
        assert first_out.metadata.get("error") is True
        assert first_out.metadata.get("error_type") == "transport_error"
        assert svc._idempotency_cache == {}  # noqa: SLF001

        # Second call with same idempotency_key must execute fresh and succeed.
        await svc._process_inbound(msg)  # noqa: SLF001
        second_out = await bus.consume_outbound(timeout_s=0.5)
        assert second_out.content == "recovered reply"
        assert bool(second_out.metadata.get("idempotency_replay")) is False
        assert attempts["count"] == 3
        assert len(svc._idempotency_cache) == 1  # noqa: SLF001

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. transcription.py SSRF validation, byte cap (httpx & urllib), warning log
# ---------------------------------------------------------------------------


def test_transcription_validates_ssrf_caps_bytes_and_logs_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import urllib.request

    from annolid.core.agent.providers import transcription as transcription_mod
    from annolid.core.agent.providers.transcription import (
        OpenAICompatTranscriptionProvider,
    )

    monkeypatch.setattr(logging.getLogger("annolid"), "propagate", True)
    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    # 1. SSRF / private IP rejected before network call & warning logged.
    called = {"network": False}

    class _BoomClient:
        def __init__(self, **_kwargs: Any) -> None:
            called["network"] = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setitem(
        sys.modules, "httpx", types.SimpleNamespace(AsyncClient=_BoomClient)
    )
    provider_ssrf = OpenAICompatTranscriptionProvider(
        api_key="sk-secret-token",
        api_base="http://169.254.169.254/latest",
    )
    with caplog.at_level(
        logging.WARNING, logger="annolid.core.agent.providers.transcription"
    ):
        res = asyncio.run(provider_ssrf.transcribe(audio_path))
    assert res == ""
    assert called["network"] is False
    assert "Audio transcription failed" in caplog.text
    assert "sk-secret-token" not in caplog.text

    # 2. httpx path enforces response byte cap.
    monkeypatch.setattr(transcription_mod, "_MAX_TRANSCRIPTION_RESPONSE_BYTES", 16)

    class _OversizedHttpxResponse:
        headers = {"content-length": "64"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b'{"text": "' + b"a" * 64 + b'"}'

    class _FakeHttpxClient:
        def __init__(self, *, timeout: float = 0.0) -> None:
            del timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def post(self, url: str, *, headers=None, files=None):
            del url, headers, files
            return _OversizedHttpxResponse()

    monkeypatch.setitem(
        sys.modules, "httpx", types.SimpleNamespace(AsyncClient=_FakeHttpxClient)
    )
    caplog.clear()
    provider_httpx = OpenAICompatTranscriptionProvider(
        api_key="sk-test",
        api_base="https://api.example.org/v1",
    )
    with caplog.at_level(
        logging.WARNING, logger="annolid.core.agent.providers.transcription"
    ):
        res_httpx = asyncio.run(provider_httpx.transcribe(audio_path))
    assert res_httpx == ""
    assert "exceeded size limit" in caplog.text.lower()

    # 3. urllib path enforces SSRF + response byte cap via safe_urlopen + read_bounded.
    with pytest.raises(ValueError, match="Unsupported transcription URL"):
        transcription_mod._transcribe_via_urllib(  # noqa: SLF001
            url="http://169.254.169.254/v1/audio/transcriptions",
            headers={},
            path=audio_path,
            model="whisper-1",
        )

    class _OversizedUrllibResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            data = b'{"text": "' + b"x" * 64 + b'"}'
            return data if n < 0 else data[:n]

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _OversizedUrllibResp(),
    )
    with pytest.raises(ValueError, match="exceeded"):
        transcription_mod._transcribe_via_urllib(  # noqa: SLF001
            url="https://api.example.org/v1/audio/transcriptions",
            headers={},
            path=audio_path,
            model="whisper-1",
        )


# ---------------------------------------------------------------------------
# 7. context_compaction.py never leaves leading orphaned tool messages
# ---------------------------------------------------------------------------


def test_context_compaction_drops_leading_orphaned_tool_after_max_total_slice() -> None:
    from annolid.core.agent.context_compaction import plan_context_compaction

    # Without system messages and with max_non_system_messages > max_messages.
    messages_no_sys = [
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "user", "content": "next question"},
    ]
    decision = plan_context_compaction(
        messages_no_sys,
        max_messages=2,
        max_non_system_messages=10,
    )
    roles = [m["role"] for m in decision.messages]
    assert roles
    assert roles[0] != "tool"
    assert "tool" not in roles
    assert decision.messages[-1]["content"] == "next question"

    # With a mid-conversation system message and tight max_messages.
    messages_with_sys = [
        {"role": "system", "content": "sys1"},
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "result"},
        {"role": "user", "content": "final"},
    ]
    decision2 = plan_context_compaction(
        messages_with_sys,
        max_messages=3,
        max_non_system_messages=10,
    )
    roles2 = [m["role"] for m in decision2.messages]
    assert "tool" not in roles2
    assert roles2[0] == "system"
    assert decision2.messages[-1]["content"] == "final"


# ---------------------------------------------------------------------------
# 8. telegram.py markdown_to_telegram_html href escaping & scheme validation
# ---------------------------------------------------------------------------


def test_markdown_to_telegram_html_escapes_quotes_and_rejects_unsafe_schemes() -> None:
    from annolid.core.agent.channels.telegram import markdown_to_telegram_html

    # Double quotes in href are escaped so attributes cannot break out.
    quoted = markdown_to_telegram_html('[link](https://example.com/a"b onclick="x)')
    assert 'href="https://example.com/a&quot;b onclick=&quot;x"' in quoted
    assert 'onclick="x"' not in quoted

    # Valid http/https URLs with query parameters remain intact.
    valid = markdown_to_telegram_html("[docs](https://example.com/p?a=1&b=2)")
    assert valid == '<a href="https://example.com/p?a=1&amp;b=2">docs</a>'

    # Non-http(s) schemes are rejected (rendered as plain label, no <a> tag).
    for unsafe_url in (
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "vbscript:msgbox(1)",
    ):
        rendered = markdown_to_telegram_html(f"[click]({unsafe_url})")
        assert "<a " not in rendered
        assert "click" in rendered


# ---------------------------------------------------------------------------
# 9. whatsapp_webhook_server.py per-request socket timeout
# ---------------------------------------------------------------------------


def test_whatsapp_webhook_server_sets_connection_timeout_and_handles_slowloris() -> (
    None
):
    from annolid.core.agent.bus import MessageBus
    from annolid.core.agent.channels.whatsapp import WhatsAppChannel
    from annolid.core.agent.channels.whatsapp_webhook_server import (
        WhatsAppWebhookServer,
    )

    captured_handler_cls: dict[str, Any] = {}

    class _CapturingHttpServer:
        def __init__(self, addr: Any, handler_cls: Any) -> None:
            del addr
            captured_handler_cls["cls"] = handler_cls
            self.server_port = 18082

        def serve_forever(self) -> None:
            return

        def shutdown(self) -> None:
            return

        def server_close(self) -> None:
            return

    channel = WhatsAppChannel(
        {"verify_token": "verify-123", "app_secret": "meta-secret"},
        MessageBus(),
    )
    server = WhatsAppWebhookServer(channel=channel, port=0, request_timeout_s=15.0)
    with patch(
        "annolid.core.agent.channels.whatsapp_webhook_server.ThreadingHTTPServer",
        _CapturingHttpServer,
    ):
        server.start()
        server.stop()

    handler_cls = captured_handler_cls["cls"]
    assert handler_cls.timeout == 15.0

    # Verify setup() applies timeout to connection socket.
    timeouts_set: list[float] = []

    class _FakeConn:
        def settimeout(self, value: float) -> None:
            timeouts_set.append(value)

        def makefile(self, mode: str, bufsize: int = -1):
            del mode, bufsize
            return io.BytesIO()

    handler = handler_cls.__new__(handler_cls)
    handler.request = _FakeConn()
    handler.setup()
    assert 15.0 in timeouts_set

    # Verify do_POST responds 408 cleanly when rfile.read times out.
    errors: list[int] = []

    class _SlowRfile:
        def read(self, _length: int) -> bytes:
            raise socket.timeout("timed out")

    handler.path = "/whatsapp/webhook"
    handler.client_address = ("127.0.0.1", 55555)
    headers = Message()
    headers["Content-Length"] = "128"
    handler.headers = headers
    handler.rfile = _SlowRfile()
    handler.send_error = lambda code, *_a, **_kw: errors.append(int(code))
    handler.do_POST()
    assert errors == [408]
    assert handler.close_connection is True


# ---------------------------------------------------------------------------
# 10. pdf.py offloads blocking work via asyncio.to_thread
# ---------------------------------------------------------------------------


def test_pdf_tools_offload_extraction_and_rendering_to_worker_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools import pdf as pdf_mod

    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

    main_tid = threading.get_ident()
    seen_tids: dict[str, int] = {}

    text_tool = pdf_mod.ExtractPdfTextTool(allowed_dir=tmp_path)

    def _fake_read_pdf_text(*, pdf_path: Path, start_index: int, pages_limit: int):
        del pdf_path, start_index, pages_limit
        seen_tids["text"] = threading.get_ident()
        return ("hello pdf", 1, 1, "fake")

    monkeypatch.setattr(text_tool, "_read_pdf_text", _fake_read_pdf_text)
    out_text = json.loads(asyncio.run(text_tool.execute(path=str(pdf_file))))
    assert out_text["text"] == "hello pdf"
    assert seen_tids["text"] != main_tid

    def _fake_ocr_extract(*_args: Any, **_kwargs: Any):
        seen_tids["ocr"] = threading.get_ident()
        return ("ocr text", 1, 1, "ocr")

    monkeypatch.setattr(pdf_mod, "service_extract_pdf_text", _fake_ocr_extract)
    out_ocr = json.loads(
        asyncio.run(text_tool.execute(path=str(pdf_file), ocr_fallback=True))
    )
    assert out_ocr["text"] == "ocr text"
    assert seen_tids["ocr"] != main_tid

    img_tool = pdf_mod.ExtractPdfImagesTool(allowed_dir=tmp_path)

    def _fake_render_images(**kwargs: Any):
        del kwargs
        seen_tids["images"] = threading.get_ident()
        return ([str(tmp_path / "p1.png")], 1)

    monkeypatch.setattr(img_tool, "_render_pdf_images", _fake_render_images)
    out_img = json.loads(asyncio.run(img_tool.execute(path=str(pdf_file))))
    assert out_img["pages_rendered"] == 1
    assert seen_tids["images"] != main_tid


# ---------------------------------------------------------------------------
# 11. behavior_agent.py no import-time load_dotenv + Gemini poll FAILED/timeout
# ---------------------------------------------------------------------------


def test_behavior_agent_no_import_time_dotenv_and_gemini_poll_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.agents import behavior_agent

    # Importing behavior_agent in a fresh interpreter with .env in cwd must NOT load .env.
    dotenv_dir = tmp_path / "dotenv_cwd"
    dotenv_dir.mkdir()
    (dotenv_dir / ".env").write_text(
        "ANNOLID_WAVE2C_IMPORT_PROBE=should_not_load\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("ANNOLID_WAVE2C_IMPORT_PROBE", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, annolid.agents.behavior_agent; "
            "print(os.environ.get('ANNOLID_WAVE2C_IMPORT_PROBE', 'ABSENT'))",
        ],
        cwd=str(dotenv_dir),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert proc.stdout.strip().splitlines()[-1] == "ABSENT"

    # initialize_agent invokes _load_runtime_dotenv at runtime.
    dotenv_calls: list[bool] = []
    monkeypatch.setattr(
        behavior_agent, "load_dotenv", lambda: dotenv_calls.append(True)
    )
    monkeypatch.setattr(
        behavior_agent,
        "resolve_llm_config",
        lambda **_kw: SimpleNamespace(
            provider="openai", model="gpt-4o-mini", profile=None, api_key=None
        ),
    )
    monkeypatch.setattr(behavior_agent, "ensure_provider_env", lambda _cfg: None)
    behavior_agent.initialize_agent()
    assert dotenv_calls == [True]

    # Gemini poll loop fails fast on FAILED state.
    failed_file = SimpleNamespace(
        name="files/bad1",
        state=SimpleNamespace(name="FAILED"),
        error="invalid codec",
    )
    with pytest.raises(RuntimeError, match="processing failed"):
        behavior_agent._wait_for_gemini_video_file(  # noqa: SLF001
            failed_file,
            fetch_file=lambda _name: failed_file,
            timeout_s=5.0,
            poll_interval_s=0.0,
        )

    # Gemini poll loop raises TimeoutError when stuck in PROCESSING.
    processing_file = SimpleNamespace(
        name="files/slow1",
        state=SimpleNamespace(name="PROCESSING"),
    )
    now = {"t": 100.0}

    def _fake_monotonic() -> float:
        return now["t"]

    def _fake_sleep(seconds: float) -> None:
        now["t"] += seconds

    monkeypatch.setattr(behavior_agent.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(behavior_agent.time, "sleep", _fake_sleep)
    with pytest.raises(TimeoutError, match="Timed out waiting for Gemini video"):
        behavior_agent._wait_for_gemini_video_file(  # noqa: SLF001
            processing_file,
            fetch_file=lambda _name: processing_file,
            timeout_s=4.0,
            poll_interval_s=1.0,
        )


# ---------------------------------------------------------------------------
# 12. coding_agent/agent.py Gemini system prompt & AST import validation
# ---------------------------------------------------------------------------


def test_coding_agent_gemini_passes_history_loader_and_uses_ast_import_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.agents.coding_agent.agent as coding_agent_mod
    from annolid.domain.behavior_agent import TaskPlan

    # AST validation accepts comments/strings containing "from " and "import ".
    valid_with_words = (
        "# Derived from segment counts; import summary metadata\n"
        "def run(inputs):\n"
        '    note = "computed from inputs without import statements"\n'
        "    return {\n"
        "        'status': 'ok',\n"
        "        'assay_type': str(inputs.get('assay_type', 'unknown')),\n"
        "        'artifact_count': int(inputs.get('artifact_count', 0)),\n"
        "        'segment_count': int(inputs.get('segment_count', 0)),\n"
        "        'note': note,\n"
        "    }\n"
    )
    coding_agent_mod.AnalysisCodingAgent._validate_generated_code(valid_with_words)  # noqa: SLF001

    # Actual imports and __import__ remain blocked.
    for forbidden in (
        "import os\ndef run(inputs):\n    return {'status': 'ok'}\n",
        "from math import sqrt\ndef run(inputs):\n    return {'status': 'ok'}\n",
        "def run(inputs):\n    __import__('os')\n    return {'status': 'ok'}\n",
    ):
        with pytest.raises(ValueError, match="imports"):
            coding_agent_mod.AnalysisCodingAgent._validate_generated_code(forbidden)  # noqa: SLF001

    # Gemini branch forwards load_history_messages (the ACP system prompt).
    gemini_calls: list[dict[str, Any]] = []

    def _fake_invoke_gemini(**kwargs: Any):
        gemini_calls.append(dict(kwargs))
        history = kwargs["load_history_messages"]()
        assert history and history[0]["role"] == "system"
        assert "run(inputs)" in history[0]["content"]
        return kwargs["prompt"], valid_with_words

    monkeypatch.setattr(
        coding_agent_mod,
        "resolve_llm_config",
        lambda **_kw: SimpleNamespace(
            provider="gemini", model="gemini-2.5-flash", profile=None, params={}
        ),
    )
    monkeypatch.setattr(coding_agent_mod, "ensure_provider_env", lambda _cfg: None)
    monkeypatch.setattr(
        coding_agent_mod, "provider_kind", lambda _settings, _provider: "gemini"
    )
    monkeypatch.setattr(coding_agent_mod, "dependency_error_for_kind", lambda _k: None)

    agent = coding_agent_mod.AnalysisCodingAgent(
        settings={"gemini": {"api_key": "fake"}},
        invoke_gemini=_fake_invoke_gemini,
    )
    result = agent.run(
        plan=TaskPlan(assay_type="open_field"), artifacts=[], segments=[]
    )
    assert len(gemini_calls) == 1
    assert callable(gemini_calls[0].get("load_history_messages"))
    assert result.evidence[0]["generation_mode"] == "annolid_bot_provider"
    assert result.execution_output["status"] == "ok"
