"""Wave 3B regression tests for Agent, Colab, and Realtime fixes & refactors."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import stat
import sys
import threading
import time
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import yaml

import annolid.core.agent as agent_pkg
from annolid.colab.models import normalize_accelerator
from annolid.colab.notebooks import generate_job_notebook
from annolid.colab.packaging import build_remote_runner_script
from annolid.colab.runner_snippets import (
    SNIPPET_ENSURE_YOLO_LABELME_QT,
    SNIPPET_FILTER_SUPPORTED_CLI_FLAGS,
    SNIPPET_NORMALIZE_YOLO_YAML,
    SNIPPET_PACKAGE_OUTPUT_DIR,
    SNIPPET_SAFE_EXTRACT_ZIP,
)
from annolid.core.agent.channels.whatsapp_python_bridge import (
    WhatsAppPythonBridge,
    _PlaywrightWhatsAppProvider,
)
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.mcp_manager import MCPConnectionManager
from annolid.core.agent.providers.background_chat import (
    dependency_error_for_kind,
    run_gemini_chat,
)
from annolid.core.agent.tools.calendar import GoogleCalendarTool
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.google_auth import GoogleOAuthHelper
from annolid.core.agent.tools.google_drive import GoogleDriveTool
from annolid.realtime.mediapipe_engine import MediaPipeEngine
from annolid.utils.llm_settings import default_settings


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))


# ---------------------------------------------------------------------------
# 1. annolid.core.agent.__init__ lazy export mapping refactor
# ---------------------------------------------------------------------------


def test_core_agent_init_exports_mapping_and_lazy_getattr() -> None:
    assert agent_pkg.__all__ == sorted(agent_pkg._EXPORTS.keys())
    assert len(agent_pkg.__all__) == 86

    # Representative symbols across submodules resolve lazily and match direct imports.
    from annolid.core.agent.bus import MessageBus
    from annolid.core.agent.config import AgentConfig
    from annolid.core.agent.cron import CronService
    from annolid.core.agent.loop import AgentLoop as DirectAgentLoop
    from annolid.core.agent.track_store import TrackStore

    assert agent_pkg.AgentLoop is DirectAgentLoop
    assert agent_pkg.MessageBus is MessageBus
    assert agent_pkg.AgentConfig is AgentConfig
    assert agent_pkg.CronService is CronService
    assert agent_pkg.TrackStore is TrackStore

    dir_names = dir(agent_pkg)
    for name in agent_pkg.__all__:
        assert name in dir_names

    with pytest.raises(AttributeError):
        _ = agent_pkg.NonExistentAgentSymbolXYZ


# ---------------------------------------------------------------------------
# 2. MCPConnectionManager extraction & AgentLoop 3 bug fixes
# ---------------------------------------------------------------------------


class _StubTool(FunctionTool):
    def __init__(self, tool_name: str) -> None:
        self._name = tool_name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "stub tool"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        del kwargs
        return "ok"


def test_mcp_connection_manager_refcounting_cancellation_and_loop_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.tools.mcp as mcp_mod

    async def _run() -> None:
        reg = FunctionToolRegistry()
        cache_invalidations = {"count": 0}
        mgr = MCPConnectionManager(
            mcp_servers={"remote": {"url": "http://127.0.0.1:8123/mcp"}},
            tools=reg,
            on_tools_changed=lambda: cache_invalidations.__setitem__(
                "count", cache_invalidations["count"] + 1
            ),
        )

        # BaseException (CancelledError) during connect cleans up stack, tools, and ref_count.
        closed_callbacks: list[str] = []

        async def _cancel_connect(_servers: Any, tools: Any, stack: Any) -> None:
            stack.callback(lambda: closed_callbacks.append("closed"))
            tools.register(_StubTool("mcp_partial"))
            raise asyncio.CancelledError()

        monkeypatch.setattr(mcp_mod, "connect_mcp_servers", _cancel_connect)
        with pytest.raises(asyncio.CancelledError):
            await mgr.connect()
        assert mgr.stack is None
        assert mgr.connected is False
        assert mgr.connecting is False
        assert mgr.ref_count == 0
        assert closed_callbacks == ["closed"]
        assert not reg.has("mcp_partial")

        # Shared ref-counting keeps tools registered until last disconnect.
        connect_calls = {"n": 0}

        async def _ok_connect(_servers: Any, tools: Any, stack: Any) -> None:
            connect_calls["n"] += 1
            stack.callback(lambda: closed_callbacks.append("ok_closed"))
            tools.register(_StubTool("mcp_shared"))

        monkeypatch.setattr(mcp_mod, "connect_mcp_servers", _ok_connect)
        await mgr.connect()
        await mgr.connect()
        assert connect_calls["n"] == 1
        assert mgr.ref_count == 2
        assert reg.has("mcp_shared")

        await mgr.disconnect()
        assert mgr.ref_count == 1
        assert mgr.connected is True
        assert reg.has("mcp_shared")

        await mgr.disconnect()
        assert mgr.ref_count == 0
        assert mgr.connected is False
        assert mgr.stack is None
        assert not reg.has("mcp_shared")
        assert closed_callbacks[-1] == "ok_closed"
        assert cache_invalidations["count"] >= 2

        # AgentLoop exposes backward-compatible private attributes & methods.
        loop_reg = FunctionToolRegistry()

        async def _fake_llm(*_a: Any, **_kw: Any) -> Mapping[str, Any]:
            return {"content": "ok"}

        loop = AgentLoop(
            tools=loop_reg,
            llm_callable=_fake_llm,
            model="fake",
            workspace=str(tmp_path),
            mcp_servers={"remote": {"url": "http://127.0.0.1:8123/mcp"}},
        )
        await loop._connect_mcp()
        assert loop._mcp_connected is True
        assert loop._mcp_stack is not None
        assert loop._mcp_ref_count == 1
        assert loop_reg.has("mcp_shared")
        await loop._disconnect_mcp()
        assert loop._mcp_connected is False
        assert loop._mcp_stack is None
        assert loop._mcp_ref_count == 0
        assert not loop_reg.has("mcp_shared")

    asyncio.run(_run())


def test_swarm_role_parsing_prioritizes_explicit_and_ignores_single_parenthetical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Single-word parenthetical must NOT spawn a 1-agent swarm named "urgent".
    assert AgentLoop._parse_swarm_roles("Fix bug (urgent)") == [
        "Planner",
        "Researcher",
        "Coder",
        "Reviewer",
    ]
    # Explicit "specialized agents (...)" wins over an earlier parenthetical.
    assert AgentLoop._parse_swarm_roles(
        "Fix bug (urgent) with specialized agents (Outliner, Writer, Reviewer)"
    ) == ["Outliner", "Writer", "Reviewer"]
    # Explicit "agents: ..." wins over an earlier parenthetical.
    assert AgentLoop._parse_swarm_roles("Fix bug (v2)\nagents: Security, Reviewer") == [
        "Security",
        "Reviewer",
    ]
    # Generic parenthetical fallback works when >= 2 comma/x-separated roles are listed.
    assert AgentLoop._parse_swarm_roles("Audit repo (Architect, Coder)") == [
        "Architect",
        "Coder",
    ]
    assert AgentLoop._parse_swarm_roles("Audit repo (Researcher x Reviewer)") == [
        "Researcher",
        "Reviewer",
    ]
    # Explicit agents argument overrides task parsing.
    assert AgentLoop._parse_swarm_roles("Fix bug (urgent)", agents=["Solo"]) == ["Solo"]

    # Verify _create_swarm_manager_and_run registers the parsed roles on SwarmManager.
    registered_roles: list[str] = []

    class _FakeSwarmManager:
        def register_agent(self, agent: Any) -> None:
            registered_roles.append(agent.role)

        async def run_swarm(self, task: str, max_turns: int = 8) -> str:
            del task, max_turns
            return "swarm-ok"

    import annolid.core.agent.swarm as swarm_mod

    monkeypatch.setattr(swarm_mod, "SwarmManager", _FakeSwarmManager)

    async def _fake_llm(*_a: Any, **_kw: Any) -> Mapping[str, Any]:
        return {"content": "done"}

    loop = AgentLoop(
        tools=FunctionToolRegistry(),
        llm_callable=_fake_llm,
        model="fake",
        workspace=str(tmp_path),
    )
    out = asyncio.run(loop._create_swarm_manager_and_run("Fix bug (urgent)"))
    assert out == "swarm-ok"
    assert registered_roles == ["Planner", "Researcher", "Coder", "Reviewer"]


def test_agent_loop_schedule_progress_tracks_background_tasks(tmp_path: Path) -> None:
    gate = asyncio.Event()
    observed_in_flight: list[int] = []
    progress_seen: list[str] = []

    async def _on_progress(text: str) -> None:
        progress_seen.append(text)
        await gate.wait()

    async def _fake_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Optional[Any] = None,
    ) -> Mapping[str, Any]:
        del messages, tools, model
        if callable(on_token):
            on_token("<think>analyzing step</think>")
        await asyncio.sleep(0)
        observed_in_flight.append(len(loop._background_tasks))
        gate.set()
        return {"content": "<think>analyzing step</think>\nFinal result."}

    loop = AgentLoop(
        tools=FunctionToolRegistry(),
        llm_callable=_fake_llm,
        model="fake",
        workspace=str(tmp_path),
    )

    async def _run() -> None:
        res = await loop.run("hello", on_progress=_on_progress, use_memory=False)
        assert res.content == "Final result."
        # Allow scheduled progress tasks to complete and invoke discard callback.
        if loop._background_tasks:
            await asyncio.gather(*list(loop._background_tasks))
        assert observed_in_flight and observed_in_flight[0] >= 1
        assert len(loop._background_tasks) == 0
        assert any("analyzing step" in item for item in progress_seen)

    asyncio.run(_run())


def test_agent_loop_swarm_visualizer_final_update_on_normal_and_max_iter_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    visualizer_calls: list[tuple[str, str, str, dict[str, Any]]] = []

    async def _normal_llm(*_a: Any, **_kw: Any) -> Mapping[str, Any]:
        return {
            "content": "<think>plan carefully</think>\nFinal swarm answer",
            "tool_calls": [],
        }

    loop = AgentLoop(
        tools=FunctionToolRegistry(),
        llm_callable=_normal_llm,
        model="fake",
        workspace=str(tmp_path),
    )
    monkeypatch.setattr(
        loop,
        "_notify_swarm_visualizer",
        lambda node_id, status, label, **kwargs: visualizer_calls.append(
            (node_id, status, label, kwargs)
        ),
    )

    res = asyncio.run(
        loop.run("summarize", session_id="swarm:Researcher", use_memory=False)
    )
    assert res.content == "Final swarm answer"
    final_calls = [c for c in visualizer_calls if c[3].get("context") == "final"]
    assert len(final_calls) == 1
    node_id, status, _label, kwargs = final_calls[0]
    assert node_id == "researcher"
    assert status == "idle"
    assert kwargs["thinking"] == "plan carefully"
    assert kwargs["output"] == "Final swarm answer"

    # Also verify loop-exit path (max_iterations).
    visualizer_calls.clear()
    reg = FunctionToolRegistry()
    reg.register(_StubTool("ping"))

    async def _looping_llm(*_a: Any, **_kw: Any) -> Mapping[str, Any]:
        return {
            "content": "<think>still checking</think>",
            "tool_calls": [{"id": "c1", "name": "ping", "arguments": {}}],
        }

    loop_max = AgentLoop(
        tools=reg,
        llm_callable=_looping_llm,
        model="fake",
        max_iterations=1,
        workspace=str(tmp_path),
    )
    monkeypatch.setattr(
        loop_max,
        "_notify_swarm_visualizer",
        lambda node_id, status, label, **kwargs: visualizer_calls.append(
            (node_id, status, label, kwargs)
        ),
    )
    res_max = asyncio.run(
        loop_max.run("keep going", session_id="swarm:Coder", use_memory=False)
    )
    assert res_max.stopped_reason == "max_iterations"
    final_max = [c for c in visualizer_calls if c[3].get("context") == "final"]
    assert len(final_max) == 1
    assert final_max[0][0] == "coder"
    assert final_max[0][3]["thinking"] == "still checking"
    assert "maximum number of iterations" in final_max[0][3]["output"]


# ---------------------------------------------------------------------------
# 3. Thread-safe GoogleDriveTool & GoogleCalendarTool service caching
# ---------------------------------------------------------------------------


def test_google_drive_and_calendar_thread_local_service_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds_path = tmp_path / "creds.json"
    token_path = tmp_path / "token.json"
    creds_path.write_text('{"installed": {}}', encoding="utf-8")
    token_path.write_text('{"token": "v1"}', encoding="utf-8")

    monkeypatch.setattr(
        GoogleOAuthHelper,
        "get_credentials",
        classmethod(lambda cls, **_kw: object()),
    )

    built_services: list[tuple[str, int, object]] = []

    def _fake_build(api: str, version: str, *, credentials: Any, cache_discovery: bool):
        del version, credentials, cache_discovery
        tid = threading.get_ident()
        svc = types.SimpleNamespace(api=api, thread_id=tid, token=object())
        built_services.append((api, tid, svc))
        return svc

    fake_discovery = types.ModuleType("googleapiclient.discovery")
    fake_discovery.build = _fake_build  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("googleapiclient")
    fake_pkg.discovery = fake_discovery  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "googleapiclient", fake_pkg)
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", fake_discovery)

    drive_tool = GoogleDriveTool(
        credentials_file=str(creds_path),
        token_file=str(token_path),
    )
    cal_tool = GoogleCalendarTool(
        credentials_file=str(creds_path),
        token_file=str(token_path),
    )
    monkeypatch.setattr(
        cal_tool,
        "_import_google_modules",
        lambda: (None, None, None, _fake_build),
    )

    # Different threads get distinct Resource instances; same thread reuses cache.
    with ThreadPoolExecutor(max_workers=2) as pool:
        b2 = threading.Barrier(2)

        def _fetch_concurrent(tool: Any) -> Any:
            b2.wait(timeout=5)
            first = tool._get_service()
            second = tool._get_service()
            assert first is second
            return first

        f_a = pool.submit(_fetch_concurrent, drive_tool)
        f_b = pool.submit(_fetch_concurrent, drive_tool)
        svc_a, svc_b = f_a.result(timeout=10), f_b.result(timeout=10)
        assert svc_a is not svc_b
        assert svc_a.thread_id != svc_b.thread_id

        b3 = threading.Barrier(2)

        def _fetch_cal() -> Any:
            b3.wait(timeout=5)
            first = cal_tool._get_service()
            second = cal_tool._get_service()
            assert first is second
            return first

        fc_a = pool.submit(_fetch_cal)
        fc_b = pool.submit(_fetch_cal)
        cal_a, cal_b = fc_a.result(timeout=10), fc_b.result(timeout=10)
        assert cal_a is not cal_b
        assert cal_a.thread_id != cal_b.thread_id

    # Updating token file invalidates cached service on the current thread.
    before_refresh = drive_tool._get_service()
    token_path.write_text('{"token": "v2-refreshed-longer"}', encoding="utf-8")
    os.utime(token_path, ns=(time.time_ns() + 10_000_000, time.time_ns() + 10_000_000))
    after_refresh = drive_tool._get_service()
    assert after_refresh is not before_refresh

    # execute() builds and uses the service on the SAME worker thread.
    used_threads: list[tuple[int, int]] = []

    class _ThreadCheckedDrive:
        def __init__(self, created_tid: int) -> None:
            self.created_tid = created_tid

        def files(self):
            class _ListReq:
                def __init__(self, tid: int) -> None:
                    self._tid = tid

                def list(self, **_kw: Any):
                    return self

                def execute(self) -> dict[str, Any]:
                    used_threads.append((self._tid, threading.get_ident()))
                    return {"files": []}

            return _ListReq(self.created_tid)

    monkeypatch.setattr(
        fake_discovery,
        "build",
        lambda *_a, **_kw: _ThreadCheckedDrive(threading.get_ident()),
    )
    drive_exec_tool = GoogleDriveTool(
        credentials_file=str(creds_path),
        token_file=str(token_path),
    )

    async def _run_concurrent_exec() -> None:
        outs = await asyncio.gather(
            drive_exec_tool.execute(action="list_files"),
            drive_exec_tool.execute(action="list_files"),
            drive_exec_tool.execute(action="list_files"),
        )
        assert all('"files"' in out for out in outs)

    asyncio.run(_run_concurrent_exec())
    assert len(used_threads) == 3
    assert all(created == used for created, used in used_threads)

    # _service override compatibility works across both Drive and Calendar tools.
    fake_override = object()
    drive_tool._service = fake_override
    cal_tool._service = fake_override
    assert drive_tool._get_service() is fake_override
    assert cal_tool._get_service() is fake_override


# ---------------------------------------------------------------------------
# 4. WhatsAppPythonBridge target routing & auth handshake timeout
# ---------------------------------------------------------------------------


def test_whatsapp_provider_handles_group_jids_and_rejects_unknown_targets() -> None:
    async def _run() -> None:
        provider = _PlaywrightWhatsAppProvider(
            session_dir="~/.annolid/whatsapp-web-session",
            headless=True,
            on_event=AsyncMock(),
        )
        page = MagicMock()
        page.goto = AsyncMock()
        page.wait_for_selector = AsyncMock(return_value="COMPOSER")
        page.evaluate = AsyncMock(return_value=False)
        provider._page = page

        # Group JID when NOT currently active must raise cleanly and NEVER call send?phone=...
        with pytest.raises(ValueError, match="group JID"):
            await provider._ensure_chat_open("120363012345678901@g.us")
        assert not page.goto.called

        # Non-numeric unknown targets and empty targets must raise instead of sending to active chat.
        for bad_target in ("", "   ", "Alice", "user123", "15551234567@lid"):
            with pytest.raises(ValueError):
                await provider._ensure_chat_open(bad_target)
        assert not page.goto.called

        # Group JID when active DOM confirms the matching group JID succeeds without send?phone=
        async def _eval_group_open(script: str, *args: Any) -> Any:
            if args and args[0] == "120363012345678901@g.us":
                return True
            return "Lab Group"

        page.evaluate = AsyncMock(side_effect=_eval_group_open)
        composer = await provider._ensure_chat_open("120363012345678901@g.us")
        assert composer == "COMPOSER"
        assert not page.goto.called

        # Valid numeric phone number and individual JID navigate to send?phone=...
        page.evaluate = AsyncMock(return_value="Contact")
        composer_num = await provider._ensure_chat_open("+1 (555) 123-4567")
        assert composer_num == "COMPOSER"
        page.goto.assert_called_with(
            "https://web.whatsapp.com/send?phone=15551234567",
            wait_until="domcontentloaded",
        )
        page.goto.reset_mock()
        composer_jid = await provider._ensure_chat_open("15559876543@s.whatsapp.net")
        assert composer_jid == "COMPOSER"
        page.goto.assert_called_with(
            "https://web.whatsapp.com/send?phone=15559876543",
            wait_until="domcontentloaded",
        )

    asyncio.run(_run())


def test_whatsapp_python_bridge_auth_handshake_timeout() -> None:
    class _HangingWS:
        def __init__(self, *, trickle_garbage: bool = False) -> None:
            self._trickle_garbage = trickle_garbage
            self.sent: list[str] = []
            self.closed: tuple[int, str] | None = None

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            if self._trickle_garbage:
                await asyncio.sleep(0.03)
                return "not-json"
            await asyncio.sleep(5.0)
            return ""

        async def send(self, payload: str) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed = (code, reason)

    async def _run() -> None:
        bridge = WhatsAppPythonBridge(token="secret-token", auth_timeout_s=0.06)
        bridge._provider_started = True
        bridge._recent_events = [{"type": "qr", "qr": "SECRET"}]

        idle_ws = _HangingWS(trickle_garbage=False)
        await bridge._on_client(idle_ws)
        assert idle_ws.closed == (4008, "Auth timeout")
        assert idle_ws.sent == []
        assert idle_ws not in bridge._clients

        trickle_ws = _HangingWS(trickle_garbage=True)
        await bridge._on_client(trickle_ws)
        assert trickle_ws.closed == (4008, "Auth timeout")
        assert trickle_ws.sent == []
        assert trickle_ws not in bridge._clients

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. background_chat.py: Gemini dependency alignment & legacy branch
# ---------------------------------------------------------------------------


def test_dependency_error_for_kind_gemini_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_specs(available: set[str]):
        def _find_spec(name: str):
            if name in available:
                return object()
            if name.startswith("google.") and "google" not in available:
                raise ModuleNotFoundError("No module named 'google'")
            return None

        monkeypatch.setattr(importlib.util, "find_spec", _find_spec)

    # Accepts openai alone (OpenAI-compat endpoint)
    _mock_specs({"openai"})
    assert dependency_error_for_kind("gemini") is None
    assert dependency_error_for_kind("gemini", reasoning_effort="high") is None

    # Accepts google.genai alone
    _mock_specs({"google", "google.genai"})
    assert dependency_error_for_kind("gemini") is None

    # Accepts google.generativeai alone for default mode, rejects when reasoning_effort requires openai
    _mock_specs({"google", "google.generativeai"})
    assert dependency_error_for_kind("gemini") is None
    err_effort = dependency_error_for_kind("gemini", reasoning_effort="xhigh")
    assert err_effort is not None and "openai" in err_effort.lower()

    # None installed -> clear error mentioning openai and google SDKs
    _mock_specs(set())
    err_none = dependency_error_for_kind("gemini")
    assert err_none is not None
    assert "openai" in err_none.lower()


def test_run_gemini_chat_legacy_branch_uses_history_max_tokens_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeGenerativeModel:
        def __init__(self, model_name: str, system_instruction: str = "") -> None:
            captured["model_name"] = model_name
            captured["system_instruction"] = system_instruction

        def generate_content(
            self,
            content: Any,
            generation_config: Any = None,
            request_options: Any = None,
        ) -> Any:
            captured["content"] = content
            captured["generation_config"] = generation_config
            captured["request_options"] = request_options
            return types.SimpleNamespace(text="Legacy Gemini reply")

    fake_genai = types.ModuleType("google.generativeai")
    fake_genai.configure = lambda **kw: captured.setdefault("configured", kw)  # type: ignore[attr-defined]
    fake_genai.GenerativeModel = _FakeGenerativeModel  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.generativeai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)

    settings = default_settings()
    settings["gemini"]["api_key"] = "fake-gem-key"
    settings["gemini"]["reasoning_effort"] = ""

    prompt, reply = run_gemini_chat(
        prompt="Follow-up question",
        image_path="",
        model="gemini-2.0-flash",
        provider_name="gemini",
        settings=settings,
        load_history_messages=lambda: [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
        ],
        max_tokens=321,
        timeout_s=5.0,
    )
    assert prompt == "Follow-up question"
    assert reply == "Legacy Gemini reply"
    assert captured["system_instruction"] == "Be concise."
    assert captured["generation_config"] == {"max_output_tokens": 321}
    assert captured["request_options"] == {"timeout": 5.0}
    assert captured["content"] == [
        {"role": "user", "parts": ["First question"]},
        {"role": "model", "parts": ["First answer"]},
        {"role": "user", "parts": ["Follow-up question"]},
    ]

    # Verify timeout enforcement raises TimeoutError cleanly when generate_content hangs.
    class _SlowGenerativeModel:
        def __init__(self, model_name: str, **_kw: Any) -> None:
            del model_name

        def generate_content(self, content: Any, **_kw: Any) -> Any:
            del content
            time.sleep(0.5)
            return types.SimpleNamespace(text="late")

    fake_genai.GenerativeModel = _SlowGenerativeModel  # type: ignore[attr-defined]
    with pytest.raises(TimeoutError, match="timed out"):
        run_gemini_chat(
            prompt="Slow call",
            image_path="",
            model="gemini-2.0-flash",
            provider_name="gemini",
            settings=settings,
            timeout_s=0.05,
        )


# ---------------------------------------------------------------------------
# 6. Colab runner_snippets deduplication & normalize_accelerator fix
# ---------------------------------------------------------------------------


def test_colab_runner_snippets_behavior_and_shared_consumers(tmp_path: Path) -> None:
    ns: dict[str, Any] = {
        "Path": Path,
        "re": __import__("re"),
        "shutil": __import__("shutil"),
        "subprocess": __import__("subprocess"),
        "sys": sys,
        "zipfile": zipfile,
    }
    for snippet in (
        SNIPPET_SAFE_EXTRACT_ZIP,
        SNIPPET_NORMALIZE_YOLO_YAML,
        SNIPPET_FILTER_SUPPORTED_CLI_FLAGS,
        SNIPPET_ENSURE_YOLO_LABELME_QT,
        SNIPPET_PACKAGE_OUTPUT_DIR,
    ):
        exec(compile(snippet, "<runner_snippet>", "exec"), ns)

    # 1. safe_extract_zip extracts normal files, rejects zip-slip and symlink entries.
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("data.yaml", "path: .\ntrain: images/train\n")
        zf.writestr("images/train/a.jpg", b"img")
    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir()
    ns["safe_extract_zip"](good_zip, extracted_dir)
    assert (extracted_dir / "images" / "train" / "a.jpg").is_file()

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        ns["safe_extract_zip"](evil_zip, tmp_path / "dst_evil")

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        ns["safe_extract_zip"](symlink_zip, tmp_path / "dst_symlink")

    # 2. normalize_extracted_yolo_yaml_paths rewrites `path: .` -> absolute extracted dir.
    logs: list[str] = []
    ns["normalize_extracted_yolo_yaml_paths"](extracted_dir, log_fn=logs.append)
    rewritten = yaml.safe_load(
        (extracted_dir / "data.yaml").read_text(encoding="utf-8")
    )
    assert rewritten["path"] == str(extracted_dir.resolve())
    assert any("Resolved dataset YAML path" in line for line in logs)

    # 3. package_output_dir zips outputs and returns sorted relative paths.
    out_dir = tmp_path / "out"
    (out_dir / "sub").mkdir(parents=True)
    (out_dir / "b.txt").write_text("b", encoding="utf-8")
    (out_dir / "sub" / "a.txt").write_text("a", encoding="utf-8")
    out_zip = tmp_path / "bundle.zip"
    artifacts = ns["package_output_dir"](out_dir, out_zip)
    assert artifacts == ["b.txt", "sub/a.txt"]

    # 4. Both packaging.py script and notebooks.py cells embed the shared snippets and compile.
    script = build_remote_runner_script(
        job_id="j_snip",
        kind="train",
        model="yolo",
        install_spec="annolid",
        remote_job_root="/content/annolid_jobs/j_snip",
        input_archive_remote_path="/content/annolid_jobs/j_snip/input.zip",
        remote_command=["annolid-run", "train", "yolo", "--data", "data.yaml"],
    )
    compile(script, "runner_script.py", "exec")
    for fn_name in (
        "def safe_extract_zip",
        "def normalize_extracted_yolo_yaml_paths",
        "def filter_supported_cli_flags",
        "def ensure_yolo_labelme_qt_bindings",
        "def package_output_dir",
    ):
        assert fn_name in script

    for use_drive in (True, False):
        nb = generate_job_notebook(
            job_id="j_nb",
            kind="predict",
            model="yolo_labelme",
            install_spec="annolid",
            accelerator="T4",
            remote_job_root="/content/annolid_jobs/j_nb",
            input_archive_name="input.zip",
            remote_command=[
                "annolid-run",
                "predict",
                "yolo_labelme",
                "--source",
                "v.mp4",
            ],
            use_drive=use_drive,
        )
        all_code = "\n".join(
            "".join(cell["source"])
            for cell in nb["cells"]
            if cell["cell_type"] == "code"
        )
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "nb_cell.py", "exec")
        for fn_name in (
            "def safe_extract_zip",
            "def normalize_extracted_yolo_yaml_paths",
            "def filter_supported_cli_flags",
            "def ensure_yolo_labelme_qt_bindings",
            "def package_output_dir",
        ):
            assert fn_name in all_code


def test_normalize_accelerator_aliases_and_unknown_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.colab.models as colab_models

    warnings: list[str] = []
    monkeypatch.setattr(
        colab_models.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else str(msg)),
    )
    assert normalize_accelerator("nvidia t4") == "T4"
    assert normalize_accelerator("Tesla T4") == "T4"
    assert normalize_accelerator("tpu-v5e") == "TPU_V5E1"
    assert normalize_accelerator("none") == "CPU"
    assert warnings == []

    unknown = normalize_accelerator("b200")
    assert unknown == "B200"
    assert any("Unrecognized Colab accelerator" in msg for msg in warnings)


# ---------------------------------------------------------------------------
# 7. MediaPipeEngine hand landmark guard & multi-face metadata preservation
# ---------------------------------------------------------------------------


def _make_fake_engine(engine_type: str, detect_result: Any) -> MediaPipeEngine:
    engine = object.__new__(MediaPipeEngine)
    engine.type = engine_type
    engine.names = {0: engine_type}
    engine.mp = types.SimpleNamespace(
        ImageFormat=types.SimpleNamespace(SRGB="SRGB"),
        Image=lambda **_kw: object(),
    )
    engine.detector = types.SimpleNamespace(detect=lambda _img: detect_result)
    return engine


def _lm(x: float, y: float, z: float = 0.0) -> Any:
    return types.SimpleNamespace(x=x, y=y, z=z, presence=1.0, visibility=1.0)


def _make_face_landmarks(
    *,
    iris_radius: float,
    gaze_offset_x: float,
) -> list[Any]:
    # 478 landmarks (indices 0..477) with realistic eye contour & iris positions.
    lms = [_lm(0.5, 0.5) for _ in range(478)]
    right_eye = [
        33,
        7,
        163,
        144,
        145,
        153,
        154,
        155,
        133,
        173,
        157,
        158,
        159,
        160,
        161,
        246,
    ]
    left_eye = [
        362,
        382,
        381,
        380,
        374,
        373,
        390,
        249,
        263,
        466,
        388,
        387,
        386,
        385,
        384,
        398,
    ]
    for i, idx in enumerate(right_eye):
        angle = 2 * np.pi * i / len(right_eye)
        lms[idx] = _lm(0.35 + 0.04 * np.cos(angle), 0.4 + 0.02 * np.sin(angle))
    for i, idx in enumerate(left_eye):
        angle = 2 * np.pi * i / len(left_eye)
        lms[idx] = _lm(0.65 + 0.04 * np.cos(angle), 0.4 + 0.02 * np.sin(angle))

    # Left iris: center 468, horiz 469/471, vert 470/472
    lms[468] = _lm(0.65 + gaze_offset_x, 0.4)
    lms[469] = _lm(0.65 - iris_radius, 0.4)
    lms[471] = _lm(0.65 + iris_radius, 0.4)
    lms[470] = _lm(0.65, 0.4 - iris_radius)
    lms[472] = _lm(0.65, 0.4 + iris_radius)

    # Right iris: center 473, horiz 474/476, vert 475/477
    lms[473] = _lm(0.35 + gaze_offset_x, 0.4)
    lms[474] = _lm(0.35 - iris_radius, 0.4)
    lms[476] = _lm(0.35 + iris_radius, 0.4)
    lms[475] = _lm(0.35, 0.4 - iris_radius)
    lms[477] = _lm(0.35, 0.4 + iris_radius)
    return lms


def test_mediapipe_engine_guards_short_hand_landmarks_and_preserves_multiface() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Short hand landmark list (< 9 landmarks) must not raise IndexError.
    short_hand = [_lm(0.1 * i, 0.2) for i in range(6)]
    full_hand = [_lm(0.1, 0.1) for _ in range(21)]
    full_hand[4] = _lm(0.2, 0.2, 0.0)
    full_hand[8] = _lm(0.21, 0.2, 0.0)
    hand_res = types.SimpleNamespace(
        hand_landmarks=[short_hand, full_hand],
        handedness=[],
    )
    hand_engine = _make_fake_engine("hands", hand_res)
    out_hands = hand_engine.process(frame)
    assert len(out_hands) == 1
    hands_meta = out_hands[0].metadata["hands"]
    assert len(hands_meta) == 2
    assert "pinch_score" not in hands_meta[0]
    assert "is_pinching" not in hands_meta[0]
    assert hands_meta[1]["is_pinching"] is True
    assert hands_meta[1]["pinch_score"] == pytest.approx(0.01, abs=1e-6)

    # 2. Multi-face preserves per-face distance & gaze AND keeps primary face 0 compatibility fields.
    face0 = _make_face_landmarks(iris_radius=0.02, gaze_offset_x=0.01)
    face1 = _make_face_landmarks(iris_radius=0.01, gaze_offset_x=-0.02)
    face_res = types.SimpleNamespace(face_landmarks=[face0, face1])
    face_engine = _make_fake_engine("face", face_res)
    out_faces = face_engine.process(frame)
    assert len(out_faces) == 1
    res = out_faces[0]
    assert len(res.metadata["faces"]) == 2
    assert len(res.metadata["distances_cm"]) == 2

    f0 = res.metadata["faces"][0]
    f1 = res.metadata["faces"][1]
    # Face 1 has half the iris pixel radius -> roughly twice the estimated distance.
    assert f0["distance_cm"] is not None
    assert f1["distance_cm"] is not None
    assert f1["distance_cm"] > f0["distance_cm"] * 1.5

    # Primary compatibility fields match face 0 (NOT overwritten by face 1!).
    assert res.distance_cm == pytest.approx(f0["distance_cm"])
    assert res.metadata["gaze_avg"] == f0["gaze_avg"]
    assert f0["gaze_avg"][0] > 0
    assert f1["gaze_avg"][0] < 0
