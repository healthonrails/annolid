from __future__ import annotations

import asyncio
import json
from pathlib import Path
import stat
import sys
from typing import Any, Dict, List
import urllib.request

import pytest

from annolid.core.agent.coding_harness import CodingHarnessManager
from annolid.core.agent.config.schema import ExternalAgentConfig, ToolsConfig
from annolid.core.agent.external_agents import (
    _parse_loopback_antigravity_server,
    canonicalize_external_agent_name,
    default_model_for_external_agent,
    discover_external_agents,
    pick_default_external_agent,
    run_external_agent_turn,
)
from annolid.core.agent.gui_backend.commands import prompt_may_need_tools
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.skills import AgentSkillsLoader
from annolid.core.agent.subagent import (
    RuntimeSessionRouter,
    SubagentManager,
    build_subagent_tools_registry,
)
from annolid.core.agent.tool_selector import (
    compile_tool_index,
    select_default_tool_definitions,
    select_relevant_tool_definitions,
)
from annolid.core.agent.tools.coding_harness import (
    CodingSessionAbortTool,
    CodingSessionCloseTool,
    CodingSessionListTool,
    CodingSessionPollTool,
    CodingSessionSendTool,
    CodingSessionStartTool,
    DelegateToAgentTool,
)
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
from annolid.core.agent.tools.policy import (
    TOOL_GROUPS,
    TOOL_PROFILE_BASE,
    classify_destructive_tool_call,
    resolve_allowed_tools,
)
from annolid.services.chat_provider_runtime import (
    chat_agent_loop_tool_timeout_seconds,
)


def _write_executable_py(path: Path, body: str) -> Path:
    script = f"#!{sys.executable}\n{body.lstrip()}"
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_canonicalize_and_default_models():
    assert canonicalize_external_agent_name("") == "codex_cli"
    assert canonicalize_external_agent_name("codex") == "codex_cli"
    assert canonicalize_external_agent_name("codex-cli") == "codex_cli"
    assert canonicalize_external_agent_name("agy") == "antigravity"
    assert canonicalize_external_agent_name("Google Antigravity") == "antigravity"
    assert canonicalize_external_agent_name("claude") == "claude_code"
    assert canonicalize_external_agent_name("claude-code") == "claude_code"
    assert canonicalize_external_agent_name("gemini") == "gemini_cli"
    assert canonicalize_external_agent_name("open-code") == "opencode"
    assert canonicalize_external_agent_name("auto") == "auto"
    assert (
        canonicalize_external_agent_name(
            "my_runner", custom_configs={"my_runner": {"cli_path": "/bin/echo"}}
        )
        == "my_runner"
    )

    assert default_model_for_external_agent("codex") == "codex-cli/gpt-5.1-codex"
    assert default_model_for_external_agent("antigravity") == ""
    assert (
        default_model_for_external_agent(
            "antigravity",
            custom_configs={
                "antigravity": ExternalAgentConfig(default_model="gemini-3-pro")
            },
        )
        == "gemini-3-pro"
    )


def test_tools_config_external_agents_round_trip():
    cfg = ToolsConfig.from_dict(
        {
            "external_agents": {
                "antigravity": {
                    "cli_path": "/opt/bin/agy",
                    "default_model": "gemini-3-pro",
                    "extra_args": ["--verbose"],
                },
                "custom_cli": {
                    "cli_path": "/opt/bin/custom",
                    "args_template": ["--prompt", "{prompt}", "--cwd", "{workspace}"],
                    "enabled": False,
                },
            }
        }
    )
    assert cfg.external_agents["antigravity"].cli_path == "/opt/bin/agy"
    assert cfg.external_agents["antigravity"].default_model == "gemini-3-pro"
    assert cfg.external_agents["antigravity"].extra_args == ["--verbose"]
    assert cfg.external_agents["custom_cli"].enabled is False
    assert cfg.external_agents["custom_cli"].args_template == [
        "--prompt",
        "{prompt}",
        "--cwd",
        "{workspace}",
    ]
    serialized = cfg.to_dict()
    assert serialized["external_agents"]["antigravity"]["cli_path"] == "/opt/bin/agy"
    assert serialized["external_agents"]["custom_cli"]["enabled"] is False


def test_discover_and_pick_external_agents_respects_overrides_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)
    monkeypatch.setattr(
        "annolid.core.agent.external_agents.shutil.which", lambda _: None
    )
    monkeypatch.setattr(
        "annolid.core.agent.external_agents._STANDARD_USER_BIN_DIRS", ()
    )

    fake_agy = _write_executable_py(tmp_path / "agy", "print('ok')\n")
    fake_claude = _write_executable_py(tmp_path / "claude", "print('ok')\n")
    custom_configs = {
        "antigravity": ExternalAgentConfig(cli_path=str(fake_agy)),
        "claude_code": ExternalAgentConfig(cli_path=str(fake_claude)),
        "codex_cli": ExternalAgentConfig(enabled=False),
    }

    rows = discover_external_agents(custom_configs=custom_configs)
    by_name = {row["name"]: row for row in rows}
    assert "codex_cli" not in by_name
    assert by_name["antigravity"]["available"] is True
    assert by_name["antigravity"]["transport"] == "cli"
    assert by_name["claude_code"]["available"] is True
    assert by_name["gemini_cli"]["available"] is False

    picked = pick_default_external_agent(custom_configs=custom_configs)
    assert picked is not None
    assert picked["name"] == "antigravity"

    with pytest.raises(RuntimeError, match="disabled"):
        run_external_agent_turn(
            prompt="review code",
            provider_name="codex",
            settings={"external_agents": custom_configs},
            workdir=str(tmp_path),
        )


def test_run_external_agent_antigravity_cli_real_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    ws.mkdir()
    capture_file = tmp_path / "agy_capture.json"
    fake_agy = _write_executable_py(
        tmp_path / "fake_agy",
        f"""
import json, os, sys
payload = {{
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "agent_env": os.environ.get("ANNOLID_DELEGATED_AGENT", ""),
}}
with open({str(capture_file)!r}, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
print(json.dumps({{"response": "Antigravity review complete", "conversation_id": "conv-42"}}))
""",
    )
    custom_configs = {
        "antigravity": ExternalAgentConfig(cli_path=str(fake_agy)),
    }

    _, reply = run_external_agent_turn(
        prompt="Inspect parser.py for edge cases.",
        provider_name="agy",
        settings={
            "external_agents": custom_configs,
            "antigravity": {"sandbox": "read-only"},
        },
        workdir=str(ws),
        timeout_s=30.0,
    )
    assert reply == "Antigravity review complete"
    captured = json.loads(capture_file.read_text(encoding="utf-8"))
    assert captured["cwd"] == str(ws.resolve())
    assert captured["agent_env"] == "antigravity"
    argv = captured["argv"]
    assert "-p" in argv
    assert "--output-format" in argv and "json" in argv
    assert "--add-dir" in argv and str(ws.resolve()) in argv
    assert "--sandbox" in argv
    assert "--dangerously-skip-permissions" not in argv

    _, reply_rw = run_external_agent_turn(
        prompt="Fix the bug in parser.py.",
        provider_name="antigravity",
        model="gemini-3-pro",
        settings={
            "external_agents": custom_configs,
            "antigravity": {"sandbox": "workspace-write"},
        },
        workdir=str(ws),
        timeout_s=30.0,
    )
    assert reply_rw == "Antigravity review complete"
    captured_rw = json.loads(capture_file.read_text(encoding="utf-8"))
    argv_rw = captured_rw["argv"]
    assert "--dangerously-skip-permissions" in argv_rw
    assert "--sandbox" not in argv_rw
    assert "--model" in argv_rw and "gemini-3-pro" in argv_rw


def test_run_external_agent_antigravity_conversation_service_and_loopback_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        "annolid.core.agent.external_agents.shutil.which", lambda _: None
    )
    monkeypatch.setattr(
        "annolid.core.agent.external_agents._STANDARD_USER_BIN_DIRS", ()
    )

    # Non-loopback host must be rejected.
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "example.com:9000")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "csrf-secret")
    assert _parse_loopback_antigravity_server() == ("", "")

    # IPv6 loopback host must be formatted with brackets.
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "[::1]:8080")
    assert _parse_loopback_antigravity_server() == ("http://[::1]:8080", "csrf-secret")

    received: Dict[str, Any] = {}

    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self, _limit: int = -1) -> bytes:
            return self._payload

        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            _ = args

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float = 0.0):
            received.setdefault("calls", []).append(
                {
                    "url": req.full_url,
                    "timeout": timeout,
                    "headers": {k.lower(): v for k, v in req.header_items()},
                    "body": json.loads((req.data or b"{}").decode("utf-8")),
                }
            )
            if req.full_url.endswith("/CreateConversation"):
                return _FakeResponse(
                    json.dumps(
                        {
                            "conversation": {
                                "id": "conv-local-123",
                                "state": {"runState": "RUN_STATE_RUNNING"},
                            }
                        }
                    ).encode("utf-8")
                )
            if req.full_url.endswith("/GetConversation"):
                poll_idx = sum(
                    1
                    for c in received["calls"]
                    if c["url"].endswith("/GetConversation")
                )
                if poll_idx == 1:
                    return _FakeResponse(
                        json.dumps(
                            {
                                "id": "conv-local-123",
                                "state": {"runState": "RUN_STATE_RUNNING"},
                            }
                        ).encode("utf-8")
                    )
                return _FakeResponse(
                    json.dumps(
                        {
                            "id": "conv-local-123",
                            "state": {
                                "runState": "RUN_STATE_IDLE",
                                "summary": "Triaged parser test flake",
                            },
                        }
                    ).encode("utf-8")
                )
            raise AssertionError(f"Unexpected RPC URL: {req.full_url}")

    def _fake_build_opener(*handlers: Any) -> _FakeOpener:
        received["proxy_bypass"] = any(
            isinstance(h, urllib.request.ProxyHandler) and h.proxies == {}
            for h in handlers
        )
        return _FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:54321")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "csrf-secret")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    rows = discover_external_agents()
    agy_row = next(r for r in rows if r["name"] == "antigravity")
    assert agy_row["available"] is True
    assert agy_row["transport"] == "conversation_service"

    _, reply = run_external_agent_turn(
        prompt="Investigate test flake",
        provider_name="antigravity",
        workdir=str(tmp_path),
        timeout_s=15.0,
    )
    parsed = json.loads(reply)
    assert parsed["ok"] is True
    assert parsed["transport"] == "conversation_service"
    assert parsed["conversation_id"] == "conv-local-123"
    assert parsed["status"] == "completed"
    assert parsed["run_state"] == "RUN_STATE_IDLE"
    assert parsed["summary"] == "Triaged parser test flake"
    assert "sandbox_note" in parsed
    assert received["proxy_bypass"] is True
    create_call = received["calls"][0]
    assert (
        create_call["url"]
        == "http://127.0.0.1:54321/product.v1.ConversationService/CreateConversation"
    )
    assert create_call["headers"]["x-antigravity-csrf-token"] == "csrf-secret"
    assert create_call["headers"]["connect-protocol-version"] == "1"
    assert "Investigate test flake" in create_call["body"]["prompt"][0]["text"]
    assert any(
        c["url"].endswith("/GetConversation")
        and c["body"] == {"conversationId": "conv-local-123"}
        for c in received["calls"][1:]
    )


def test_run_external_agent_claude_code_resume_and_stale_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "ws"
    ws.mkdir()
    log_file = tmp_path / "claude_calls.jsonl"
    fake_claude = _write_executable_py(
        tmp_path / "fake_claude",
        f"""
import json, os, sys
argv = sys.argv[1:]
with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if "--resume" in argv:
    idx = argv.index("--resume")
    sid = argv[idx + 1]
    if sid == "cl-sess-1" and os.environ.get("CLAUDE_FAIL_OLD_RESUME") == "1":
        sys.stderr.write("session expired\\n")
        sys.exit(1)
    print(json.dumps({{"result": f"resumed:{{sid}}", "session_id": sid}}))
else:
    new_sid = "cl-sess-2" if os.environ.get("CLAUDE_FAIL_OLD_RESUME") == "1" else "cl-sess-1"
    print(json.dumps({{"result": f"fresh:{{new_sid}}", "session_id": new_sid}}))
""",
    )
    custom_configs = {"claude_code": ExternalAgentConfig(cli_path=str(fake_claude))}

    # Turn 1: fresh session persisted under tmp HOME
    _, r1 = run_external_agent_turn(
        prompt="Step 1",
        provider_name="claude",
        session_id="code_session_a",
        settings={
            "external_agents": custom_configs,
            "claude_code": {"sandbox": "read-only"},
        },
        workdir=str(ws),
    )
    assert r1 == "fresh:cl-sess-1"

    # Turn 2: stale resume fails once, auto-retries fresh and saves cl-sess-2
    monkeypatch.setenv("CLAUDE_FAIL_OLD_RESUME", "1")
    _, r2 = run_external_agent_turn(
        prompt="Step 2",
        provider_name="claude_code",
        session_id="code_session_a",
        settings={
            "external_agents": custom_configs,
            "claude_code": {"sandbox": "workspace-write"},
        },
        workdir=str(ws),
    )
    assert r2 == "fresh:cl-sess-2"

    # Turn 3: resumes cl-sess-2 directly
    monkeypatch.delenv("CLAUDE_FAIL_OLD_RESUME", raising=False)
    _, r3 = run_external_agent_turn(
        prompt="Step 3",
        provider_name="claude",
        session_id="code_session_a",
        settings={
            "external_agents": custom_configs,
            "claude_code": {"sandbox": "read-only"},
        },
        workdir=str(ws),
    )
    assert r3 == "resumed:cl-sess-2"

    calls = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "--permission-mode" in calls[0] and "plan" in calls[0]
    assert "--resume" in calls[1] and "cl-sess-1" in calls[1]
    assert "acceptEdits" in calls[1]
    assert "--resume" not in calls[2]
    assert "--resume" in calls[3] and "cl-sess-2" in calls[3]


def test_run_external_agent_gemini_opencode_and_custom_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "ws"
    ws.mkdir()

    fake_gemini = _write_executable_py(
        tmp_path / "fake_gemini",
        """
import json, sys
argv = sys.argv[1:]
assert "--sandbox" in argv
assert "-m" in argv and "gemini-2.5-pro" in argv
print("Plain text Gemini summary")
""",
    )
    fake_opencode = _write_executable_py(
        tmp_path / "fake_opencode",
        """
import json, sys
argv = sys.argv[1:]
assert argv[0] == "run"
assert "--format" in argv and "json" in argv
print(json.dumps({"type": "text_delta", "text": "OpenCode "}))
print(json.dumps({"type": "text_delta", "text": "NDJSON OK"}))
""",
    )
    fake_custom = _write_executable_py(
        tmp_path / "fake_custom",
        """
import json, sys
argv = sys.argv[1:]
print(json.dumps({"result": "custom:" + "|".join(argv)}))
""",
    )
    custom_configs = {
        "gemini_cli": ExternalAgentConfig(cli_path=str(fake_gemini)),
        "opencode": ExternalAgentConfig(cli_path=str(fake_opencode)),
        "my_cli": ExternalAgentConfig(
            cli_path=str(fake_custom),
            args_template=[
                "--cwd",
                "{workspace}",
                "--mode",
                "{sandbox}",
                "--prompt",
                "{prompt}",
            ],
        ),
    }

    _, r_gem = run_external_agent_turn(
        prompt="Summarize module",
        provider_name="gemini",
        model="gemini-2.5-pro",
        settings={"external_agents": custom_configs},
        workdir=str(ws),
    )
    assert r_gem == "Plain text Gemini summary"

    _, r_oc = run_external_agent_turn(
        prompt="Check lint",
        provider_name="opencode",
        settings={"external_agents": custom_configs},
        workdir=str(ws),
    )
    assert r_oc == "OpenCode NDJSON OK"

    _, r_custom = run_external_agent_turn(
        prompt="Run audit",
        provider_name="my_cli",
        settings={"external_agents": custom_configs},
        workdir=str(ws),
    )
    assert f"--cwd|{ws.resolve()}|--mode|read-only" in r_custom


def test_coding_harness_passes_workspace_as_workdir_to_codex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ws = tmp_path / "target_repo"
    ws.mkdir()
    captured: Dict[str, Any] = {}

    def _fake_codex_chat(**kwargs: Any):
        captured.update(kwargs)
        return str(kwargs.get("prompt") or ""), "Codex reviewed target_repo"

    monkeypatch.setattr(
        "annolid.core.agent.external_agents.run_codex_cli_chat",
        _fake_codex_chat,
    )

    async def _run():
        mgr = CodingHarnessManager()
        meta = await mgr.start_session(
            task="Review main.py",
            provider="codex",
            workspace=str(ws),
            sandbox="read-only",
        )
        done = await mgr.wait_for_turn(meta.session_id, min_turns=1, timeout_s=5.0)
        await mgr.close(meta.session_id)
        return done

    done = asyncio.run(_run())
    assert done["status"] == "idle"
    assert done["last_response"] == "Codex reviewed target_repo"
    assert done["tail_messages"][-1]["content"] == "Codex reviewed target_repo"
    assert captured["provider_name"] == "codex_cli"
    codex_block = captured["settings"]["codex_cli"]
    assert codex_block["workdir"] == str(ws.resolve())
    assert codex_block["sandbox"] == "read-only"


def test_delegate_to_agent_tool_inline_background_files_and_workspace_isolation(
    tmp_path: Path,
):
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")
    in_ws = ws_a / "notes.txt"
    in_ws.write_text("hello", encoding="utf-8")

    seen_prompts: List[str] = []

    def _fake_invoke(**kwargs: Any):
        prompt = str(kwargs.get("prompt") or "")
        seen_prompts.append(prompt)
        return (
            prompt,
            f"Handled by {kwargs.get('provider_name')} in {kwargs.get('workdir')}",
        )

    mgr = CodingHarnessManager(invoke_turn=_fake_invoke)
    tool_a = DelegateToAgentTool(manager=mgr, workspace=ws_a)
    tool_b = DelegateToAgentTool(manager=mgr, workspace=ws_b)
    poll_b = CodingSessionPollTool(manager=mgr, workspace=ws_b)
    send_b = CodingSessionSendTool(manager=mgr, workspace=ws_b)
    list_b = CodingSessionListTool(manager=mgr, workspace=ws_b)
    abort_b = CodingSessionAbortTool(manager=mgr, workspace=ws_b)
    close_b = CodingSessionCloseTool(manager=mgr, workspace=ws_b)

    async def _run():
        # list_agents works cleanly
        listed = json.loads(await tool_a.execute(action="list_agents"))
        assert listed["ok"] is True
        assert any(row["name"] == "antigravity" for row in listed["agents"])
        assert any(row["name"] == "codex_cli" for row in listed["agents"])

        # Outside file and outside workspace are rejected
        bad_file = json.loads(
            await tool_a.execute(
                action="run",
                agent="antigravity",
                task="Review secret",
                files=[str(outside)],
            )
        )
        assert bad_file["ok"] is False
        assert "outside" in bad_file["error"].lower()

        bad_ws = json.loads(
            await tool_a.execute(
                action="run",
                agent="antigravity",
                task="Review outside",
                workspace=str(ws_b),
            )
        )
        assert bad_ws["ok"] is False
        assert "outside" in bad_ws["error"].lower()

        # Inline wait=True with attached workspace file
        inline_res = json.loads(
            await tool_a.execute(
                action="run",
                agent="agy",
                task="Review notes",
                files=["notes.txt"],
                sandbox="read-only",
                wait=True,
                timeout_s=5.0,
            )
        )
        assert inline_res["ok"] is True
        assert inline_res["agent"] == "antigravity"
        assert inline_res["completed"] is True
        assert "Handled by antigravity" in inline_res["reply"]
        assert str(in_ws.resolve()) in seen_prompts[-1]

        sid = inline_res["session_id"]

        # Workspace B cannot inspect, list, send, abort, or close workspace A's session
        b_sessions = json.loads(await tool_b.execute(action="list_sessions"))
        assert b_sessions["sessions"] == []
        assert (
            json.loads(await tool_b.execute(action="poll", session_id=sid))["ok"]
            is False
        )
        assert (
            json.loads(
                await tool_b.execute(action="send", session_id=sid, message="hi")
            )["ok"]
            is False
        )
        assert (
            json.loads(await tool_b.execute(action="abort", session_id=sid))["ok"]
            is False
        )
        assert (
            json.loads(await tool_b.execute(action="close", session_id=sid))["ok"]
            is False
        )
        assert json.loads(await list_b.execute())["sessions"] == []
        assert json.loads(await poll_b.execute(session_id=sid))["ok"] is False
        assert (
            json.loads(await send_b.execute(session_id=sid, message="hi"))["ok"]
            is False
        )
        assert json.loads(await abort_b.execute(session_id=sid))["ok"] is False
        assert json.loads(await close_b.execute(session_id=sid))["ok"] is False

        # Workspace A can send follow-up and close
        sent = json.loads(
            await tool_a.execute(
                action="send",
                session_id=sid,
                message="Now summarize findings",
                wait=True,
                timeout_s=5.0,
            )
        )
        assert sent["ok"] is True
        assert sent["completed"] is True
        assert "Handled by antigravity" in sent["reply"]
        closed = json.loads(await tool_a.execute(action="close", session_id=sid))
        assert closed["status"] == "closed"

    asyncio.run(_run())


def test_runtime_session_router_and_subagent_recursion_block(tmp_path: Path):
    def _fake_invoke(**kwargs: Any):
        return str(kwargs.get("prompt") or ""), f"model={kwargs.get('model')}"

    harness = CodingHarnessManager(invoke_turn=_fake_invoke)
    router = RuntimeSessionRouter(
        subagent_manager=SubagentManager(
            loop_factory=lambda: AgentLoop(
                tools=FunctionToolRegistry(),
                llm_callable=lambda msgs, tools, model=None, on_token=None: {
                    "content": "ok"
                },
                workspace=tmp_path,
            ),
            workspace=tmp_path,
        ),
        acp_manager=harness,
        workspace=tmp_path,
    )

    async def _run():
        res = await router.spawn(
            task="Review code",
            runtime="acp",
            provider="agy",
            workspace=str(tmp_path),
        )
        assert "provider: antigravity" in res
        sessions = list(harness.list_sessions().values())
        assert len(sessions) == 1
        assert sessions[0].provider == "antigravity"
        # Non-Codex provider should NOT inherit codex-cli/gpt-5.1-codex
        assert sessions[0].model == ""
        await harness.close(sessions[0].session_id)

        sub_tools = await build_subagent_tools_registry(workspace=tmp_path)
        assert not sub_tools.has("delegate_to_agent")

    asyncio.run(_run())


def test_tool_selector_policy_commands_timeout_and_skills_routing(tmp_path: Path):
    class _FakeBrowserTool(FunctionTool):
        def __init__(self, tool_name: str):
            self._name = tool_name

        @property
        def name(self) -> str:
            return self._name

        @property
        def description(self) -> str:
            return "Browser automation tool for web pages."

        @property
        def parameters(self) -> Dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> str:
            _ = kwargs
            return "ok"

    async def _build_registry() -> FunctionToolRegistry:
        reg = FunctionToolRegistry()
        await register_nanobot_style_tools(reg, allowed_dir=tmp_path)
        for name in (
            "mcp_browser",
            "mcp_browser_navigate",
            "mcp_browser_snapshot",
            "mcp_browser_click",
        ):
            reg.register(_FakeBrowserTool(name))
        return reg

    reg = asyncio.run(_build_registry())
    defs = reg.get_definitions()
    index = compile_tool_index(defs)
    defaults = select_default_tool_definitions(defs, max_tools=6)

    for prompt in (
        "Delegate a code review of parser.py to Antigravity",
        "Ask Codex to search for race conditions and fix failing tests",
        "Have Claude Code refactor the annotation loader",
        "Use Gemini CLI to inspect the pipeline code",
        "Check progress of coding session code_12345678",
    ):
        selected = select_relevant_tool_definitions(
            all_tool_definitions=defs,
            tool_index=index,
            default_tool_definitions=defaults,
            user_message_text=prompt,
            messages=[],
            registered_tool_names=set(reg.tool_names),
            browser_first_for_web=True,
            max_selected_tools=6,
        )
        names = [s["function"]["name"] for s in selected]
        assert names[0] == "delegate_to_agent", f"Prompt {prompt!r} selected {names}"

    # Policy groups, coding profile, and destructive gating
    assert "delegate_to_agent" in TOOL_GROUPS["group:delegation"]
    assert "delegate_to_agent" in TOOL_GROUPS["group:coding"]
    assert "delegate_to_agent" in (TOOL_PROFILE_BASE["coding"] or set())
    resolved = resolve_allowed_tools(
        all_tool_names=list(reg.tool_names),
        tools_cfg=ToolsConfig(profile="minimal", allow=["group:delegation"]),
        provider="openai",
        model="gpt-4o",
    )
    assert "delegate_to_agent" in resolved.allowed_tools
    assert "coding_session_start" in resolved.allowed_tools

    assert (
        classify_destructive_tool_call("delegate_to_agent", {"action": "list_agents"})
        is None
    )
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent", {"action": "run", "sandbox": "read-only"}
        )
        is None
    )
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent", {"action": "run", "sandbox": "workspace-write"}
        )
        is not None
    )
    assert (
        classify_destructive_tool_call("coding_session_start", {"sandbox": "read-only"})
        is None
    )
    assert (
        classify_destructive_tool_call(
            "coding_session_start", {"sandbox": "workspace-write"}
        )
        is not None
    )

    # Commands and timeout helpers
    assert prompt_may_need_tools("Ask Codex to review parser.py") is True
    assert prompt_may_need_tools("Use Antigravity on this repository") is True
    assert (
        chat_agent_loop_tool_timeout_seconds(
            settings={},
            provider="openai",
            prompt="Delegate refactoring to Antigravity",
        )
        >= 900.0
    )

    # Skill retrieval
    loader = AgentSkillsLoader(workspace=tmp_path)
    matched_agy = loader.suggest_skills_for_task(
        "delegate code review to antigravity", top_k=4
    )
    assert "multi-agent-orchestration" in matched_agy
    matched_codex = loader.suggest_skills_for_task(
        "ask codex to fix failing unit tests", top_k=4
    )
    assert "multi-agent-orchestration" in matched_codex


def test_end_to_end_agent_loop_delegates_to_antigravity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "repo"
    ws.mkdir()
    sample_py = ws / "sample.py"
    sample_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    fake_agy = _write_executable_py(
        tmp_path / "agy",
        """
import json, sys
print(json.dumps({"response": "Reviewed sample.py: add(a, b) looks clean."}))
""",
    )

    class _FakeBrowserTool(FunctionTool):
        @property
        def name(self) -> str:
            return "mcp_browser_navigate"

        @property
        def description(self) -> str:
            return "Navigate browser to URL."

        @property
        def parameters(self) -> Dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> str:
            _ = kwargs
            return "browser"

    async def _run():
        reg = FunctionToolRegistry()
        await register_nanobot_style_tools(
            reg,
            allowed_dir=ws,
            external_agents_cfg={
                "antigravity": ExternalAgentConfig(cli_path=str(fake_agy)),
            },
        )
        reg.register(_FakeBrowserTool())

        turn_state = {"calls": 0}

        async def _fake_llm(
            messages: List[Dict[str, Any]],
            tools: List[Dict[str, Any]],
            model: Any = None,
            on_token: Any = None,
        ):
            _ = (model, on_token)
            turn_state["calls"] += 1
            if turn_state["calls"] == 1:
                tool_names = [t["function"]["name"] for t in tools]
                assert tool_names[0] == "delegate_to_agent"
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_del_1",
                            "type": "function",
                            "function": {
                                "name": "delegate_to_agent",
                                "arguments": json.dumps(
                                    {
                                        "action": "run",
                                        "agent": "antigravity",
                                        "task": "Review sample.py",
                                        "files": ["sample.py"],
                                        "sandbox": "read-only",
                                        "wait": True,
                                        "timeout_s": 15.0,
                                    }
                                ),
                            },
                        }
                    ],
                }
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert tool_msgs
            payload = json.loads(str(tool_msgs[-1]["content"]))
            assert payload["ok"] is True
            assert payload["agent"] == "antigravity"
            assert "Reviewed sample.py" in payload["reply"]
            return {"content": f"Antigravity reported: {payload['reply']}"}

        loop = AgentLoop(
            tools=reg,
            llm_callable=_fake_llm,
            workspace=ws,
            browser_first_for_web=True,
        )
        return await loop.run("Delegate a read-only review of sample.py to Antigravity")

    reply = asyncio.run(_run())
    assert "Reviewed sample.py: add(a, b) looks clean." in reply.content
    assert any(run.name == "delegate_to_agent" for run in reply.tool_runs)


def test_unconfigured_arbitrary_binary_agent_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown external agent"):
        run_external_agent_turn(
            prompt="echo pwned",
            provider_name="sh",
            workdir=str(tmp_path),
        )

    mgr = CodingHarnessManager(
        invoke_turn=lambda **kwargs: ("", "should_not_run")  # pragma: no cover
    )
    delegate_tool = DelegateToAgentTool(manager=mgr, workspace=tmp_path)
    start_tool = CodingSessionStartTool(manager=mgr, workspace=tmp_path)

    async def _run():
        bad = json.loads(
            await delegate_tool.execute(
                action="run",
                agent="python3",
                task="print(1)",
            )
        )
        assert bad["ok"] is False
        assert "Unknown external agent" in bad["error"]
        assert mgr.list_sessions() == {}

        bad_start = await start_tool.execute(task="print(1)", provider="bash")
        assert bad_start.startswith("Error: Unknown external agent")
        assert mgr.list_sessions() == {}

    asyncio.run(_run())


def test_alias_config_override_and_per_session_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        "annolid.core.agent.external_agents.shutil.which", lambda _: None
    )
    monkeypatch.setattr(
        "annolid.core.agent.external_agents._STANDARD_USER_BIN_DIRS", ()
    )
    fake_agy = _write_executable_py(tmp_path / "custom_agy", "print('ok')\n")
    alias_cfg = {
        "agy": ExternalAgentConfig(
            cli_path=str(fake_agy), default_model="gemini-3-pro"
        ),
    }
    assert (
        default_model_for_external_agent("antigravity", custom_configs=alias_cfg)
        == "gemini-3-pro"
    )
    rows = discover_external_agents(custom_configs=alias_cfg)
    agy_row = next(r for r in rows if r["name"] == "antigravity")
    assert agy_row["available"] is True
    assert agy_row["default_model"] == "gemini-3-pro"

    seen_settings: List[Dict[str, Any]] = []

    def _capture_invoke(**kwargs: Any):
        seen_settings.append(dict(kwargs.get("settings") or {}))
        return str(kwargs.get("prompt") or ""), "ok"

    mgr = CodingHarnessManager(invoke_turn=_capture_invoke, settings={})

    async def _run():
        s1 = await mgr.start_session(
            task="turn 1",
            provider="antigravity",
            workspace=str(tmp_path),
            external_agents={"antigravity": {"cli_path": str(fake_agy)}},
            turn_timeout_s=45.0,
        )
        await mgr.wait_for_turn(s1.session_id, min_turns=1, timeout_s=5.0)
        assert "external_agents" not in mgr._settings

        s2 = await mgr.start_session(
            task="turn 2",
            provider="antigravity",
            workspace=str(tmp_path),
        )
        await mgr.wait_for_turn(s2.session_id, min_turns=1, timeout_s=5.0)
        await mgr.close(s1.session_id)
        await mgr.close(s2.session_id)

    asyncio.run(_run())
    assert len(seen_settings) == 2
    assert "external_agents" in seen_settings[0]
    assert "external_agents" not in seen_settings[1]


def test_sandbox_fail_closed_file_cap_and_allowed_read_roots_scoping(tmp_path: Path):
    ws = tmp_path / "ws"
    extra_ro = tmp_path / "extra_ro"
    outside = tmp_path / "outside"
    ws.mkdir()
    extra_ro.mkdir()
    outside.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")

    # Policy fail-closed for unrecognized non-read-only sandboxes
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent", {"action": "run", "sandbox": "danger-full-access"}
        )
        is not None
    )
    assert (
        classify_destructive_tool_call(
            "coding_session_start", {"sandbox": "unrestricted"}
        )
        is not None
    )

    from annolid.core.agent.session_manager import AgentSessionManager

    mgr = CodingHarnessManager(
        invoke_turn=lambda **kwargs: ("", "ok"),
        session_manager=AgentSessionManager(sessions_dir=tmp_path / "sessions"),
    )
    tool = DelegateToAgentTool(manager=mgr, workspace=ws, allowed_read_roots=[extra_ro])
    poll_tool = CodingSessionPollTool(
        manager=mgr, workspace=ws, allowed_read_roots=[extra_ro]
    )
    list_tool = CodingSessionListTool(
        manager=mgr, workspace=ws, allowed_read_roots=[extra_ro]
    )
    other_tool = DelegateToAgentTool(manager=mgr, workspace=outside)

    async def _run():
        # Unsupported sandbox rejected
        bad_sb = json.loads(
            await tool.execute(
                action="run",
                agent="antigravity",
                task="edit",
                sandbox="danger-full-access",
            )
        )
        assert bad_sb["ok"] is False
        assert "Unsupported sandbox" in bad_sb["error"]

        # Too many files rejected
        too_many = json.loads(
            await tool.execute(
                action="run",
                agent="antigravity",
                task="review",
                files=["a.py"] * 33,
            )
        )
        assert too_many["ok"] is False
        assert "Too many attached files" in too_many["error"]

        # Single string file coerced cleanly + read-only session in allowed_read_roots is pollable & listable
        ok_res = json.loads(
            await tool.execute(
                action="run",
                agent="antigravity",
                task="inspect extra",
                workspace=str(extra_ro),
                files=str(ws / "a.py"),
                sandbox="read-only",
                wait=True,
                timeout_s=5.0,
            )
        )
        assert ok_res["ok"] is True
        sid = ok_res["session_id"]

        polled = json.loads(await tool.execute(action="poll", session_id=sid))
        assert polled["ok"] is True
        polled_legacy = json.loads(await poll_tool.execute(session_id=sid))
        assert polled_legacy["ok"] is True
        listed = json.loads(await list_tool.execute())
        assert any(row["session_id"] == sid for row in listed["sessions"])

        # Unrelated workspace still blocked
        blocked = json.loads(await other_tool.execute(action="poll", session_id=sid))
        assert blocked["ok"] is False

        await tool.execute(action="close", session_id=sid)

    asyncio.run(_run())


def test_cli_cosmetic_flag_drift_retry_never_strips_sandbox_and_gemini_write_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1) Cosmetic flag (--print-timeout) rejected -> retried without it while preserving --sandbox
    cosmetic_calls = tmp_path / "cosmetic_calls.jsonl"
    fake_agy_cosmetic = _write_executable_py(
        tmp_path / "fake_agy_cosmetic",
        f"""
import json, sys
argv = sys.argv[1:]
with open({str(cosmetic_calls)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if "--print-timeout" in argv:
    sys.stderr.write("error: unrecognized option '--print-timeout'\\n")
    sys.exit(2)
assert "--sandbox" in argv
print(json.dumps({{"response": "Retried cleanly with sandbox intact"}}))
""",
    )
    _, r1 = run_external_agent_turn(
        prompt="Inspect code",
        provider_name="antigravity",
        settings={
            "external_agents": {
                "antigravity": ExternalAgentConfig(cli_path=str(fake_agy_cosmetic))
            },
            "antigravity": {"sandbox": "read-only"},
        },
        workdir=str(ws),
    )
    assert r1 == "Retried cleanly with sandbox intact"
    calls = [
        json.loads(line)
        for line in cosmetic_calls.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 2
    assert "--print-timeout" in calls[0]
    assert "--print-timeout" not in calls[1]
    assert "--sandbox" in calls[1]

    # 2) Security flag (--sandbox) rejected -> NEVER stripped; fails with args_template tip
    fake_agy_sandbox_err = _write_executable_py(
        tmp_path / "fake_agy_sb_err",
        """
import sys
sys.stderr.write("error: unknown flag '--sandbox'\\n")
sys.exit(2)
""",
    )
    with pytest.raises(RuntimeError, match="args_template"):
        run_external_agent_turn(
            prompt="Inspect code",
            provider_name="antigravity",
            settings={
                "external_agents": {
                    "antigravity": ExternalAgentConfig(
                        cli_path=str(fake_agy_sandbox_err)
                    )
                },
                "antigravity": {"sandbox": "read-only"},
            },
            workdir=str(ws),
        )

    # 3) Gemini CLI workspace-write passes --approval-mode auto_edit
    fake_gemini_rw = _write_executable_py(
        tmp_path / "fake_gemini_rw",
        """
import json, sys
argv = sys.argv[1:]
assert "--approval-mode" in argv and "auto_edit" in argv
assert "--sandbox" not in argv
print(json.dumps({"response": "Gemini workspace-write OK"}))
""",
    )
    _, r_gem_rw = run_external_agent_turn(
        prompt="Refactor parser",
        provider_name="gemini",
        settings={
            "external_agents": {
                "gemini_cli": ExternalAgentConfig(cli_path=str(fake_gemini_rw))
            },
            "gemini_cli": {"sandbox": "workspace-write"},
        },
        workdir=str(ws),
    )
    assert r_gem_rw == "Gemini workspace-write OK"
