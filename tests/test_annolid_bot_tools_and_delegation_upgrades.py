"""Regression tests for Annolid Bot tool robustness, schema coercion, and agent-to-agent delegation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from annolid.core.agent.coding_harness import (
    CodingHarnessManager,
    CodingHarnessSession,
)
from annolid.core.agent.external_agents import (
    _build_scoped_external_agent_env,
    _extract_cli_json_error,
    _parse_cli_json_response,
)
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.session_manager import AgentSessionManager
from annolid.core.agent.subagent import (
    SUBAGENT_BLOCKED_TOOL_NAMES,
    RuntimeSessionRouter,
    SubagentManager,
    build_subagent_tools_registry,
)
from annolid.core.agent.swarm import SwarmAgent, SwarmManager
from annolid.core.agent.tool_execution import (
    _is_polling_tool_cycle,
    _resolve_effective_tool_timeout_seconds,
    compact_tool_result_for_llm,
    execute_tool_cycle,
    is_concurrency_safe_tool_call,
)
from annolid.core.agent.tool_selector import (
    compile_tool_index,
    select_relevant_tool_definitions,
)
from annolid.core.agent.tools.annolid_run import AnnolidRunTool
from annolid.core.agent.tools.coding_harness import DelegateToAgentTool
from annolid.core.agent.tools.common import _resolve_read_path
from annolid.core.agent.tools.cron import CronTool
from annolid.core.agent.tools.filesystem import EditFileTool
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.memory import MemorySetTool
from annolid.core.agent.tools.messaging import GetTaskResultTool, ListTasksTool
from annolid.core.agent.tools.policy import (
    TOOL_GROUPS,
    classify_destructive_tool_call,
)
from annolid.core.agent.tools.swarm_tool import SwarmTool
from annolid.services.chat_bot_commands import (
    cancel_chat_active_tasks,
    get_chat_active_tasks_snapshot,
)


class _StrictDemoTool(FunctionTool):
    @property
    def name(self) -> str:
        return "strict_demo"

    @property
    def description(self) -> str:
        return "Demo tool with typed optional fields and oneOf."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "flag": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "labels": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
            },
            "required": ["path"],
        }

    async def execute(
        self,
        path: str,
        start_line: int = 1,
        flag: bool = False,
        tags: list[str] | None = None,
        labels: Any = None,
    ) -> str:
        return json.dumps(
            {
                "path": path,
                "start_line": start_line,
                "flag": flag,
                "tags": tags or [],
                "labels": labels,
            }
        )


def test_tool_coercion_oneof_validation_and_actionable_error_hints() -> None:
    reg = FunctionToolRegistry()
    reg.register(_StrictDemoTool())

    # 1. Optional null dropped, stringified int/bool/array coerced cleanly!
    ok_raw = asyncio.run(
        reg.execute(
            "strict_demo",
            {
                "path": "notes.md",
                "start_line": "12",
                "flag": "true",
                "tags": '["a", "b"]',
                "labels": None,
            },
        )
    )
    ok = json.loads(ok_raw)
    assert ok == {
        "path": "notes.md",
        "start_line": 12,
        "flag": True,
        "tags": ["a", "b"],
        "labels": None,
    }

    # 2. oneOf rejects invalid non-string/non-array type!
    bad_oneof = asyncio.run(
        reg.execute("strict_demo", {"path": "notes.md", "labels": 12345})
    )
    assert "Invalid parameters" in bad_oneof
    assert "did not match any allowed schema variant" in bad_oneof

    # 3. Unexpected typo kwarg on fixed-signature execute() is rejected with Did you mean hint!
    bad_kw = asyncio.run(
        reg.execute("strict_demo", {"path": "notes.md", "start_lin": 2})
    )
    assert "unexpected parameter start_lin" in bad_kw
    assert "Did you mean" in bad_kw
    assert "'start_line'" in bad_kw


def test_loop_polling_parallelism_balanced_cancel_compaction_and_selector() -> None:
    # 1. Polling exemptions cover delegate_to_agent(poll), annolid_job_process(poll), coding_session_list.
    assert _is_polling_tool_cycle(
        [
            {
                "name": "delegate_to_agent",
                "arguments": {"action": "poll", "session_id": "s1"},
            }
        ]
    )
    assert _is_polling_tool_cycle(
        [
            {
                "name": "annolid_job_process",
                "arguments": {"action": "poll", "session_id": "j1"},
            }
        ]
    )
    assert _is_polling_tool_cycle([{"name": "coding_session_list", "arguments": {}}])
    assert not _is_polling_tool_cycle(
        [{"name": "delegate_to_agent", "arguments": {"action": "run", "task": "hi"}}]
    )

    # 2. Concurrency-safety allows read-only delegation/polling and blocks write/kill actions.
    assert is_concurrency_safe_tool_call(
        canonical_name="delegate_to_agent",
        tool_obj=None,
        args={"action": "run", "sandbox": "read-only", "wait": True},
    )
    assert not is_concurrency_safe_tool_call(
        canonical_name="delegate_to_agent",
        tool_obj=None,
        args={"action": "run", "sandbox": "workspace-write", "wait": True},
    )
    assert is_concurrency_safe_tool_call(
        canonical_name="annolid_job_process",
        tool_obj=None,
        args={"action": "poll"},
    )
    assert not is_concurrency_safe_tool_call(
        canonical_name="annolid_job_process",
        tool_obj=None,
        args={"action": "kill"},
    )

    # 3. Delegation timeout decoupling honors bounded timeout_s.
    eff = _resolve_effective_tool_timeout_seconds(
        canonical_name="delegate_to_agent",
        args={"action": "run", "wait": True, "timeout_s": 300},
        base_timeout=60.0,
    )
    assert eff is not None and eff >= 315.0

    # 4. Head+tail compaction preserves tail errors inside JSON stdout/reply fields.
    huge_payload = json.dumps(
        {
            "ok": False,
            "stdout": "START_HEADER\n" + ("x" * 20000) + "\nFINAL_TRACEBACK_ERROR",
        }
    )
    compacted = json.loads(
        compact_tool_result_for_llm(name="exec", result=huge_payload, limit=4000)
    )
    assert "START_HEADER" in compacted["stdout"]
    assert "FINAL_TRACEBACK_ERROR" in compacted["stdout"]
    assert compacted["truncated_for_llm"] is True

    # 5. Cancellation mid-batch emits balanced role="tool" entries for every announced tool_call_id.
    cancel_flag = {"cancelled": False}
    executed_calls: List[str] = []

    async def _run_single(**kwargs: Any) -> tuple[str, float, bool]:
        executed_calls.append(kwargs["name"])
        cancel_flag["cancelled"] = True
        return "ok", 1.0, True

    messages: List[Dict[str, Any]] = []
    tool_runs: List[Any] = []
    asyncio.run(
        execute_tool_cycle(
            tools=FunctionToolRegistry(),
            session_id="s-cancel",
            model="m",
            workspace=None,
            iteration=1,
            tool_calls=[
                {"id": "c1", "name": "write_file", "arguments": {}},
                {"id": "c2", "name": "edit_file", "arguments": {}},
            ],
            messages=messages,
            tool_runs=tool_runs,
            media_list=[],
            executed_tools=set(),
            explicit_high_risk_intent=False,
            max_concurrent_read_only_tools=4,
            canonical_tool_name_fn=lambda n: n,
            normalize_args_fn=lambda a: dict(a or {}),
            repair_args_fn=lambda **kw: kw["args"],
            run_single_tool_fn=_run_single,
            compact_tool_result_fn=lambda **kw: kw["result"],
            append_post_tool_guidance_fn=lambda _m: None,
            cancel_event=SimpleNamespace(is_set=lambda: cancel_flag["cancelled"]),
        )
    )
    assert executed_calls == ["write_file"]
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert "Cancelled" in tool_msgs[1]["content"]

    # 6. VCS selector does NOT hijack generic "request to pull data from tracking CSV".
    schemas = [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": d,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n, d in [
            ("git_status", "Show git repository status"),
            ("git_diff", "Show git diff"),
            ("git_log", "Show git log"),
            ("github_pr_status", "Show GitHub pull request status"),
            ("github_pr_checks", "Show GitHub pull request checks"),
            ("git_cli", "Run git command"),
            ("read_file", "Read a CSV or text file from workspace"),
            ("annolid_tracking_stats", "Analyze tracking CSV statistics"),
        ]
    ]
    idx = compile_tool_index(schemas)
    selected_csv = select_relevant_tool_definitions(
        all_tool_definitions=schemas,
        tool_index=idx,
        default_tool_definitions=schemas[:6],
        user_message_text="Please handle this request to pull data from the tracking CSV",
        messages=[],
        registered_tool_names={s["function"]["name"] for s in schemas},
        max_selected_tools=4,
    )
    csv_names = [s["function"]["name"] for s in selected_csv]
    assert "annolid_tracking_stats" in csv_names
    assert "read_file" in csv_names


def test_external_agent_scoped_env_error_parsing_batch_and_instant_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Scoped env preserves agent's own auth key while stripping unrelated host secrets.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-demo")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-demo")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-demo")
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", "signing-secret-demo")

    claude_env = _build_scoped_external_agent_env(agent="claude_code")
    assert claude_env.get("ANTHROPIC_API_KEY") == "sk-ant-demo"
    assert "OPENAI_API_KEY" not in claude_env
    assert "AWS_SECRET_ACCESS_KEY" not in claude_env
    assert "ANNOLID_SKILL_SIGNING_KEY" not in claude_env

    # 2. JSON error detection & OpenCode nested part extraction.
    assert (
        _extract_cli_json_error(
            json.dumps({"is_error": True, "result": "Auth expired"})
        )
        == "Auth expired"
    )
    assert (
        _extract_cli_json_error(
            json.dumps({"status": "ERROR", "message": "Rate limited"})
        )
        == "Rate limited"
    )
    parsed_text, _ = _parse_cli_json_response(
        json.dumps({"type": "text", "part": {"text": "OpenCode answer"}})
    )
    assert parsed_text == "OpenCode answer"

    # 3. Destructive classification catches provider/alias bypasses, batch writes, and annolid_job_process kill.
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent", {"provider": "opencode", "sandbox": "read-only"}
        )
        is not None
    )
    assert (
        classify_destructive_tool_call(
            "coding_session_start", {"provider": "open-code", "sandbox": "read-only"}
        )
        is not None
    )
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent",
            {
                "action": "run_batch",
                "tasks": [{"task": "edit", "sandbox": "workspace-write"}],
            },
        )
        is not None
    )
    assert (
        classify_destructive_tool_call(
            "delegate_to_agent",
            {
                "action": "run_batch",
                "tasks": [{"task": "audit", "sandbox": "read-only"}],
            },
        )
        is None
    )
    assert (
        classify_destructive_tool_call("annolid_job_process", {"action": "kill"})
        is not None
    )
    assert "annolid_job_process" in TOOL_GROUPS["group:runtime"]
    assert "gui_describe_video_behavior" in TOOL_GROUPS["group:ui"]
    assert "memory_set" in TOOL_GROUPS["group:memory"]

    # 4. CodingHarnessManager instant abort wake-up + DelegateToAgentTool run_batch + structured handoff + extra_read_dirs.
    ws = tmp_path / "ws"
    extra_dir = tmp_path / "extra_repo"
    ws.mkdir()
    extra_dir.mkdir()
    extra_file = extra_dir / "module.py"
    extra_file.write_text("x = 1\n", encoding="utf-8")

    seen_calls: List[Dict[str, Any]] = []

    def _fake_turn(**kwargs: Any) -> tuple[str, str]:
        seen_calls.append(dict(kwargs))
        cancel_ev = kwargs.get("cancel_event")
        if "SLEEP_FOREVER" in str(kwargs.get("prompt") or ""):
            while cancel_ev is not None and not cancel_ev.is_set():
                import time

                time.sleep(0.02)
            raise RuntimeError("External agent request cancelled.")
        return str(kwargs.get("prompt") or ""), f"done:{kwargs.get('prompt', '')[:30]}"

    async def _run_harness_checks() -> None:
        mgr = CodingHarnessManager(
            invoke_turn=_fake_turn,
            session_manager=AgentSessionManager(sessions_dir=tmp_path / "sessions"),
        )
        tool = DelegateToAgentTool(
            manager=mgr,
            workspace=ws,
            allowed_read_roots=[extra_dir],
        )

        # Parallel batch run with structured handoff & extra_read_dirs propagation
        raw_batch = await tool.execute(
            action="run_batch",
            agent="antigravity",
            tasks=[
                {
                    "task": "Audit module",
                    "goal": "Find edge cases",
                    "invariants": ["Do not edit files"],
                    "acceptance_check": "List line numbers",
                    "files": [str(extra_file)],
                },
                {"task": "Check tests"},
            ],
            max_parallel=2,
            max_output_chars=500,
        )
        batch = json.loads(raw_batch)
        assert batch["ok"] is True
        assert batch["total"] == 2
        assert batch["succeeded"] == 2
        assert any(
            str(extra_dir.resolve()) in (call.get("extra_read_dirs") or [])
            for call in seen_calls
        )
        assert any("Goal:" in str(call.get("prompt") or "") for call in seen_calls)

        # Instant wake-up on abort (completes in < 2s instead of hanging for 30s)
        slow_meta = await mgr.start_session(
            task="SLEEP_FOREVER",
            provider="antigravity",
            workspace=str(ws),
        )
        await asyncio.sleep(0.08)
        snap = get_chat_active_tasks_snapshot(drain_announcements=False)
        assert any(
            row["session_id"] == slow_meta.session_id for row in snap["coding_sessions"]
        )

        async def _abort_soon() -> None:
            await asyncio.sleep(0.08)
            cancelled = cancel_chat_active_tasks(
                kind="coding", task_id=slow_meta.session_id
            )
            assert slow_meta.session_id in cancelled["cancelled_coding_sessions"]
            await mgr.abort(slow_meta.session_id)

        abort_task = asyncio.create_task(_abort_soon())
        waited = await mgr.wait_for_turn(
            slow_meta.session_id, min_turns=1, timeout_s=15.0
        )
        await abort_task
        assert waited.get("aborted") is True
        assert waited.get("timed_out") is not True

        # Clean up all sessions
        for sid in list(mgr.list_sessions().keys()):
            await mgr.close(sid)

    asyncio.run(_run_harness_checks())


def test_swarm_wiring_subagent_isolation_and_batch_task_results(tmp_path: Path) -> None:
    # 1. AgentLoop forwards mode="chief_of_staff" and resolve_budget=False from SwarmTool.
    captured_swarm: Dict[str, Any] = {}

    async def _fake_swarm_run(
        task: str, max_turns: int = 8, agents=None, **kw: Any
    ) -> str:
        captured_swarm.update(
            {"task": task, "max_turns": max_turns, "agents": agents, **kw}
        )
        return "ok-chief"

    reg = FunctionToolRegistry()
    reg.register(SwarmTool())
    loop = AgentLoop(
        tools=reg,
        llm_callable=lambda *_a, **_kw: {"content": "ok"},
        model="fake",
        workspace=str(tmp_path),
    )
    loop._subagent_orchestrator.create_swarm_manager_and_run = _fake_swarm_run  # type: ignore[method-assign]
    out = asyncio.run(
        reg.execute(
            "run_swarm",
            {"task": "Design refactor", "mode": "chief_of_staff", "max_turns": 4},
        )
    )
    assert out == "ok-chief"
    assert captured_swarm["mode"] == "chief_of_staff"
    assert captured_swarm["resolve_budget"] is False

    # 2. SwarmManager fails fast when 0 agent loops can initialize.
    bad_swarm = SwarmManager()
    bad_swarm.register_agent(
        SwarmAgent(
            name="broken",
            role="worker",
            system_prompt="work",
            loop_factory=lambda: (_ for _ in ()).throw(RuntimeError("init boom")),
        )
    )
    fail_out = asyncio.run(bad_swarm.run_swarm("Test task", max_turns=5))
    assert "no agent loops could be initialized" in fail_out

    # 3. Subagent registry blocks automation_schedule, list_tasks, get_task_result, cancel_task.
    sub_reg = asyncio.run(build_subagent_tools_registry(workspace=tmp_path))
    for blocked in (
        "automation_schedule",
        "list_tasks",
        "get_task_result",
        "cancel_task",
    ):
        assert blocked in SUBAGENT_BLOCKED_TOOL_NAMES
        assert not sub_reg.has(blocked)

    # 4. RuntimeSessionRouter scopes ACP sessions by workspace & GetTaskResultTool supports batch + ACP fields.
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    acp_a = CodingHarnessSession(
        session_id="code_aaa",
        label="ACP A",
        provider="antigravity",
        model="",
        workspace=str(ws_a),
        sandbox="read-only",
        origin_channel="cli",
        origin_chat_id="direct",
        status="idle",
        last_response="ACP result A",
        turn_count=1,
    )
    acp_b = CodingHarnessSession(
        session_id="code_bbb",
        label="ACP B",
        provider="codex_cli",
        model="",
        workspace=str(ws_b),
        sandbox="read-only",
        origin_channel="cli",
        origin_chat_id="direct",
        status="idle",
        last_response="Secret B",
        turn_count=1,
    )
    fake_acp = SimpleNamespace(
        list_sessions=lambda: {"code_aaa": acp_a, "code_bbb": acp_b},
        close=lambda _sid: asyncio.sleep(0, result=True),
    )
    sub_mgr = SubagentManager(
        loop_factory=lambda: loop,
        workspace=ws_a,
    )
    router = RuntimeSessionRouter(
        subagent_manager=sub_mgr,
        acp_manager=fake_acp,  # type: ignore[arg-type]
        workspace=ws_a,
    )
    visible = router.list_tasks()
    assert "code_aaa" in visible
    assert "code_bbb" not in visible
    assert router.get_task("code_bbb") is None

    list_tool = ListTasksTool(list_tasks_callback=router.list_tasks)
    listed_txt = asyncio.run(list_tool.execute())
    assert "ACP result A" in listed_txt
    assert "Secret B" not in listed_txt

    get_tool = GetTaskResultTool(get_task_callback=router.get_task)
    batch_res = json.loads(
        asyncio.run(get_tool.execute(task_ids=["code_aaa", "code_bbb"]))
    )
    assert batch_res["total"] == 2
    assert batch_res["found"] == 1
    assert batch_res["tasks"][0]["ok"] is True
    assert batch_res["tasks"][0]["result"] == "ACP result A"
    assert batch_res["tasks"][1]["ok"] is False


def test_builtin_tool_security_and_correctness_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _resolve_read_path does not clobber sandbox paths containing /.annolid/workspace/.
    sandbox_ws = tmp_path / "sandbox" / ".annolid" / "workspace"
    sandbox_ws.mkdir(parents=True)
    target = sandbox_ws / "sample.txt"
    target.write_text("ok", encoding="utf-8")
    assert _resolve_read_path(str(target), allowed_dir=sandbox_ws) == target.resolve()

    # 2. EditFileTool refuses empty old_text without corrupting file.
    edit_tool = EditFileTool(allowed_dir=sandbox_ws)
    res_empty = asyncio.run(
        edit_tool.execute(path=str(target), old_text="", new_text="X", replace_all=True)
    )
    assert "cannot be empty" in res_empty
    assert target.read_text(encoding="utf-8") == "ok"

    # 3. CronTool in email session does NOT hijack agent_turn into send_email when no email_* arg passed.
    cron_tool = CronTool(store_path=tmp_path / "cron.json")
    cron_tool.set_context("email", "researcher@example.com")
    added_msg = asyncio.run(
        cron_tool.execute(
            action="add",
            message="Run daily QC report",
            every_seconds=3600,
        )
    )
    assert "Created job" in added_msg
    jobs = cron_tool._service.list_jobs(include_disabled=True)
    assert len(jobs) == 1
    assert jobs[0].payload.kind == "agent_turn"
    assert not jobs[0].payload.email_to

    # 4. AnnolidRunTool blocks write-boundary bypass via --to / --max-gap on readonly_root.
    ws_write = tmp_path / "write_ws"
    ro_root = tmp_path / "ro_root"
    ws_write.mkdir()
    ro_root.mkdir()
    ro_json = ro_root / "tracks.json"
    ro_json.write_text("{}", encoding="utf-8")
    run_tool = AnnolidRunTool(allowed_dir=ws_write, allowed_read_roots=[ro_root])

    relabel_out = json.loads(
        asyncio.run(
            run_tool.execute(
                command=f"annotations relabel --from mouse --to rat {ro_root}",
                allow_mutation=True,
            )
        )
    )
    assert relabel_out["ok"] is False
    assert "outside" in relabel_out["error"].lower()

    repair_out = json.loads(
        asyncio.run(
            run_tool.execute(
                command=f"repair-tracks --max-gap 5 {ro_json}",
                allow_mutation=True,
            )
        )
    )
    assert repair_out["ok"] is False
    assert "outside" in repair_out["error"].lower()

    # 5. MemorySetTool collapses newline injection and blocks vault secrets.
    mem_tool = MemorySetTool(workspace=ws_write)
    monkeypatch.setattr(
        "annolid.core.agent.tools.memory.redact_with_vault_secrets",
        lambda text: text.replace("VAULT_TOKEN_999", "[REDACTED]"),
    )
    blocked = json.loads(
        asyncio.run(mem_tool.execute(key="token", value="VAULT_TOKEN_999"))
    )
    assert blocked["ok"] is False
    assert blocked["blocked_secret"] is True

    saved = json.loads(
        asyncio.run(mem_tool.execute(key="arena\nsize", value="40cm\ninjected"))
    )
    assert saved["ok"] is True
    assert "\n" not in saved["line"]


def test_residual_risk_fixes_streaming_cap_loop_cleanup_and_docker_sandbox_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import sys
    from threading import Event as ThreadEvent

    from annolid.core.agent.coding_harness import list_active_coding_sessions
    from annolid.core.agent.config.schema import ExecToolConfig
    from annolid.core.agent.external_agents import (
        _MAX_PERSISTED_EXTERNAL_SESSIONS,
        _load_external_session_id,
        _save_external_session_id,
    )
    from annolid.core.agent.providers.codex_cli_provider import _communicate_with_cancel
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
    from annolid.core.agent.tools.sandboxed_shell import SandboxedExecTool
    from annolid.core.agent.tools.shell import ExecTool

    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. Streaming-capped _communicate_with_cancel caps noisy subprocess stdout cleanly.
    proc = subprocess.Popen(
        [sys.executable, "-c", "print('A' * 50000)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = _communicate_with_cancel(
        proc,
        prompt="",
        timeout_seconds=10.0,
        cancel_event=None,
        max_stdout_chars=2048,
        max_stderr_chars=1024,
    )
    assert proc.returncode == 0
    assert len(out) < 2300
    assert "stdout capped at 2048 chars" in out
    assert err == ""

    # 2. External session map cap & CodingHarnessManager.cleanup_orphaned_sync() pruning.
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(_MAX_PERSISTED_EXTERNAL_SESSIONS + 5):
        _save_external_session_id(
            agent="claude_code",
            session_id=f"acp:s{i}",
            workdir=str(ws),
            remote_id=f"remote-{i}",
        )
    saved_map = json.loads(
        (tmp_path / ".annolid" / "external_agent_sessions.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(saved_map) == _MAX_PERSISTED_EXTERNAL_SESSIONS

    _save_external_session_id(
        agent="claude_code",
        session_id="acp:code_orphan",
        workdir=str(ws),
        remote_id="remote-orphan",
    )
    assert (
        _load_external_session_id(
            agent="claude_code", session_id="acp:code_orphan", workdir=str(ws)
        )
        == "remote-orphan"
    )
    mgr = CodingHarnessManager(
        invoke_turn=lambda **_kw: ("", "ok"),
        session_manager=AgentSessionManager(sessions_dir=tmp_path / "sessions"),
    )
    cancel_ev = ThreadEvent()
    orphan_meta = CodingHarnessSession(
        session_id="code_orphan",
        label="Orphan",
        provider="claude_code",
        model="",
        workspace=str(ws),
        sandbox="read-only",
        origin_channel="cli",
        origin_chat_id="direct",
        status="running",
        active_cancel_event=cancel_ev,
    )
    mgr._sessions["code_orphan"] = orphan_meta
    cleaned = mgr.cleanup_orphaned_sync()
    assert cleaned == 1
    assert cancel_ev.is_set() is True
    assert orphan_meta.status == "closed"
    assert not any(
        row["session_id"] == "code_orphan" for row in list_active_coding_sessions()
    )
    assert (
        _load_external_session_id(
            agent="claude_code", session_id="acp:code_orphan", workdir=str(ws)
        )
        == ""
    )

    # 3. nanobot.py omits host exec_start/exec_process in strict Docker-only mode (allow_host_fallback=False).
    reg_strict = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            reg_strict,
            allowed_dir=ws,
            restrict_runtime_to_workspace=False,
            exec_cfg=ExecToolConfig(allow_host_fallback=False),
        )
    )
    assert reg_strict.has("exec_start") is False
    assert reg_strict.has("exec_process") is False

    reg_host_ok = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            reg_host_ok,
            allowed_dir=ws,
            restrict_runtime_to_workspace=False,
            exec_cfg=ExecToolConfig(allow_host_fallback=True),
        )
    )
    assert reg_host_ok.has("exec_start") is True
    assert reg_host_ok.has("exec_process") is True

    # 4. SandboxedExecTool permits container /tmp & $HOME while still blocking /etc,
    #    and ExecTool anchors workspace_root & strips secrets even when restrict_to_workspace=False.
    sbx = SandboxedExecTool(working_dir=str(ws), restrict_to_workspace=True)
    assert (
        sbx._guard_command(
            "echo hi > /tmp/out.txt && echo $HOME", str(ws), allow_container_tmp=True
        )
        is None
    )
    assert (
        sbx._guard_command("echo hi > /tmp/out.txt", str(ws), allow_container_tmp=False)
        is not None
    )
    assert (
        sbx._guard_command("cat /etc/passwd", str(ws), allow_container_tmp=True)
        is not None
    )
    # Linux-style /tmp workspace sibling escapes must still be blocked even with allow_container_tmp=True.
    linux_tmp_ws = Path("/tmp/annolid_ci_runner_dir/ws_case")
    sbx_tmp = SandboxedExecTool(
        working_dir=str(linux_tmp_ws), restrict_to_workspace=True
    )
    assert (
        sbx_tmp._guard_command(
            f"cat {linux_tmp_ws.parent / 'ws_case_outside.txt'}",
            str(linux_tmp_ws),
            allow_container_tmp=True,
        )
        is not None
    )
    assert (
        sbx_tmp._guard_command(
            "echo hi > /tmp/scratch_only.txt",
            str(linux_tmp_ws),
            allow_container_tmp=True,
        )
        is None
    )

    anchored = ExecTool(working_dir=None, restrict_to_workspace=True)
    assert anchored._guard_command("ls", "/etc") is not None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak-check")
    unrestricted = ExecTool(working_dir=str(ws), restrict_to_workspace=False)
    env_check = asyncio.run(
        unrestricted.execute(
            'sh -c \'printf "%s" "${OPENAI_API_KEY:-CLEAN}"\'',
            working_dir=str(ws),
        )
    )
    assert "CLEAN" in env_check
    assert "sk-leak-check" not in env_check
