"""Behavioral tests for agent loop, memory consolidator, swarm orchestrator, session store, tool execution, and chat widgets."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence
import cv2
import numpy as np
import pytest
import logging
from typing import List


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))


def test_session_memory_consolidator_direct_and_llm_monkeypatch(tmp_path: Path) -> None:
    from annolid.core.agent.loop import (
        AgentLoop,
        AgentMemoryConfig,
        InMemorySessionStore,
    )
    from annolid.core.agent.memory_consolidator import (
        SessionMemoryConsolidator,
        format_consolidation_transcript,
        is_valid_memory_update,
        normalize_history_entry,
        try_parse_json_object,
    )
    from annolid.core.agent.tools import FunctionToolRegistry

    assert try_parse_json_object('prefix {"a": 1} suffix') == {"a": 1}
    assert try_parse_json_object("not json") is None
    assert normalize_history_entry("did work").startswith("[")
    assert normalize_history_entry("[2026-01-01 00:00] ok") == "[2026-01-01 00:00] ok"
    assert is_valid_memory_update("", "- fact: value") is True
    assert is_valid_memory_update("A" * 200, "short") is False

    transcript = format_consolidation_transcript(
        [
            {"role": "user", "content": "check mouse tracking results"},
            {
                "role": "assistant",
                "content": "checked all tracks",
                "tools_used": ["read_file"],
            },
        ]
    )
    assert "USER: check mouse tracking results" in transcript
    assert "ASSISTANT [tools: read_file]: checked all tracks" in transcript

    store = InMemorySessionStore()
    cfg = AgentMemoryConfig(enabled=True, max_history_messages=32, memory_window=4)
    seen_calls: list[dict[str, Any]] = []

    async def _strict_4_arg_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Any,
    ) -> Dict[str, Any]:
        seen_calls.append(
            {
                "messages": list(messages),
                "tools": list(tools),
                "model": model,
                "on_token": on_token,
            }
        )
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_mem_1",
                    "name": "save_memory",
                    "arguments": {
                        "history_entry": "[2026-12-02 10:00] Consolidated session summary.",
                        "memory_update": "- preferred_fps: 30\n- species: mouse",
                    },
                }
            ],
        }

    consolidator = SessionMemoryConsolidator(
        memory_store=store,
        memory_config=cfg,
        workspace=tmp_path,
        llm_callable=_strict_4_arg_llm,
        model="test-model",
    )
    history = [
        {
            "role": "user",
            "content": "Discuss tracking pipeline configuration details " + str(i),
        }
        for i in range(6)
    ]
    kept = asyncio.run(
        consolidator.consolidate_memory(session_id="s-mem", history=history)
    )
    assert len(kept) == 2
    assert len(seen_calls) == 1
    assert seen_calls[0]["on_token"] is None
    assert any(m.get("role") == "user" for m in seen_calls[0]["messages"])
    assert "Consolidated session summary." in (
        tmp_path / "memory" / "HISTORY.md"
    ).read_text(encoding="utf-8")
    assert "preferred_fps: 30" in (tmp_path / "memory" / "MEMORY.md").read_text(
        encoding="utf-8"
    )
    meta = store.get_session_metadata("s-mem")
    assert meta["memory_telemetry"][-1]["outcome"] == "llm_consolidated"

    # Verify AgentLoop dynamic _llm_callable monkeypatch still flows through _memory_consolidator.
    async def _initial_llm(*_a: Any, **_kw: Any) -> Dict[str, Any]:
        return {"content": '{"history_entry":"initial","memory_update":"init"}'}

    async def _patched_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Any,
    ) -> Dict[str, Any]:
        del messages, tools, model, on_token
        return {"content": '{"history_entry":"patched","memory_update":"updated"}'}

    loop = AgentLoop(
        tools=FunctionToolRegistry(),
        llm_callable=_initial_llm,
        model="fake-model",
        workspace=str(tmp_path),
    )
    loop._llm_callable = _patched_llm
    res = asyncio.run(
        loop._request_memory_consolidation(
            transcript="USER: hello\nASSISTANT: world",
            current_memory="old",
        )
    )
    assert res["memory_update"] == "updated"


def test_subagent_swarm_orchestrator_direct_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.loop as loop_module
    from annolid.core.agent.subagent_orchestrator import (
        SubagentSwarmOrchestrator,
        build_swarm_role_prompt,
        parse_swarm_roles,
    )
    import annolid.core.agent.swarm as swarm_mod
    from annolid.core.agent.tools import FunctionToolRegistry

    assert parse_swarm_roles("Fix bug (urgent)") == [
        "Planner",
        "Researcher",
        "Coder",
        "Reviewer",
    ]
    assert parse_swarm_roles(
        "Fix bug (urgent) with specialized agents (Outliner, Writer, Reviewer)"
    ) == ["Outliner", "Writer", "Reviewer"]
    assert parse_swarm_roles("Audit (Architect & Security)") == [
        "Architect",
        "Security",
    ]
    assert parse_swarm_roles("anything", agents=["Solo"]) == ["Solo"]
    assert "TASK COMPLETE" in build_swarm_role_prompt("Security Reviewer")

    approval_cb = lambda _n, _a, _r="": True  # noqa: E731

    async def _fake_llm(*_a: Any, **_kw: Any) -> Dict[str, Any]:
        return {"content": "ok"}

    orchestrator = SubagentSwarmOrchestrator(
        tools=FunctionToolRegistry(),
        llm_callable=_fake_llm,
        model="fake-model",
        max_iterations=12,
        workspace=tmp_path,
        tool_approval_callback=approval_cb,
        get_loop_cls=lambda: loop_module.AgentLoop,
    )

    sub_mgr = orchestrator.create_default_subagent_manager()
    assert sub_mgr is not None
    sub_loop = asyncio.run(sub_mgr._loop_factory())  # type: ignore[arg-type]
    assert sub_loop._tool_approval_callback is approval_cb
    assert sub_loop._max_iterations == 10

    captured_factory_kwargs: dict[str, Any] = {}

    class _DummyLoop:
        def __init__(self, **kwargs: Any) -> None:
            captured_factory_kwargs.update(kwargs)

    monkeypatch.setattr(loop_module, "AgentLoop", _DummyLoop)
    factory = orchestrator.build_subagent_loop_factory()
    built = factory()
    assert isinstance(built, _DummyLoop)
    assert captured_factory_kwargs["max_iterations"] == 5
    assert captured_factory_kwargs["tool_approval_callback"] is approval_cb

    viz_events: list[tuple[str, str, str, dict[str, Any]]] = []
    orchestrator.notify_swarm_visualizer_final(
        session_id="swarm:Reviewer",
        raw_content="<think>checking edge cases</think>\nLooks good.",
        final_content="Looks good.",
        notify_visualizer=lambda nid, st, lbl, **kw: viz_events.append(
            (nid, st, lbl, kw)
        ),
    )
    assert len(viz_events) == 1
    assert viz_events[0][0] == "reviewer"
    assert viz_events[0][1] == "idle"
    assert viz_events[0][3]["thinking"] == "checking edge cases"
    assert viz_events[0][3]["output"] == "Looks good."

    # Non-swarm sessions do not emit visualizer final notifications.
    orchestrator.notify_swarm_visualizer_final(
        session_id="cli:default",
        raw_content="hello",
        final_content="hello",
        notify_visualizer=lambda nid, st, lbl, **kw: viz_events.append(
            (nid, st, lbl, kw)
        ),
    )
    assert len(viz_events) == 1

    registered_roles: list[str] = []

    class _FakeSwarmManager:
        def register_agent(self, agent: Any) -> None:
            registered_roles.append(agent.role)

        async def run_swarm(self, task: str, max_turns: int = 8) -> str:
            del task, max_turns
            return "swarm-finished"

    monkeypatch.setattr(swarm_mod, "SwarmManager", _FakeSwarmManager)
    swarm_out = asyncio.run(
        orchestrator.create_swarm_manager_and_run("Check repo (Planner, Reviewer)")
    )
    assert swarm_out == "swarm-finished"
    assert registered_roles == ["Planner", "Reviewer"]


def test_chat_media_probe_direct_qt_free_smoke(tmp_path: Path) -> None:
    from annolid.services import chat_media_probe as probe

    assert probe.normalize_camera_probe_source("webcam") == 0
    assert probe.normalize_camera_probe_source("2") == 2
    assert (
        probe.normalize_camera_probe_source(
            "http://10.0.0.5/img/main.cgi?next_file=main.htm"
        )
        == "http://10.0.0.5/img/video.mjpeg"
    )
    assert (
        probe.normalize_camera_probe_source(
            "rtsp://cam.local/live", rtsp_transport="tcp"
        )
        == "rtsp://cam.local/live?rtsp_transport=tcp"
    )

    assert probe.is_network_camera_source("rtsp://192.168.1.9/stream") is True
    assert probe.is_network_camera_source("0") is False
    assert probe.looks_like_network_camera_intent("check wireless rtsp stream") is True
    assert (
        probe.infer_realtime_camera_intent(
            camera_source="", prompt="start blink detection", classify_eye_blinks=True
        )
        == "blink"
    )
    assert (
        probe.infer_stream_probe_intent(
            camera_source="", prompt="probe IP camera stream"
        )
        == "network"
    )
    assert (
        probe.extract_camera_source_from_memory_text(
            "old: rtsp://10.0.0.1/a\nlatest: http://10.0.0.2/img/video.mjpeg."
        )
        == "http://10.0.0.2/img/video.mjpeg"
    )
    assert (
        probe.select_preferred_camera_source(
            "", ["0", "rtsp://10.0.0.5/stream"], prefer_network=True
        )
        == "rtsp://10.0.0.5/stream"
    )

    # Image attachment inspection + media payload.
    img_path = tmp_path / "sample.png"
    img_arr = np.full((24, 32, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), img_arr)
    info = probe.inspect_image_attachment(img_path)
    assert info["ok"] is True
    assert info["width"] == 32
    assert info["height"] == 24
    assert probe.build_media_payload(str(img_path)) == [str(img_path)]
    assert probe.canonical_existing_path(img_path) == str(img_path.resolve())
    assert probe.inspect_image_attachment(tmp_path / "missing.png")["ok"] is False

    # Video probing & single-frame extraction + stream probe snapshot capture.
    vid_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (32, 24),
    )
    try:
        for _ in range(3):
            writer.write(img_arr)
    finally:
        writer.release()

    extracted_frame = tmp_path / "extracted.png"
    vid_summary = probe.extract_video_probe_summary(
        vid_path, extract_frame_to=extracted_frame, frame_index=0
    )
    assert vid_summary["ok"] is True
    assert vid_summary["width"] == 32
    assert vid_summary["height"] == 24
    assert extracted_frame.exists()

    snap_dir = tmp_path / "snaps"
    stream_res = probe.probe_stream_source(
        str(vid_path),
        save_snapshot=True,
        snapshots_dir_provider=lambda: snap_dir,
    )
    assert stream_res["ok"] is True
    assert stream_res["got_frame"] is True
    assert Path(stream_res["snapshot_path"]).exists()

    # Email & Sim2Real sandbox path validation helpers.
    assert probe.normalize_email_recipient("Alice <alice@example.com>") == (
        "alice@example.com"
    )
    assert probe.normalize_email_recipient("invalid address") == ""
    assert probe.prompt_requests_camera_email("send snapshot email to me") is True
    assert (
        probe.extract_snapshot_path_from_payload(
            {"steps": {"capture": {"snapshot_path": "/tmp/a.jpg"}}}
        )
        == "/tmp/a.jpg"
    )
    ws = tmp_path / "workspace"
    ws.mkdir()
    err_payload, _proj, _vids = probe.resolve_sim2real_studio_inputs(
        project_dir="../outside",
        example_videos=[],
        workspace=ws,
        allowed_read_roots=[],
        resolve_video_path=lambda p: (p, None),
    )
    assert err_payload is not None and err_payload["ok"] is False


def test_ai_chat_prompts_direct_smoke(tmp_path: Path) -> None:
    from annolid.gui.widgets import ai_chat_prompts as prompts

    # Cached text reader & skill listing.
    note_file = tmp_path / "note.md"
    note_file.write_text("0123456789ABCDEF", encoding="utf-8")
    assert prompts.read_text_limited_cached(note_file, 10).endswith("...[truncated]")

    skills_dir = tmp_path / "skills"
    (skills_dir / "alpha").mkdir(parents=True)
    assert prompts.list_workspace_skill_names_cached(skills_dir) == []
    (skills_dir / "alpha" / "SKILL.md").write_text("# alpha\n", encoding="utf-8")
    assert prompts.list_workspace_skill_names_cached(skills_dir) == ["alpha"]

    # Prompt capability appending & inbound normalization.
    merged = prompts.append_selected_capabilities_prompt(
        "Base system prompt.",
        selected_skill_names=["alpha"],
        selected_tool_names=["read_file"],
    )
    assert "## Selected Skills" in merged and "`alpha`" in merged
    assert "## Selected Tools" in merged and "`read_file`" in merged

    inbound = prompts.InboundChatMessage(
        direction="inbound",
        prompt="hello",
        image_path="",
        provider="openai",
        model="gpt-5",
        session_id="gui:test",
        chat_mode="default",
        show_tool_trace=True,
        enable_web_tools=False,
        settings={"k": "v"},
        selected_skill_names=["alpha"],
        selected_tool_names=["read_file"],
    )
    norm = prompts.normalize_inbound_chat_inputs(
        prompt="ignored",
        image_path=None,
        model="default-m",
        provider="ollama",
        settings=None,
        session_id="fallback",
        show_tool_trace=False,
        enable_web_tools=True,
        chat_mode="default",
        inbound=inbound,
    )
    assert norm.prompt == "hello"
    assert norm.provider == "openai"
    assert norm.selected_skill_names == ["alpha"]
    assert norm.selected_tool_names == ["read_file"]

    # Tool approval sanitization & cron schedule confirmation guard.
    preview = prompts.format_tool_approval_args_preview(
        {"path": "/tmp/a.txt", "api_key": "sk-secret", "token": "tok-123"}
    )
    assert "[REDACTED]" in preview
    assert "sk-secret" not in preview
    assert "tok-123" not in preview

    rejected = prompts.enforce_cron_schedule_confirmation(
        text="Done! Scheduled email with Job ID abc12345.",
        prompt="please schedule an email reminder",
        tool_runs=[],
    )
    assert "couldn't confirm" in rejected.lower()

    confirmed_run = SimpleNamespace(
        name="cron",
        arguments={"action": "add"},
        result="Created job (id: job_999999)",
    )
    kept_text = prompts.enforce_cron_schedule_confirmation(
        text="Scheduled email with Job ID job_999999.",
        prompt="please schedule an email reminder",
        tool_runs=[confirmed_run],
    )
    assert "job_999999" in kept_text and "mismatch" not in kept_text.lower()

    # Pure rendering, PDF prompt, tutorial naming, and lenient JSON helpers.
    sys_p, usr_p = prompts.build_pdf_summary_prompts(
        user_request="explain like Andrew Ng",
        max_chars=1200,
        pdf_path="/tmp/p.pdf",
        focus_label="abstract",
        excerpt="Paper abstract text.",
    )
    assert "Core idea" in sys_p
    assert "Andrew Ng-style" in usr_p
    assert (
        prompts.build_tutorial_output_filename(
            "SAM3 Tracking!", now=datetime(2026, 12, 2, 10, 30, 0)
        )
        == "annolid_tutorial_sam3_tracking_20261202_103000.md"
    )
    assert prompts.parse_json_object_lenient('text {"ok": true} end') == {"ok": True}
    assert (
        prompts.render_slash_command_summary("track", {"model": "sam3", "_priv": 1})
        == "/track (model=sam3)"
    )
    assert "`read_file`" in prompts.render_tool_run_summary(
        [SimpleNamespace(name="read_file", result="42 lines")]
    )
    assert "## Attached Media" in prompts.format_attachment_context_summary(
        ["/tmp/a.png", "/tmp/a.png"]
    )


def test_tool_execution_context_async_task_isolation_and_reset() -> None:
    from annolid.core.agent.tool_execution import (
        ToolExecutionContext,
        get_tool_execution_context,
        tool_execution_context,
    )
    from annolid.core.agent.tools.common import get_turn_tool_context

    assert get_tool_execution_context() is None

    async def _worker(tag: str, delay: float) -> tuple[str, str, str, int]:
        ctx = ToolExecutionContext(
            session_id=f"sess:{tag}",
            workspace=f"/tmp/ws_{tag}",
            channel=f"chan_{tag}",
            chat_id=f"chat_{tag}",
            turn_id=f"turn_{tag}",
            iteration=1,
            metadata={"tag": tag},
        )
        with tool_execution_context(ctx) as active:
            assert active is ctx
            await asyncio.sleep(delay)
            cur = get_tool_execution_context()
            assert cur is not None
            turn_ctx = get_turn_tool_context()
            assert turn_ctx == (f"chan_{tag}", f"chat_{tag}")
            next_ctx = cur.with_iteration(2)
            assert next_ctx.iteration == 2
            assert next_ctx.session_id == f"sess:{tag}"
            return cur.session_id, cur.channel, cur.turn_id, next_ctx.iteration

    async def _run_parallel() -> List[tuple[str, str, str, int]]:
        return list(
            await asyncio.gather(
                _worker("alpha", 0.03),
                _worker("beta", 0.01),
                _worker("gamma", 0.02),
            )
        )

    results = asyncio.run(_run_parallel())
    assert results == [
        ("sess:alpha", "chan_alpha", "turn_alpha", 2),
        ("sess:beta", "chan_beta", "turn_beta", 2),
        ("sess:gamma", "chan_gamma", "turn_gamma", 2),
    ]
    assert get_tool_execution_context() is None

    # Context resets cleanly even when an exception escapes the block.
    with pytest.raises(RuntimeError, match="boom"):
        with tool_execution_context(
            ToolExecutionContext(session_id="err-sess", channel="gui", chat_id="c1")
        ):
            assert get_tool_execution_context() is not None
            raise RuntimeError("boom")
    assert get_tool_execution_context() is None


def test_agent_loop_propagates_tool_execution_context_during_tool_call(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.loop import AgentLoop, get_tool_execution_context
    from annolid.core.agent.tools import FunctionToolRegistry
    from annolid.core.agent.tools.function_base import FunctionTool

    seen_contexts: List[Any] = []

    class _InspectContextTool(FunctionTool):
        @property
        def name(self) -> str:
            return "inspect_ctx"

        @property
        def description(self) -> str:
            return "Inspect active ToolExecutionContext"

        @property
        def parameters(self) -> Dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **_kwargs: Any) -> str:
            seen_contexts.append(get_tool_execution_context())
            return '{"ok": true}'

    call_count = {"n": 0}

    async def _llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Any,
    ) -> Dict[str, Any]:
        del messages, tools, model, on_token
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "inspect_ctx", "arguments": {}},
                ],
            }
        return {"content": "done", "tool_calls": []}

    registry = FunctionToolRegistry()
    registry.register(_InspectContextTool())
    loop = AgentLoop(
        tools=registry,
        llm_callable=_llm,
        model="fake-model",
        workspace=str(tmp_path),
    )
    res = asyncio.run(
        loop.run(
            "check context",
            session_id="gui:ctx-session",
            channel="gui",
            chat_id="annolid_bot",
            inbound_metadata={"turn_id": "turn-42", "parent_id": "parent-1"},
        )
    )
    assert res.content == "done"
    assert len(seen_contexts) == 1
    ctx = seen_contexts[0]
    assert ctx is not None
    assert ctx.session_id == "gui:ctx-session"
    assert ctx.workspace == str(tmp_path)
    assert ctx.channel == "gui"
    assert ctx.chat_id == "annolid_bot"
    assert ctx.turn_id == "turn-42"
    assert ctx.parent_id == "parent-1"
    assert ctx.iteration == 1
    assert get_tool_execution_context() is None


def test_session_store_history_windowing_and_turn_persistence_helpers() -> None:
    from annolid.core.agent.session_store import (
        AgentLoopResult,
        AgentToolRun,
        InMemorySessionStore,
        build_turn_snapshot_payload,
        compute_turn_profile_summary,
        extract_tools_used,
        persist_completed_turn_history,
        persist_early_user_turn,
        rollback_early_user_turn,
        sanitize_history_messages,
        window_history_messages,
    )

    runs = [
        AgentToolRun(call_id="1", name="read_file", arguments={}, result="a"),
        AgentToolRun(call_id="2", name="read_file", arguments={}, result="b"),
        AgentToolRun(call_id="3", name="list_dir", arguments={}, result="c"),
    ]
    assert extract_tools_used(runs) == ["read_file", "list_dir"]

    raw_msgs: List[Any] = [
        {"role": "user", "content": "one"},
        {"role": "", "content": "drop-empty-role"},
        "not-a-mapping",
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]
    assert [m["content"] for m in sanitize_history_messages(raw_msgs)] == [
        "one",
        "two",
        "three",
    ]
    assert [
        m["content"] for m in window_history_messages(raw_msgs, max_messages=2)
    ] == [
        "two",
        "three",
    ]

    store = InMemorySessionStore()
    sync_reasons: List[str] = []
    persisted = persist_early_user_turn(
        store,
        session_id="s1",
        user_message_text="hello world",
        max_messages=10,
        sync_memory_layers=lambda **kw: sync_reasons.append(str(kw["reason"])),
        turn_id="t1",
    )
    assert persisted is True
    assert len(store.get_history("s1")) == 1

    # Rollback removes early user-only turn when final text is empty and no tools ran.
    rolled_back = rollback_early_user_turn(
        store,
        session_id="s1",
        user_message_text="hello world",
        final_text="",
        tool_runs=[],
        max_messages=10,
        sync_memory_layers=lambda **kw: sync_reasons.append(str(kw["reason"])),
        turn_id="t1",
    )
    assert rolled_back is True
    assert store.get_history("s1") == []

    # Completed turn persistence appends user + assistant with tools_used.
    persist_completed_turn_history(
        store,
        session_id="s1",
        user_message_text="inspect file",
        final_content="All clean.",
        tool_runs=runs,
        user_persisted_early=False,
        max_messages=10,
        sync_memory_layers=lambda **kw: sync_reasons.append(str(kw["reason"])),
        turn_id="t2",
    )
    hist = store.get_history("s1")
    assert len(hist) == 2
    assert hist[1]["tools_used"] == ["read_file", "list_dir"]

    b_name, b_ms, other_ms = compute_turn_profile_summary(
        total_ms=100.0,
        mcp_connect_ms=5.0,
        message_build_ms=10.0,
        llm_total_ms=60.0,
        tool_exec_total_ms=15.0,
    )
    assert b_name == "llm"
    assert b_ms == 60.0
    assert other_ms == 10.0

    snap = build_turn_snapshot_payload(
        session_id="s1",
        turn_id="t2",
        provider="openai",
        model="gpt-5",
        result=AgentLoopResult(
            content="All clean.",
            messages=[],
            iterations=2,
            tool_runs=tuple(runs),
            stopped_reason="done",
        ),
        total_ms=100.0,
        mcp_connect_ms=5.0,
        message_build_ms=10.0,
        llm_total_ms=60.0,
        tool_exec_total_ms=15.0,
        tool_call_count=3,
        empty_final_repair_passes=0,
        bottleneck_name=b_name,
        bottleneck_ms=b_ms,
        other_ms=other_ms,
        context_compaction_runs=1,
        context_messages_trimmed=4,
    )
    assert snap["tools_invoked"] == ["list_dir", "read_file"]
    assert snap["tool_usage_counts"] == {"read_file": 2, "list_dir": 1}
    assert snap["context_compaction"]["messages_trimmed"] == 4


def test_tool_execution_pure_helpers() -> None:
    from annolid.core.agent.tool_execution import (
        apply_reasoning_content,
        build_max_iterations_fallback_message,
        build_tool_cycle_signature,
        build_unknown_tool_recovery_message,
        evaluate_high_risk_block_reason,
        extract_think_tags,
        extract_tool_calls_from_response,
        format_openai_tool_call,
        format_tool_hint,
        has_explicit_high_risk_intent,
        strip_think_tags,
    )

    resp: Dict[str, Any] = {"content": "Answer", "reasoning_content": "step 1"}
    text, reasoning = apply_reasoning_content(resp)
    assert reasoning == "step 1"
    assert extract_think_tags(text) == "step 1"
    assert strip_think_tags(text) == "Answer"

    extracted = extract_tool_calls_from_response(
        {
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }
            ]
        }
    )
    assert extracted == [
        {"id": "call_1", "name": "read_file", "arguments": '{"path":"a.py"}'}
    ]
    openai_call = format_openai_tool_call(
        {"id": "c1", "name": "read_file", "arguments": {"path": "a.py"}}
    )
    assert openai_call["type"] == "function"
    assert openai_call["function"]["name"] == "read_file"
    assert (
        format_tool_hint([{"name": "read_file", "arguments": {"path": "foo.py"}}])
        == 'read_file("foo.py")'
    )
    assert build_tool_cycle_signature(
        [{"name": "read_file", "arguments": {"b": 2, "a": 1}}]
    ) == ('read_file:{"a": 1, "b": 2}',)

    recovery = build_unknown_tool_recovery_message(
        raw_extracted_calls=[{"name": "ghost_tool"}],
        tool_definitions=[{"function": {"name": "read_file"}}],
        registered_tool_names=["read_file"],
    )
    assert recovery is not None
    assert "ghost_tool" in recovery["content"]
    assert "read_file" in recovery["content"]

    assert "read_file" in build_max_iterations_fallback_message(
        iteration=3,
        tool_runs=[SimpleNamespace(name="read_file")],
    )

    assert has_explicit_high_risk_intent("I explicitly authorize high-risk execution")
    assert not has_explicit_high_risk_intent("check status")
    blocked = evaluate_high_risk_block_reason(
        tool_name="email",
        executed_tools={"exec"},
        explicit_high_risk_intent=False,
        strict_runtime_tool_guard=True,
        runtime_exec_tools=frozenset({"exec"}),
        messaging_tools=frozenset({"email"}),
        automation_tools=frozenset({"cron"}),
        runtime_automation_tools=frozenset({"spawn"}),
    )
    assert "Blocked by safety policy" in blocked


def test_ai_chat_providers_helpers_and_debug_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.gui.widgets import ai_chat_providers as providers

    assert providers.normalize_turn_status("  Running ") == "running"
    assert providers.is_cancelled_message_allowed(False, "hello") is True
    assert providers.is_cancelled_message_allowed(True, "hello") is False
    assert providers.is_cancelled_message_allowed(True, "Stopped by user.") is True
    assert (
        providers.resolve_cli_runtime_label("antigravity_cli")
        == "Antigravity CLI runtime"
    )
    assert providers.resolve_cli_runtime_label("codex_cli") == "Codex CLI runtime"

    # resolve_configured_mcp_servers logs config errors at DEBUG instead of silent pass.
    annolid_logger = logging.getLogger("annolid")
    old_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            merged = providers.resolve_configured_mcp_servers(
                load_config_fn=lambda: (_ for _ in ()).throw(RuntimeError("cfg boom")),
                settings={"tools": {"mcp_servers": {"browser": {"url": "http://x"}}}},
            )
    finally:
        annolid_logger.propagate = old_propagate

    assert merged == {"browser": {"url": "http://x"}}
    assert any("cfg boom" in rec.getMessage() for rec in caplog.records)

    assert (
        providers.should_skip_direct_gui_fallback_for_pdf(
            "summarize source: paper.pdf",
            "I cannot access local files",
            looks_like_local_access_refusal_fn=lambda _t: True,
            looks_like_pdf_summary_request_fn=lambda _p: False,
        )
        is True
    )
    assert (
        providers.should_return_live_web_failure(
            "I think maybe 70F",
            tool_first_missed=True,
            failed_lookup=False,
            tool_run_count=0,
            is_web_refusal_fn=lambda _t: False,
        )
        is True
    )
    assert (
        providers.should_return_live_web_failure(
            "Verified 70F",
            tool_first_missed=True,
            failed_lookup=False,
            tool_run_count=1,
            is_web_refusal_fn=lambda _t: False,
        )
        is False
    )
    assert (
        providers.format_final_text_with_tool_trace(
            "Answer",
            show_tool_trace=True,
            tool_runs=[SimpleNamespace(name="read_file")],
            format_tool_trace_fn=lambda _runs: "Tools: read_file",
        )
        == "Answer\n\nTools: read_file"
    )


def test_ai_chat_tool_runner_helpers() -> None:
    from annolid.gui.widgets import ai_chat_tool_runner as runner

    approval = runner.build_tool_approval_payload(
        "delete_file",
        {"path": "/tmp/a.txt", "api_key": "sk-top-secret"},
        "deletes files",
    )
    assert approval["tool_name"] == "delete_file"
    assert approval["reason"] == "deletes files"
    assert "[REDACTED]" in approval["args_preview"]
    assert "sk-top-secret" not in approval["args_preview"]

    class _FakeBusMsg:
        def __init__(self, channel: str, chat_id: str) -> None:
            self.channel = channel
            self.chat_id = chat_id

    assert runner.resolve_inbound_channel_chat_id(
        _FakeBusMsg("slack", "C123"), bus_message_cls=_FakeBusMsg
    ) == ("slack", "C123")
    assert runner.resolve_inbound_channel_chat_id(None) == ("gui", "annolid_bot")

    fake_host = SimpleNamespace(
        realtime_manager=SimpleNamespace(
            _bot_email_to="lab@example.com",
            _last_realtime_camera_source="rtsp://10.0.0.4/live",
            realtime_control_widget=SimpleNamespace(
                bot_email_to_edit=SimpleNamespace(text=lambda: "alt@example.com"),
                camera_edit=SimpleNamespace(text=lambda: "0"),
            ),
        ),
        _config={"realtime": {"camera_index": "1"}},
    )
    fake_widget = SimpleNamespace(host_window_widget=fake_host)
    assert runner.extract_host_window(fake_widget) is fake_host
    assert runner.collect_host_email_candidates(fake_widget) == [
        "lab@example.com",
        "alt@example.com",
    ]
    assert runner.collect_host_camera_candidates(fake_widget) == [
        "rtsp://10.0.0.4/live",
        "0",
        "1",
    ]

    cmd = {
        "name": "check_stream_source",
        "args": {"_email_requested_without_recipient": True},
    }
    payload = {"snapshot_path": "/tmp/snap.jpg"}
    out = runner.format_direct_gui_command_output(
        cmd, {"message": "Probe OK.", "payload": payload}
    )
    assert "no recipient is configured" in out.lower()
    assert payload["snapshot_path_intercepted"] == "/tmp/snap.jpg"
