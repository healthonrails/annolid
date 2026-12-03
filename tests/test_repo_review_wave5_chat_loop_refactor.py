"""Wave 5C regression tests: ai_chat_backend & core.agent.loop decompositions."""

from __future__ import annotations

import ast
import asyncio
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> None:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals, f"{module_path} __all__ must not be empty"
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )


# ---------------------------------------------------------------------------
# 1. Exports, LOC reductions, architecture boundaries, and Qt-free lean imports
# ---------------------------------------------------------------------------


def test_wave5c_sorted_literal_all_and_loc_reductions() -> None:
    from annolid.core.agent import memory_consolidator, subagent_orchestrator
    from annolid.gui.widgets import ai_chat_prompts
    from annolid.services import chat_media_probe

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "services" / "chat_media_probe.py",
        chat_media_probe,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_prompts.py",
        ai_chat_prompts,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "core" / "agent" / "memory_consolidator.py",
        memory_consolidator,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "core" / "agent" / "subagent_orchestrator.py",
        subagent_orchestrator,
    )

    chat_backend_loc = len(
        (REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_backend.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    loop_loc = len(
        (REPO_ROOT / "annolid" / "core" / "agent" / "loop.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    # Previously 4,842 LOC (ai_chat_backend.py) and 3,411 LOC (loop.py).
    assert chat_backend_loc < 4200, (
        f"Expected reduced ai_chat_backend.py (<4200 LOC), got {chat_backend_loc}"
    )
    assert loop_loc < 3000, f"Expected reduced loop.py (<3000 LOC), got {loop_loc}"


def test_wave5c_architecture_boundaries_and_qt_free_lean_import_safety() -> None:
    gui_paths = (
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_backend.py",
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_prompts.py",
    )
    forbidden_gui_top_level = (
        "annolid.core.agent",
        "pandas",
        "matplotlib",
        "torch",
        "ultralytics",
    )
    for path in gui_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # Zero annolid.core.agent imports anywhere in GUI chat modules.
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "annolid.core.agent"
            ):
                raise AssertionError(f"{path.name}:{node.lineno} imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("annolid.core.agent"), (
                        f"{path.name}:{node.lineno} imports {alias.name}"
                    )
        # Zero eager pandas/matplotlib/ML top-level imports.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_gui_top_level), (
                        f"Forbidden eager import {alias.name} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_gui_top_level), (
                    f"Forbidden eager import {node.module} in {path.name}"
                )

    # chat_media_probe.py must have zero Qt or GUI or pandas/matplotlib imports.
    media_probe_path = REPO_ROOT / "annolid" / "services" / "chat_media_probe.py"
    media_tree = ast.parse(
        media_probe_path.read_text(encoding="utf-8"),
        filename=str(media_probe_path),
    )
    forbidden_media_imports = (
        "qtpy",
        "PySide6",
        "PyQt5",
        "PyQt6",
        "annolid.gui",
        "pandas",
        "matplotlib",
        "torch",
        "ultralytics",
    )
    for node in ast.walk(media_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_media_imports), (
                    f"Forbidden import {alias.name} in chat_media_probe.py"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_media_imports), (
                f"Forbidden import {node.module} in chat_media_probe.py"
            )

    # Subprocess verification: import all 4 new modules + loop without Qt or optional ML extras.
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "qtpy", "PySide6", "PyQt5", "PyQt6",
            "pandas", "matplotlib",
            "torch", "torchvision", "torchaudio", "ultralytics",
            "scipy", "sklearn", "skimage", "h5py",
            "gdown", "tensorboard", "openai", "anthropic",
            "lancedb", "pyarrow", "tantivy", "fitz",
            "pyvips", "openslide", "ffpyplayer", "onnxruntime",
            "transformers", "diffusers", "accelerate", "safetensors",
            "sounddevice", "librosa", "numba", "pocket_tts",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(
                        f"Blocked optional/Qt dep: {fullname}", name=fullname
                    )
                return None

        sys.meta_path.insert(0, Blocker())

        for mod_name in (
            "annolid.services.chat_media_probe",
            "annolid.gui.widgets.ai_chat_prompts",
            "annolid.core.agent.memory_consolidator",
            "annolid.core.agent.subagent_orchestrator",
            "annolid.core.agent.loop",
        ):
            importlib.import_module(mod_name)
        print("WAVE5C_QT_FREE_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE5C_QT_FREE_LEAN_OK" in proc.stdout


def test_wave5c_backward_compatible_reexports() -> None:
    from annolid.core.agent import loop as loop_module
    from annolid.gui.widgets import ai_chat_backend, ai_chat_prompts
    from annolid.services import chat_media_probe

    prompt_reexports = (
        "InboundChatMessage",
        "NormalizedInboundPayload",
        "SENSITIVE_APPROVAL_ARG_TOKENS",
        "_AgentExecutionContext",
        "_PROMPT_FILE_CACHE",
        "_PROMPT_FILE_CACHE_LOCK",
        "_SKILL_DIR_CACHE",
        "_SKILL_DIR_CACHE_LOCK",
        "_append_selected_capabilities_prompt",
        "_list_workspace_skill_names_cached",
        "_read_text_limited_cached",
        "append_selected_capabilities_prompt",
        "build_pdf_summary_cache_key",
        "build_pdf_summary_prompts",
        "build_tutorial_output_filename",
        "format_attachment_context_summary",
        "list_workspace_skill_names_cached",
        "parse_json_object_lenient",
        "read_text_limited_cached",
        "render_slash_command_summary",
        "render_tool_run_summary",
    )
    for sym in prompt_reexports:
        assert getattr(ai_chat_backend, sym) is getattr(ai_chat_prompts, sym), (
            f"ai_chat_backend.{sym} must re-export ai_chat_prompts.{sym}"
        )

    media_reexports = (
        "build_media_payload",
        "canonical_existing_path",
        "describe_image_with_adapter",
        "extract_camera_source_from_memory_text",
        "extract_snapshot_path_from_payload",
        "extract_video_probe_summary",
        "inspect_image_attachment",
        "is_network_camera_source",
        "looks_like_network_camera_intent",
        "normalize_camera_probe_source",
        "normalize_email_recipient",
        "probe_stream_source",
        "prompt_requests_camera_email",
        "resolve_camera_source_by_intent",
        "select_preferred_camera_source",
    )
    for sym in media_reexports:
        assert getattr(ai_chat_backend, sym) is getattr(chat_media_probe, sym), (
            f"ai_chat_backend.{sym} must re-export chat_media_probe.{sym}"
        )

    # AgentLoop retains all consolidated/orchestrated method entrypoints.
    for method_name in (
        "_consolidate_memory",
        "_request_memory_consolidation",
        "_should_consolidate_memory",
        "_sync_memory_layers",
        "_parse_swarm_roles",
        "_create_default_subagent_manager",
        "_build_subagent_loop_factory",
        "_create_swarm_manager_and_run",
        "_notify_swarm_visualizer",
        "_notify_swarm_visualizer_final",
    ):
        assert hasattr(loop_module.AgentLoop, method_name), (
            f"AgentLoop missing preserved method {method_name}"
        )


# ---------------------------------------------------------------------------
# 2. Direct unit smoke tests for SessionMemoryConsolidator
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Direct unit smoke tests for SubagentSwarmOrchestrator
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Direct unit smoke tests for chat_media_probe & ai_chat_prompts
# ---------------------------------------------------------------------------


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
