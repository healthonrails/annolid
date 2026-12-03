"""Wave 7A regression tests: ai_chat_backend & core.agent.loop decompositions."""

from __future__ import annotations

import ast
import asyncio
import logging
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence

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
    literals: List[str] = []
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
# 1. LOC targets, sorted literal __all__, re-export parity & static hygiene
# ---------------------------------------------------------------------------


def test_wave7a_sorted_literal_all_reexports_and_loc_targets() -> None:
    from annolid.core.agent import loop as loop_mod
    from annolid.core.agent import session_store, tool_execution
    from annolid.gui.widgets import (
        ai_chat_backend,
        ai_chat_providers,
        ai_chat_tool_runner,
    )

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "core" / "agent" / "session_store.py",
        session_store,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "core" / "agent" / "tool_execution.py",
        tool_execution,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_providers.py",
        ai_chat_providers,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_tool_runner.py",
        ai_chat_tool_runner,
    )

    # LOC targets (< 1,800 LOC each).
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
    assert chat_backend_loc < 1800, (
        f"Expected ai_chat_backend.py < 1800 LOC, got {chat_backend_loc}"
    )
    assert loop_loc < 1800, f"Expected loop.py < 1800 LOC, got {loop_loc}"

    # Re-export parity on annolid.core.agent.loop.
    for sym in (
        "AgentLoopResult",
        "AgentMemoryConfig",
        "AgentToolRun",
        "InMemorySessionStore",
        "SessionStoreProtocol",
    ):
        assert getattr(loop_mod, sym) is getattr(session_store, sym), (
            f"loop.{sym} must re-export session_store.{sym}"
        )
    for sym in (
        "ThinkTagStreamParser",
        "ToolExecutionContext",
        "get_tool_execution_context",
        "reset_tool_execution_context",
        "set_tool_execution_context",
        "tool_execution_context",
    ):
        assert getattr(loop_mod, sym) is getattr(tool_execution, sym), (
            f"loop.{sym} must re-export tool_execution.{sym}"
        )

    # Mixin inheritance and re-exports on ai_chat_backend.
    assert issubclass(
        ai_chat_backend.StreamingChatTask,
        ai_chat_providers.StreamingChatProvidersMixin,
    )
    assert issubclass(
        ai_chat_backend.StreamingChatTask,
        ai_chat_tool_runner.StreamingChatToolRunnerMixin,
    )
    assert ai_chat_backend._TaskCancelledError is ai_chat_providers._TaskCancelledError


def test_wave7a_no_silent_except_pass_and_import_boundaries() -> None:
    all_touched_paths = (
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_backend.py",
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_providers.py",
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_tool_runner.py",
        REPO_ROOT / "annolid" / "core" / "agent" / "loop.py",
        REPO_ROOT / "annolid" / "core" / "agent" / "session_store.py",
        REPO_ROOT / "annolid" / "core" / "agent" / "tool_execution.py",
    )
    for path in all_touched_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name)
                    and node.type.id in ("Exception", "BaseException")
                )
                if (
                    is_broad
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Pass)
                ):
                    raise AssertionError(
                        f"Broad silent except: pass found at {path.name}:{node.lineno}"
                    )

    gui_paths = (
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_backend.py",
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_providers.py",
        REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_tool_runner.py",
    )
    forbidden_eager = (
        "annolid.core.agent",
        "pandas",
        "matplotlib",
        "torch",
        "torchvision",
        "ultralytics",
        "openai",
        "anthropic",
        "lancedb",
        "scipy",
        "sklearn",
        "skimage",
    )
    for path in gui_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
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
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_eager), (
                        f"Forbidden eager import {alias.name} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_eager), (
                    f"Forbidden eager import {node.module} in {path.name}"
                )

    core_paths = (
        REPO_ROOT / "annolid" / "core" / "agent" / "loop.py",
        REPO_ROOT / "annolid" / "core" / "agent" / "session_store.py",
        REPO_ROOT / "annolid" / "core" / "agent" / "tool_execution.py",
    )
    forbidden_core_eager = (
        "qtpy",
        "PySide6",
        "PyQt5",
        "PyQt6",
        "pandas",
        "matplotlib",
        "torch",
        "torchvision",
        "ultralytics",
        "openai",
        "anthropic",
        "lancedb",
    )
    for path in core_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_core_eager), (
                        f"Forbidden eager import {alias.name} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_core_eager), (
                    f"Forbidden eager import {node.module} in {path.name}"
                )


def test_wave7a_lean_install_subprocess_import_safety() -> None:
    core_probe = textwrap.dedent(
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
            "annolid.core.agent.session_store",
            "annolid.core.agent.tool_execution",
            "annolid.core.agent.loop",
        ):
            importlib.import_module(mod_name)
        print("WAVE7A_CORE_LEAN_OK")
        """
    )
    gui_probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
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
                        f"Blocked optional dep: {fullname}", name=fullname
                    )
                return None

        sys.meta_path.insert(0, Blocker())

        for mod_name in (
            "annolid.gui.widgets.ai_chat_providers",
            "annolid.gui.widgets.ai_chat_tool_runner",
        ):
            importlib.import_module(mod_name)
        print("WAVE7A_GUI_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"

    for label, probe_code, marker in (
        ("core", core_probe, "WAVE7A_CORE_LEAN_OK"),
        ("gui", gui_probe, "WAVE7A_GUI_LEAN_OK"),
    ):
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, (
            f"{label} lean probe failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert marker in proc.stdout


# ---------------------------------------------------------------------------
# 2. ToolExecutionContext (ContextVar async task isolation & AgentLoop wiring)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Direct unit tests for session_store & tool_execution helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 4. Direct unit tests for ai_chat_providers & ai_chat_tool_runner helpers
# ---------------------------------------------------------------------------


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
