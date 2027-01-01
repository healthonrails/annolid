"""Comprehensive regression and SOTA feature tests for Annolid Bot upgrades."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from annolid.core.agent.bus.service import AgentBusService
from annolid.core.agent.config.schema import ToolPolicyConfig, ToolsConfig
from annolid.core.agent.config.secrets import is_sensitive_path
from annolid.core.agent.context_compaction import (
    has_unresolved_tool_tasks,
    plan_context_compaction,
)
from annolid.core.agent.dream_memory import DreamMemoryManager
from annolid.core.agent.gui_backend.command_registry import (
    parse_direct_slash_command,
)
from annolid.core.agent.gui_backend.provider_fallback import run_provider_fallback
from annolid.core.agent.gui_backend.session_io import (
    decode_outbound_chat_event,
    emit_progress,
)
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.memory_store.store import WorkspaceMemoryStore
from annolid.core.agent.meta_learning import AgentMetaLearner
from annolid.core.agent.providers.model_capabilities import resolve_model_capabilities
from annolid.core.agent.providers.openai_codex_provider import (
    OpenAICodexProvider,
    _prompt_cache_key,
    resolve_openai_codex,
)
from annolid.core.agent.providers.openai_compat import (
    OpenAICompatProvider,
    resolve_openai_compat,
)
from annolid.core.agent.providers.openai_stream_utils import (
    apply_reasoning_effort,
    extract_openai_usage,
)
from annolid.core.agent.providers.registry import find_gateway
from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider
from annolid.core.agent.routines import RoutineStore
from annolid.core.agent.security_audit import run_agent_security_audit
from annolid.core.agent.security_redaction import (
    detect_secret_categories,
    redact_secrets,
)
from annolid.core.agent.skills import AgentSkillsLoader
from annolid.core.agent.swarm import (
    SwarmAgent,
    SwarmManager,
    cancel_active_swarm,
    list_active_swarms,
)
from annolid.core.agent.swarm_budget import classify_swarm_task
from annolid.core.agent.tool_call_utils import sanitize_tool_call_requests
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.memory import MemorySetTool
from annolid.core.agent.tools.policy import (
    build_tool_permission_context,
    resolve_allowed_tools,
)
from annolid.core.agent.tools.swarm_tool import SwarmTool
from annolid.services.chat_bot_commands import (
    compile_and_save_routine_recorder,
    create_routine_recorder,
    run_chat_memory_command,
    run_chat_remember_command,
    run_chat_routine_command,
    run_chat_swarm_control_command,
)
from annolid.services.diagnostics import redact_secrets_in_text
from annolid.utils.llm_settings import LLMConfig


class _EchoTool(FunctionTool):
    def __init__(self, tool_name: str = "echo", *, read_only: bool = True) -> None:
        self._name = tool_name
        self._read_only = read_only

    @property
    def name(self) -> str:
        return self._name

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def description(self) -> str:
        return f"Test tool {self._name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"value": {"type": "string"}},
        }

    async def execute(self, value: str = "", **kwargs: Any) -> str:
        del kwargs
        return f"{self._name}:{value}"


# ---------------------------------------------------------------------------
# 1. Vault-vs-Memory Secret Redaction & Security Audit
# ---------------------------------------------------------------------------


def test_unified_secret_redaction_and_vault_boundary(tmp_path: Path) -> None:
    sample = (
        "xai-1234567890abcdef1234 "
        "nvapi-ABCDEF1234567890abcdef "
        "gsk_1234567890abcdef1234 "
        "Authorization: Bearer topsecretbearer123 "
        "https://api.example.com/v1/run?api_key=my_query_key&ok=1 "
        "customVaultSecretValue99"
    )
    cats = detect_secret_categories(sample, extra_secrets=["customVaultSecretValue99"])
    assert "provider_api_key" in cats
    assert "url_query_secret" in cats
    assert "vault_secret" in cats

    cleaned = redact_secrets(sample, extra_secrets=["customVaultSecretValue99"])
    for secret in (
        "1234567890abcdef1234",
        "ABCDEF1234567890abcdef",
        "topsecretbearer123",
        "my_query_key",
        "customVaultSecretValue99",
    ):
        assert secret not in cleaned

    # Diagnostics bundle redactor also covers xai-, nvapi-, gsk_, and URL query params.
    diag_cleaned = redact_secrets_in_text(sample)
    assert "1234567890abcdef1234" not in diag_cleaned
    assert "my_query_key" not in diag_cleaned

    # AgentBusService redacts URL query secrets and Bearer tokens.
    bus_cleaned = AgentBusService._redact_sensitive_text(
        "Check https://api.example.com/data?api_key=leaked12345&x=1 with Bearer abcdef123456"
    )
    assert "leaked12345" not in bus_cleaned
    assert "abcdef123456" not in bus_cleaned

    # MemorySetTool blocks raw credentials from entering MEMORY.md.
    tool = MemorySetTool(workspace=tmp_path)
    blocked = json.loads(
        asyncio.run(tool.execute(note="My xAI key is xai-1234567890abcdef1234"))
    )
    assert blocked["ok"] is False
    assert blocked["blocked_secret"] is True
    assert not (tmp_path / "memory" / "MEMORY.md").exists()

    # WorkspaceMemoryStore scrubs secrets even on direct writes and supports DREAMS.md.
    store = WorkspaceMemoryStore(tmp_path)
    store.append_history("Called API with xai-1234567890abcdef1234 successfully")
    hist_text = (tmp_path / "memory" / "HISTORY.md").read_text(encoding="utf-8")
    assert "1234567890abcdef1234" not in hist_text
    assert "<redacted>" in hist_text

    (tmp_path / "memory" / "DREAMS.md").write_text(
        "## Deep Sleep\n- mouse grooming motif\n", encoding="utf-8"
    )
    got = store.memory_get("DREAMS.md")
    assert "mouse grooming motif" in got["content"]
    hits = store.memory_search("grooming motif")
    assert any(h["path"] == "memory/DREAMS.md" for h in hits)


def test_secret_path_detection_and_security_audit_provider_http(tmp_path: Path) -> None:
    assert is_sensitive_path("providers.xai.extra_headers.Authorization") is True
    assert is_sensitive_path("providers.xai.extra_headers.X-Api-Key") is True
    assert is_sensitive_path("tools.mcp_servers.github.env.GITHUB_TOKEN") is True
    assert is_sensitive_path("tools.mcp_servers.xai.env.XAI_API_KEY") is True
    assert is_sensitive_path("providers.xai.api_base") is False

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "providers": {
                    "xai": {"api_base": "http://remote-llm.example.com/v1"},
                    "ollama": {"api_base": "http://127.0.0.1:11434/v1"},
                }
            }
        ),
        encoding="utf-8",
    )
    audit = run_agent_security_audit(config_path=cfg_path)
    ids = [item["check_id"] for item in audit["findings"]]
    assert "provider-plaintext-http-xai" in ids
    assert "provider-plaintext-http-ollama" not in ids
    # No duplicate check_ids for runtime-with-messaging-or-automation.
    assert ids.count("runtime-with-messaging-or-automation") <= 1


# ---------------------------------------------------------------------------
# 2. xAI / Grok Capabilities, Streaming-with-Tools & Reasoning
# ---------------------------------------------------------------------------


def test_xai_grok_capabilities_and_streaming_with_tools() -> None:
    fake_xai_key = "xai-" + "test" + "000000000000"
    spec = find_gateway(api_key=fake_xai_key)
    assert spec is not None and spec.name == "xai"
    spec_base = find_gateway(api_base="https://api.x.ai/v1")
    assert spec_base is not None and spec_base.name == "xai"

    # Grok 4 is always-on reasoning and rejects reasoning_effort param.
    grok4_caps = resolve_model_capabilities(provider="xai", model="grok-4")
    assert grok4_caps.reasoning_mode == "always_on"
    assert grok4_caps.supports_grok_conv_cache is True
    payload_g4: Dict[str, Any] = {}
    assert (
        apply_reasoning_effort(
            payload_g4, reasoning_effort="high", provider_name="xai", model="grok-4"
        )
        == ""
    )
    assert "reasoning_effort" not in payload_g4

    # Grok 3 mini maps effort to low/high.
    payload_g3: Dict[str, Any] = {}
    assert (
        apply_reasoning_effort(
            payload_g3,
            reasoning_effort="medium",
            provider_name="xai",
            model="grok-3-mini",
        )
        == "high"
    )
    assert payload_g3["reasoning_effort"] == "high"

    # GPT-5 omits custom temperature.
    gpt5_caps = resolve_model_capabilities(provider="openai", model="gpt-5")
    assert gpt5_caps.supports_temperature is False

    # OpenAICompatProvider strips `xai/` prefix, streams WITH tools, parses reasoning & cached usage.
    captured_payloads: List[Dict[str, Any]] = []

    async def _fake_stream():
        yield {
            "choices": [
                {
                    "delta": {
                        "reasoning": "checking tools",
                        "content": "Let me check.",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_grok_1",
                                "function": {"name": "echo", "arguments": '{"value":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        }
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"ok"}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 12},
            },
        }

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_payloads.append(dict(kwargs))
            return _fake_stream()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="xai",
        model="xai/grok-4",
        params={
            "api_key": fake_xai_key,
            "reasoning_effort": "high",
            "session_id": "sess-grok-1",
        },
    )
    resolved = resolve_openai_compat(cfg)
    provider = OpenAICompatProvider(
        resolved=resolved, client_factory=lambda _r: fake_client
    )
    tokens: List[str] = []
    resp = asyncio.run(
        provider.chat(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "echo"}}],
            on_token=tokens.append,
        )
    )
    assert captured_payloads[0]["model"] == "grok-4"
    assert captured_payloads[0]["stream"] is True
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}
    assert "reasoning_effort" not in captured_payloads[0]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "echo"
    assert resp.tool_calls[0].arguments == {"value": "ok"}
    assert resp.reasoning_content == "checking tools"
    assert resp.usage["cached_tokens"] == 64
    assert resp.usage["reasoning_tokens"] == 12
    assert any("<think>checking tools</think>" in t for t in tokens)

    # Usage helper handles cached + reasoning token details cleanly.
    usage = extract_openai_usage(
        {
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "total_tokens": 60,
            "prompt_tokens_details": {"cached_tokens": 30},
        }
    )
    assert usage["cached_tokens"] == 30


def test_codex_prompt_cache_key_stability_and_anthropic_thinking() -> None:
    turn1 = [
        {"role": "system", "content": "You are Annolid."},
        {"role": "user", "content": "Inspect dataset A"},
    ]
    turn2 = [
        *turn1,
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Now train YOLO"},
    ]
    assert _prompt_cache_key(turn1) == _prompt_cache_key(turn2)

    cfg = LLMConfig(
        provider="openai_codex",
        model="openai-codex/gpt-5.4",
        params={"reasoning_effort": "high", "transport": "sse"},
    )
    resolved = resolve_openai_codex(cfg)
    assert resolved.reasoning_effort == "high"
    captured_body: Dict[str, Any] = {}

    async def _fake_request(
        url, headers, body, *, transport="sse", timeout_seconds=60.0, on_token=None
    ):  # noqa: ANN001
        del url, headers, transport, timeout_seconds, on_token
        captured_body.update(body)
        return ("ok", [], "stop", "")

    codex = OpenAICodexProvider(
        resolved=resolved,
        token_getter=lambda: SimpleNamespace(account_id="acc", access="tok"),
        request_callable=_fake_request,
    )
    asyncio.run(codex.chat(messages=turn1))
    assert captured_body["reasoning"] == {"effort": "high", "summary": "auto"}

    # Anthropic provider forwards thinking budget and drops custom temperature.
    anth_payloads: List[Dict[str, Any]] = []

    class _FakeAnthropicMessages:
        async def create(self, **kwargs: Any) -> Any:
            anth_payloads.append(dict(kwargs))
            return {
                "content": [
                    {"type": "thinking", "thinking": "step 1"},
                    {"type": "text", "text": "answer"},
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 15,
                    "cache_read_input_tokens": 40,
                },
            }

    unified = UnifiedLLMProvider(
        provider_name="anthropic",
        api_key="sk-ant-test-1234567890",
        default_model="claude-sonnet-4-5",
        reasoning_effort="medium",
    )
    unified._anthropic_client = SimpleNamespace(messages=_FakeAnthropicMessages())
    anth_resp = asyncio.run(
        unified.chat(messages=[{"role": "user", "content": "think"}], max_tokens=8192)
    )
    assert anth_payloads[0]["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert "temperature" not in anth_payloads[0]
    assert anth_resp.usage["cached_tokens"] == 40

    # provider_fallback supports antigravity_cli instead of raising Unsupported provider.
    called_openai: List[str] = []
    run_provider_fallback(
        original_error=RuntimeError("transient error"),
        settings={
            "provider_definitions": {"antigravity_cli": {"kind": "antigravity_cli"}}
        },
        provider="antigravity_cli",
        model="gemini-4-neon-high",
        session_id="s1",
        fallback_timeout_retry_seconds=lambda: 10.0,
        fallback_retry_timeout_seconds=lambda: 10.0,
        run_ollama=lambda: None,
        run_openai=lambda p, _t, _m: called_openai.append(p),
        run_gemini=lambda: None,
        emit_progress=lambda _t: None,
        emit_final=lambda _m, _e: None,
        format_dependency_error=lambda s: s,
        logger=SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            exception=lambda *a, **k: None,
        ),
    )
    assert called_openai == ["antigravity_cli"]


# ---------------------------------------------------------------------------
# 3. Context Compaction, AgentLoop Cancellation, Events & Doom-Loop Guard
# ---------------------------------------------------------------------------


def test_context_compaction_never_emits_dangling_tool_calls_and_masks_observations() -> (
    None
):
    # Oversized tool output forcing aggressive compaction must NOT return dangling assistant(tool_calls).
    messages = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "Inspect big file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "read_file",
            "content": "X" * 5000,
        },
    ]
    decision = plan_context_compaction(messages, max_messages=48, max_chars=200)
    assert not has_unresolved_tool_tasks(decision.messages)
    for msg in decision.messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            call_ids = {tc["id"] for tc in msg["tool_calls"]}
            tool_ids = {
                m.get("tool_call_id")
                for m in decision.messages
                if m.get("role") == "tool"
            }
            assert call_ids.issubset(tool_ids)

    # Older verbose tool outputs are masked before hard-dropping turns.
    long_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": "A" * 2000,
        },
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "answer 3"},
    ]
    masked = plan_context_compaction(long_messages, max_messages=48, max_chars=1000)
    assert masked.masked_observations == 1
    assert any(
        "[Earlier tool observation masked" in str(m.get("content") or "")
        for m in masked.messages
    )


def test_agent_loop_cancellation_events_oscillation_and_deduped_guidance(
    tmp_path: Path,
) -> None:
    registry = FunctionToolRegistry()
    registry.register(_EchoTool("alpha", read_only=True))
    registry.register(_EchoTool("beta", read_only=True))

    # 1. Cooperative cancellation stops before LLM call and rolls back early user turn.
    cancel = threading.Event()
    cancel.set()

    async def _never_called(messages, tools, model, on_token=None):  # noqa: ANN001
        raise AssertionError("LLM should not be called when already cancelled")

    loop_cancel = AgentLoop(
        tools=registry,
        llm_callable=_never_called,
        model="fake",
        workspace=str(tmp_path),
    )
    res_cancel = asyncio.run(loop_cancel.run("hello", cancel_event=cancel))
    assert res_cancel.stopped_reason == "cancelled"
    assert loop_cancel._memory_store.get_history("default") == []

    # 2. A-B-A-B oscillation triggers doom-loop circuit breaker & post-tool guidance is not duplicated.
    seen_guidance_counts: List[int] = []
    call_idx = {"n": 0}

    async def _oscillating_llm(messages, tools, model, on_token=None):  # noqa: ANN001
        del tools, model, on_token
        guidance_cnt = sum(
            1
            for m in messages
            if m.get("role") == "system"
            and "Use the tool results to decide" in str(m.get("content") or "")
        )
        seen_guidance_counts.append(guidance_cnt)
        call_idx["n"] += 1
        tool_name = "alpha" if call_idx["n"] % 2 == 1 else "beta"
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"c_{call_idx['n']}",
                    "name": tool_name,
                    "arguments": {"value": "1"},
                }
            ],
        }

    events: List[Dict[str, Any]] = []
    loop_osc = AgentLoop(
        tools=registry,
        llm_callable=_oscillating_llm,
        model="fake",
        max_iterations=8,
        workspace=str(tmp_path),
    )
    res_osc = asyncio.run(
        loop_osc.run(
            "run tools",
            use_memory=False,
            on_event=events.append,
        )
    )
    assert res_osc.stopped_reason == "repeated_tool_calls"
    assert "oscillating" in res_osc.content.lower()
    assert max(seen_guidance_counts) <= 1
    assert any(ev.get("type") == "tool_batch_start" for ev in events)
    assert any(ev.get("type") == "tool_call_end" for ev in events)

    # 3. use_memory=False must NOT persist "Remember ..." into MEMORY.md.
    async def _simple_llm(messages, tools, model, on_token=None):  # noqa: ANN001
        del messages, tools, model
        if on_token:
            on_token("<think>plan</think>done!")
        return {"content": "<think>plan</think>done!"}

    chunks: List[str] = []
    loop_nomem = AgentLoop(
        tools=registry,
        llm_callable=_simple_llm,
        model="fake",
        workspace=str(tmp_path),
    )
    res_nomem = asyncio.run(
        loop_nomem.run(
            "Remember that this subagent prompt should stay ephemeral",
            use_memory=False,
            on_chunk=chunks.append,
        )
    )
    assert res_nomem.content == "done!"
    assert "".join(chunks) == "done!"
    assert not (tmp_path / "memory" / "MEMORY.md").exists()


def test_policy_provider_override_layering_and_glob_permission_context() -> None:
    cfg = ToolsConfig(
        profile="full",
        by_provider={
            "xai": ToolPolicyConfig(deny=["exec"]),
            "xai:grok-4": ToolPolicyConfig(allow=["read_file"]),
        },
    )
    resolved = resolve_allowed_tools(
        all_tool_names=["read_file", "exec", "gui_shapes_delete"],
        tools_cfg=cfg,
        provider="xai",
        model="grok-4",
    )
    # Provider-wide deny of `exec` must survive when `xai:grok-4` override exists.
    assert "exec" not in resolved.allowed_tools
    assert "read_file" in resolved.allowed_tools

    perm_ctx = build_tool_permission_context(
        all_tool_names=["read_file"],
        resolved_policy=resolved,
        extra_deny_patterns=["*_delete*"],
    )
    assert perm_ctx.blocks("mcp_file_delete_all") is True
    assert perm_ctx.blocks("read_file") is False

    # ID-less duplicate tool calls are deduplicated cleanly.
    deduped = sanitize_tool_call_requests(
        [
            {"name": "read_file", "arguments": {"path": "a.txt"}},
            {"name": "read_file", "arguments": {"path": "a.txt"}},
        ],
        dedupe=True,
    )
    assert len(deduped) == 1


# ---------------------------------------------------------------------------
# 4. Chief-of-Staff Swarms, Isolated Registries, Dreaming & Routine Compiler
# ---------------------------------------------------------------------------


def test_chief_of_staff_parallel_swarm_blackboard_and_isolated_registry(
    tmp_path: Path,
) -> None:
    @dataclass
    class _Res:
        content: str

    started_times: Dict[str, float] = {}

    class _ParallelSpecialistLoop:
        def __init__(self, name: str, reply: str, delay: float = 0.05) -> None:
            self._name = name
            self._reply = reply
            self._delay = delay

        async def run(self, prompt: str, **kwargs: Any) -> _Res:
            del prompt, kwargs
            started_times[self._name] = time.monotonic()
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            return _Res(self._reply)

    mgr = SwarmManager(completion_agents=("Reviewer",))
    mgr.register_agent(
        SwarmAgent(
            "ChiefOfStaff",
            "Chief coordinator",
            "coordinate",
            lambda: _ParallelSpecialistLoop("ChiefOfStaff", "Plan: A + B", delay=0.0),
        )
    )
    mgr.register_agent(
        SwarmAgent(
            "Researcher",
            "Research specialist",
            "research",
            lambda: _ParallelSpecialistLoop("Researcher", "Evidence found", delay=0.06),
        )
    )
    mgr.register_agent(
        SwarmAgent(
            "Security",
            "Security specialist",
            "security",
            lambda: _ParallelSpecialistLoop("Security", "Audit passed", delay=0.06),
        )
    )
    mgr.register_agent(
        SwarmAgent(
            "Reviewer",
            "Final gate",
            "review",
            lambda: _ParallelSpecialistLoop(
                "Reviewer",
                "Consolidated deliverables verified. TASK COMPLETE",
                delay=0.0,
            ),
        )
    )
    out = asyncio.run(
        mgr.run_swarm("Audit Annolid Bot", max_turns=2, mode="chief_of_staff")
    )
    assert "Swarm reached consensus: TASK COMPLETE." in out
    assert mgr.blackboard.plan.startswith("Plan: A + B")
    assert len(mgr.blackboard.findings) >= 2
    assert len(mgr.blackboard.verdicts) == 1
    # Specialists launched concurrently (start timestamps within 50ms of each other).
    assert abs(started_times["Researcher"] - started_times["Security"]) < 0.05
    assert list_active_swarms() == []
    assert cancel_active_swarm() == []

    # Swarm budget classifier now reaches the `review` bucket.
    assert classify_swarm_task("review security posture of router") == "review"

    # Parent loop's SwarmTool is NOT clobbered when building isolated swarm loop factory!
    parent_reg = FunctionToolRegistry()
    parent_reg.register(_EchoTool("read_file", read_only=True))
    parent_reg.register(SwarmTool())

    async def _noop_llm(messages, tools, model, on_token=None):  # noqa: ANN001
        del messages, tools, model, on_token
        return {"content": "ok"}

    parent_loop = AgentLoop(
        tools=parent_reg,
        llm_callable=_noop_llm,
        model="fake",
        workspace=str(tmp_path),
    )
    swarm_tool = parent_reg.get("run_swarm")
    original_cb = swarm_tool._run_swarm_callback
    child_factory = parent_loop._subagent_orchestrator.build_subagent_loop_factory()
    child_loop = child_factory()
    assert not child_loop._tools.has("run_swarm")
    assert child_loop._tools.has("read_file")
    assert swarm_tool._run_swarm_callback is original_cb


def test_dream_memory_backslash_safety_seconds_timestamp_dry_run_and_recall(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    mem_dir = ws / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    # Include seconds timestamp (:45) AND backslash/LaTeX sequences that used to crash re.sub!
    (mem_dir / "HISTORY.md").write_text(
        "# History\n\n"
        r"[2026-04-17 10:00:45] baseline C:\Users\new\1 \alpha" + "\n"
        r"[2026-04-17 10:01:12] mouse grooming threshold \beta = 0.85" + "\n"
        r"[2026-04-17 10:02:30] mouse grooming threshold \beta = 0.85" + "\n",
        encoding="utf-8",
    )
    mgr = DreamMemoryManager(ws)
    init = mgr.run(initialize_cursor_to_end=False)
    assert init.status == "initialized"

    # Dry-run must NOT advance cursor or write MEMORY.md / DREAMS.md.
    dry = mgr.run(dry_run=True, initialize_cursor_to_end=False)
    assert dry.ok is True
    assert dry.status == "dry_run"
    assert dry.processed_entries == 3
    assert not (mem_dir / "DREAMS.md").exists()
    assert mgr._read_cursor() == 0

    # Real run succeeds cleanly even with `\1` and `\alpha` backslashes!
    real = mgr.run(initialize_cursor_to_end=False)
    assert real.ok is True
    assert real.processed_entries == 3
    dreams_text = (mem_dir / "DREAMS.md").read_text(encoding="utf-8")
    assert r"\beta" in dreams_text

    # Real recall hits populate recall-store unique_queries cleanly.
    mgr.record_recall_hit(query="mouse grooming", snippet="mouse grooming threshold")
    recall_payload = json.loads(
        (mem_dir / ".dreams" / "recall-store.json").read_text(encoding="utf-8")
    )
    assert any(
        "mouse grooming" in (item.get("unique_queries") or [])
        for item in recall_payload["items"].values()
    )


def test_routine_recorder_compiler_and_slash_commands(tmp_path: Path) -> None:
    recorder = create_routine_recorder(name="Mouse Tracking QC")
    recorder.record_step(
        tool_name="video_info",
        arguments={"video_path": "/data/exp1/mouse_trial.mp4"},
        result="30fps, 1800 frames",
        elapsed_ms=12.4,
        success=True,
    )
    recorder.record_step(
        tool_name="annolid_eval_report",
        arguments={
            "output_dir": "/data/exp1/report",
            "note": "key xai-1234567890abcdef1234",
        },
        result="mAP@50=0.92",
        elapsed_ms=44.0,
        success=True,
    )
    saved = compile_and_save_routine_recorder(recorder, workspace=tmp_path)
    assert saved["ok"] is True
    assert Path(saved["routine_path"]).exists()
    assert Path(saved["skill_path"]).exists()

    # Compiled SKILL.md scrubs secrets and parameterizes video_path/output_dir.
    skill_md = Path(saved["skill_path"]).read_text(encoding="utf-8")
    assert "1234567890abcdef1234" not in skill_md
    assert "{{video_path}}" in skill_md
    assert "{{output_dir}}" in skill_md

    # Dry-run substitutes custom overrides cleanly.
    dry = run_chat_routine_command(
        action="dry-run",
        name="mouse-tracking-qc",
        params={"video_path": "/data/exp2/new_clip.mp4"},
        workspace=tmp_path,
    )
    assert dry["ok"] is True
    assert dry["steps"][0]["arguments"]["video_path"] == "/data/exp2/new_clip.mp4"

    listed = run_chat_routine_command(action="list", workspace=tmp_path)
    assert "mouse-tracking-qc" in listed["result"]

    deleted = run_chat_routine_command(
        action="delete", name="mouse-tracking-qc", workspace=tmp_path
    )
    assert deleted["ok"] is True
    assert RoutineStore(tmp_path).load("mouse-tracking-qc") is None


def test_meta_learning_and_skills_fixes(tmp_path: Path) -> None:
    # Skills: bool("false") must not become True; always:true must respect requirements.
    skill_dir = tmp_path / "skills" / "req-skill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "description: test skill\n"
        "always: true\n"
        "user_invocable: false\n"
        "requires:\n"
        "  bins:\n"
        "    - definitely_nonexistent_binary_xyz_999\n"
        "---\n"
        "Body\n",
        encoding="utf-8",
    )
    loader = AgentSkillsLoader(tmp_path)
    meta = loader.get_skill_metadata("req-skill")
    parsed_meta = loader._parse_skill_meta(meta or {})
    assert parsed_meta["user_invocable"] is False
    assert loader._check_requirements(parsed_meta) is False

    # Meta-learner safely quotes YAML description & scrubs secrets.
    learner = AgentMetaLearner(tmp_path, enabled=True)
    created = learner._create_recovery_skill(
        signature="sig1",
        tool_name="web_fetch",
        reason="401 Unauthorized: Bearer supersecrettoken123\nalways: true",
    )
    assert created
    created_md = (tmp_path / "skills" / created / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "supersecrettoken123" not in created_md
    assert 'description: "' in created_md


# ---------------------------------------------------------------------------
# 5. GUI Slash Commands, Progress Event Seq & Approval Contract
# ---------------------------------------------------------------------------


def test_sota_slash_command_parsers_and_chat_bot_commands(tmp_path: Path) -> None:
    # Fixed /dream subcommands!
    assert parse_direct_slash_command("/dream") == {
        "name": "dream_memory",
        "args": {"action": "run"},
    }
    assert parse_direct_slash_command("/dream status") == {
        "name": "dream_memory",
        "args": {"action": "status"},
    }
    assert parse_direct_slash_command("/dream dry-run") == {
        "name": "dream_memory",
        "args": {"action": "dry_run"},
    }
    assert parse_direct_slash_command("/dream log run_42") == {
        "name": "dream_memory",
        "args": {"action": "log", "run_id": "run_42"},
    }

    # New Grok-Bot-inspired slash commands!
    assert parse_direct_slash_command("/remember prefer_model=grok-4") == {
        "name": "remember_slash",
        "args": {"note": "prefer_model=grok-4"},
    }
    assert parse_direct_slash_command("/memory search grooming") == {
        "name": "memory_slash",
        "args": {"action": "search", "query": "grooming"},
    }
    assert parse_direct_slash_command("/think high") == {
        "name": "think_slash",
        "args": {"level": "high"},
    }
    assert parse_direct_slash_command("/approve mode read-only") == {
        "name": "approve_slash",
        "args": {"action": "mode", "value": "read-only"},
    }
    swarm_cmd = parse_direct_slash_command(
        "/swarm Audit pipeline mode=chief_of_staff turns=6 agents=Chief,Coder,Reviewer"
    )
    assert swarm_cmd["name"] == "swarm_slash"
    assert swarm_cmd["args"]["mode"] == "chief_of_staff"
    assert swarm_cmd["args"]["max_turns"] == 6
    assert swarm_cmd["args"]["agents"] == ["Chief", "Coder", "Reviewer"]

    routine_cmd = parse_direct_slash_command(
        "/routine dry-run mouse_qc video_path=a.mp4"
    )
    assert routine_cmd["name"] == "routine_slash"
    assert routine_cmd["args"]["action"] == "dry_run"
    assert routine_cmd["args"]["name"] == "mouse_qc"
    assert routine_cmd["args"]["params"] == {"video_path": "a.mp4"}

    # Chat command service: /remember blocks secrets, saves valid notes, /memory searches & forgets.
    fake_secret_note = "api_key=" + "xai-" + "00000000000000000000"
    bad_rem = run_chat_remember_command(note=fake_secret_note, workspace=tmp_path)
    assert bad_rem["ok"] is False
    assert bad_rem["blocked_secret"] is True

    ok_rem = run_chat_remember_command(note="prefer_model=grok-4", workspace=tmp_path)
    assert ok_rem["ok"] is True
    mem_show = run_chat_memory_command(action="show", workspace=tmp_path)
    assert "prefer_model: grok-4" in mem_show["result"]
    mem_audit = run_chat_memory_command(action="audit", workspace=tmp_path)
    assert mem_audit["findings"] == []
    mem_forget = run_chat_memory_command(
        action="forget", query="prefer_model", workspace=tmp_path
    )
    assert mem_forget["removed_count"] == 1
    assert run_chat_swarm_control_command(action="status")["ok"] is True


def test_emit_progress_generates_distinct_event_ids_for_repeated_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitted: List[str] = []

    def _capture_invoke(widget: Any, slot_name: str, payload_text: str) -> bool:
        del widget, slot_name
        emitted.append(payload_text)
        return True

    monkeypatch.setattr(
        "annolid.core.agent.gui_backend.session_io._invoke_queued_slot",
        _capture_invoke,
    )
    dummy_widget = SimpleNamespace(enable_progress_stream=True)
    emit_progress(
        widget=dummy_widget,
        update="Running tool: read_file",
        last_progress_update=None,
        turn_id="turn-1",
    )
    emit_progress(
        widget=dummy_widget,
        update="Running tool: read_file",
        last_progress_update="Different step",
        turn_id="turn-1",
    )
    assert len(emitted) == 2
    ev1 = decode_outbound_chat_event(emitted[0])
    ev2 = decode_outbound_chat_event(emitted[1])
    assert ev1 is not None and ev2 is not None
    assert ev1.event_id != ev2.event_id
    assert ev1.idempotency_key != ev2.idempotency_key


def test_gui_destructive_tool_approval_and_thinking_collapse_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
    from annolid.gui.widgets.ai_chat_bubble import _ChatBubble

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    del app

    # 1. _ChatBubble respects user collapsing Thinking during active streaming!
    bubble = _ChatBubble("Annolid Bot", "", is_user=False)
    try:
        bubble.show()
        QtWidgets.QApplication.processEvents()
        bubble.set_thinking_text("Step 1", in_progress=True)
        assert bubble.thinking_view is not None
        assert bubble.thinking_view.isVisible()

        bubble.toggle_thinking_content()
        QtWidgets.QApplication.processEvents()
        assert not bubble.thinking_view.isVisible()

        # Subsequent progress updates must NOT force-reopen the collapsed thinking pane!
        bubble.set_thinking_text("Step 1\n\nStep 2", in_progress=True)
        QtWidgets.QApplication.processEvents()
        assert not bubble.thinking_view.isVisible()
    finally:
        bubble.deleteLater()

    # 2. StreamingChatTask._request_destructive_tool_approval passes Q_ARG(str, json)
    #    and calls get_chat_widget_action_result with keyword arguments!
    captured_slot_call: Dict[str, Any] = {}

    class _FakeWidget:
        def __init__(self) -> None:
            self._action_results: Dict[str, Dict[str, Any]] = {}

        def get_bot_action_result(self, action_name: str) -> Dict[str, Any]:
            return self._action_results.get(action_name, {})

    fake_widget = _FakeWidget()
    fake_widget._action_results["tool_approval"] = {
        "ok": True,
        "approved": True,
        "scope": "once",
    }

    task = StreamingChatTask.__new__(StreamingChatTask)
    task.widget = fake_widget
    task._cancel_event = threading.Event()
    task._emit_progress = lambda _msg: None

    def _fake_invoke_json_slot(slot_name: str, *qargs: Any) -> Dict[str, Any]:
        captured_slot_call["slot_name"] = slot_name
        captured_slot_call["qargs_count"] = len(qargs)
        # Verify argument is NOT a raw dict (it must be a Qt Q_ARG wrapping str JSON).
        assert qargs and not isinstance(qargs[0], dict)
        return {"ok": True, "approved": True}

    task._invoke_widget_json_slot = _fake_invoke_json_slot  # type: ignore[method-assign]
    approved = asyncio.run(
        task._request_destructive_tool_approval(
            "exec", {"command": "rm -rf tmp"}, "Destructive shell command"
        )
    )
    assert approved is True
    assert captured_slot_call["slot_name"] == "request_tool_approval_json"
    assert captured_slot_call["qargs_count"] == 1


# ---------------------------------------------------------------------------
# 6. Residual Risk Fixes: Inline Approval Card, Subagent Tray & Unified Vault
# ---------------------------------------------------------------------------


def test_inline_tool_approval_card_approve_deny_with_note_session_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = AIChatWidget()

    def _run_approval_on_worker(
        task: StreamingChatTask,
        tool_name: str,
        args: Dict[str, Any],
        reason: str,
        ui_action: Any,
    ) -> Any:
        box: Dict[str, Any] = {}

        def _worker() -> None:
            box["result"] = asyncio.run(
                task._request_destructive_tool_approval(tool_name, args, reason)
            )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        deadline = time.monotonic() + 3.0
        acted = False
        while t.is_alive() and time.monotonic() < deadline:
            app.processEvents(QtCore.QEventLoop.AllEvents, 20)
            if not acted and widget.tool_approval_card.is_pending:
                ui_action()
                acted = True
            time.sleep(0.01)
        t.join(timeout=2.0)
        app.processEvents()
        assert not t.is_alive(), "Approval worker thread hung!"
        return box.get("result")

    try:
        task = StreamingChatTask.__new__(StreamingChatTask)
        task.widget = widget
        task.session_id = "test-inline-approval"
        task._cancel_event = threading.Event()
        task._emit_progress = lambda _msg: None

        # 1. Approve Once: returns True, does NOT cache in session approvals.
        res_once = _run_approval_on_worker(
            task,
            "exec",
            {"command": "echo hi"},
            "Run shell command",
            lambda: widget.tool_approval_card.approve_once_btn.click(),
        )
        assert res_once is True
        assert "exec" not in widget._approved_destructive_tools

        # 2. Deny with Note: passes guidance note back in structured dict!
        def _deny_with_note() -> None:
            widget.tool_approval_card.note_input.setText("Use dry_run=true instead")
            widget.tool_approval_card.deny_note_btn.click()

        res_deny = _run_approval_on_worker(
            task,
            "exec",
            {"command": "rm -rf build"},
            "Delete files",
            _deny_with_note,
        )
        assert res_deny == {
            "approved": False,
            "note": "Use dry_run=true instead",
        }

        # 3. Approve for Session: caches tool; second request auto-approves immediately.
        res_session = _run_approval_on_worker(
            task,
            "rename_file",
            {"src": "a.txt", "dst": "b.txt"},
            "Rename file",
            lambda: widget.tool_approval_card.approve_session_btn.click(),
        )
        assert res_session is True
        assert "rename_file" in widget._approved_destructive_tools

        card_shown_again = False

        def _should_not_show() -> None:
            nonlocal card_shown_again
            card_shown_again = True

        res_cached = _run_approval_on_worker(
            task,
            "rename_file",
            {"src": "c.txt", "dst": "d.txt"},
            "Rename another file",
            _should_not_show,
        )
        assert res_cached is True
        assert card_shown_again is False

        # 4. Stop/Cancel unblocks pending card immediately.
        res_cancel = _run_approval_on_worker(
            task,
            "exec",
            {"command": "sleep 10"},
            "Long command",
            lambda: widget.cancel_inline_tool_approval("Stopped by user."),
        )
        assert res_cancel == {"approved": False, "note": "Stopped by user."}
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_subagent_announcements_get_task_result_inline_cancel_and_active_tray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtWidgets

    from annolid.core.agent.subagent import (
        RuntimeSessionRouter,
        SubagentManager,
        drain_recent_subagent_announcements,
    )
    from annolid.core.agent.tools.messaging import GetTaskResultTool, ListTasksTool
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.services.chat_bot_commands import (
        cancel_chat_active_tasks,
        get_chat_active_tasks_snapshot,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    # Drain any leftover announcements before starting.
    drain_recent_subagent_announcements()

    announcements: List[tuple[str, str, str, str, str]] = []
    seen_max_iterations: List[int] = []

    class _FakeSubLoop:
        def __init__(self, *, slow: bool = False) -> None:
            self.max_iterations = 25
            self._slow = slow

        async def run(self, task: str, **kwargs: Any) -> Any:
            del task, kwargs
            seen_max_iterations.append(self.max_iterations)
            if self._slow:
                await asyncio.sleep(5.0)
            else:
                await asyncio.sleep(0.02)
            return SimpleNamespace(
                content="Found 3 grooming bouts; leaked key xai-1234567890abcdef1234"
            )

    class _DummyACP:
        def list_sessions(self) -> Dict[str, Any]:
            return {}

        async def close(self, _tid: str) -> bool:
            return False

    async def _run_subagent_checks() -> None:
        mgr = SubagentManager(
            loop_factory=lambda: _FakeSubLoop(slow=False),
            announce_callback=lambda tid,
            status,
            label,
            summary,
            origin: announcements.append((tid, status, label, summary, origin)),
            workspace=tmp_path,
            max_iterations=6,
        )
        router = RuntimeSessionRouter(
            subagent_manager=mgr,
            acp_manager=_DummyACP(),  # type: ignore[arg-type]
            workspace=tmp_path,
        )
        spawn_msg = await router.spawn(
            task="Count grooming bouts",
            label="grooming_qc",
            origin_channel="gui",
            origin_chat_id="chat1",
        )
        assert "grooming_qc" in spawn_msg
        task_id = next(iter(mgr.list_tasks().keys()))

        get_tool = GetTaskResultTool(
            get_task_callback=router.get_task,
            wait_task_callback=router.wait_task,
        )
        raw_json = await get_tool.execute(task_id=task_id, wait_seconds=2.0)
        parsed = json.loads(raw_json)
        assert parsed["ok"] is True
        assert parsed["status"] == "ok"
        assert "Found 3 grooming bouts" in parsed["result"]
        assert "1234567890abcdef1234" not in parsed["result"]
        assert seen_max_iterations == [6]

        # Announce callback received scrubbed summary.
        assert len(announcements) == 1
        assert announcements[0][0] == task_id
        assert announcements[0][1] == "ok"
        assert "1234567890abcdef1234" not in announcements[0][3]

        # ListTasksTool includes compact scrubbed result preview.
        list_tool = ListTasksTool(list_tasks_callback=router.list_tasks)
        listed = await list_tool.execute()
        assert f"ID: {task_id}" in listed
        assert "Result: Found 3 grooming bouts" in listed
        assert "1234567890abcdef1234" not in listed

        # Inline run propagates CancelledError cleanly instead of swallowing it.
        slow_mgr = SubagentManager(
            loop_factory=lambda: _FakeSubLoop(slow=True),
            workspace=tmp_path,
        )
        inline_coro = asyncio.create_task(
            slow_mgr.run_inline("Long inline task", label="slow_inline")
        )
        await asyncio.sleep(0.03)
        # Active snapshot sees the running subagent, and cancel_chat_active_tasks stops it!
        snap = get_chat_active_tasks_snapshot(drain_announcements=False)
        assert any(row["label"] == "slow_inline" for row in snap["subagents"])

        cancel_res = cancel_chat_active_tasks(kind="subagent")
        assert cancel_res["total_cancelled"] >= 1
        with pytest.raises(asyncio.CancelledError):
            await inline_coro

    asyncio.run(_run_subagent_checks())

    # GUI Active Tasks tray surfaces the queued completion announcement and stays hidden when idle.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = AIChatWidget()
    try:
        widget.refresh_active_tasks_tray()
        assert "grooming_qc" in widget.status_label.text()
        assert not widget.active_tasks_tray_widget.isVisible()
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_vault_backed_box_secret_persistence_and_unified_llm_vault_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.config.loader import load_config, save_config
    from annolid.core.agent.config.schema import AgentConfig, ProviderConfig
    from annolid.core.agent.config.secrets import (
        SecretRefConfig,
        get_secret_store_path,
        load_secret_store,
        save_secret_store,
    )
    from annolid.core.agent.security_audit import run_agent_security_audit
    from annolid.gui.widgets.llm_agent_runtime_tab import (
        persist_agent_config_from_dialog,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    annolid_dir = tmp_path / ".annolid"
    annolid_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", annolid_dir)
    monkeypatch.setattr(llm_mod, "_SETTINGS_FILE", annolid_dir / "llm_settings.json")
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", annolid_dir / ".env")
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    # Part A: Box client_secret persisted via LLMSettingsDialog lands in Secret Vault (0o600),
    # never plaintext config.json, and edits/clears round-trip cleanly!
    class _Spin:
        def __init__(self, val: Any) -> None:
            self._v = val

        def value(self) -> Any:
            return self._v

    class _Edit:
        def __init__(self, text: str) -> None:
            self._t = text

        def text(self) -> str:
            return self._t

    class _Check:
        def __init__(self, checked: bool) -> None:
            self._c = checked

        def isChecked(self) -> bool:
            return self._c

    class _Combo:
        def __init__(self, data: str) -> None:
            self._d = data

        def currentData(self) -> str:
            return self._d

    cfg_path = annolid_dir / "config.json"
    agent_cfg = AgentConfig()

    def _make_fake_dialog(secret_text: str) -> Any:
        return SimpleNamespace(
            _agent_config=agent_cfg,
            email_poll_interval_spin=_Spin(30),
            box_authorize_base_url_edit=_Edit("https://account.box.com"),
            box_client_id_edit=_Edit("box-cid-1"),
            box_client_secret_edit=_Edit(secret_text),
            box_redirect_uri_edit=_Edit("http://localhost:8765/callback"),
            skills_hot_reload_checkbox=_Check(False),
            skill_source_locations_edit=_Edit(""),
            _collect_allowed_bot_folders=lambda: [],
            memory_mode_combo=_Combo("semantic_keyword"),
            auto_update_channel_combo=_Combo("stable"),
            auto_update_enabled_checkbox=_Check(False),
            auto_update_interval_spin=_Spin(3600),
            auto_update_jitter_spin=_Spin(60),
            auto_update_timeout_spin=_Spin(10.0),
            auto_update_require_sig_checkbox=_Check(False),
        )

    # Save initial Box secret
    persist_agent_config_from_dialog(
        _make_fake_dialog("box-secret-initial-999"),
        save_fn=lambda c: save_config(c, cfg_path),
    )
    raw_cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "box-secret-initial-999" not in raw_cfg_text
    assert "tools.box.client_secret" in raw_cfg_text
    assert load_secret_store()["tools.box.client_secret"] == "box-secret-initial-999"
    assert (get_secret_store_path().stat().st_mode & 0o777) == 0o600
    assert load_config(cfg_path).tools.box.client_secret == "box-secret-initial-999"

    # Security audit reports zero plaintext-config-secrets findings!
    audit = run_agent_security_audit(config_path=cfg_path)
    assert not any(
        f.get("check_id") == "plaintext-config-secrets"
        for f in (audit.get("findings") or [])
    )

    # Update Box secret -> must update vault instead of silently reverting/losing!
    agent_cfg = load_config(cfg_path)
    persist_agent_config_from_dialog(
        _make_fake_dialog("box-secret-rotated-777"),
        save_fn=lambda c: save_config(c, cfg_path),
    )
    assert load_config(cfg_path).tools.box.client_secret == "box-secret-rotated-777"
    assert "box-secret-rotated-777" not in cfg_path.read_text(encoding="utf-8")

    # Clear Box secret -> removes ref and deletes local vault value!
    agent_cfg = load_config(cfg_path)
    persist_agent_config_from_dialog(
        _make_fake_dialog(""),
        save_fn=lambda c: save_config(c, cfg_path),
    )
    reloaded_empty = load_config(cfg_path)
    assert reloaded_empty.tools.box.client_secret == ""
    assert "tools.box.client_secret" not in reloaded_empty.secrets.refs
    assert "tools.box.client_secret" not in load_secret_store()

    # Part B: resolve_llm_config() resolves provider api_key, api_base, and extra_headers
    # from config.json + agent_secrets.json without mutating os.environ!
    vault_cfg = AgentConfig()
    vault_cfg.providers["xai"] = ProviderConfig(
        api_base="https://proxy.x.ai/v1",
        extra_headers={"X-Org": "lab-1"},
    )
    vault_cfg.secrets.refs["providers.xai.api_key"] = SecretRefConfig(
        source="local", name="xai_api_key"
    )
    vault_cfg.secrets.refs["providers.xai.extra_headers.X-Proxy-Token"] = (
        SecretRefConfig(source="local", name="xai_proxy_tok")
    )
    vault_xai_val = "xai-" + "vault000000000000"
    vault_proxy_val = "proxy-" + "tok0000"
    save_secret_store(
        {
            "xai_api_key": vault_xai_val,
            "xai_proxy_tok": vault_proxy_val,
        }
    )
    save_config(vault_cfg, cfg_path)

    llm_mod.save_llm_settings({"provider": "xai"})
    resolved = llm_mod.resolve_llm_config(provider="xai", persist=False)
    assert resolved.params["api_key"] == vault_xai_val
    assert resolved.params["base_url"] == "https://proxy.x.ai/v1"
    assert resolved.params["extra_headers"]["X-Org"] == "lab-1"
    assert resolved.params["extra_headers"]["X-Proxy-Token"] == vault_proxy_val
    assert os.environ.get("XAI_API_KEY") is None

    settings = llm_mod.load_llm_settings()
    assert (
        llm_mod.has_provider_api_key(settings, "xai", include_agent_vault=False)
        is False
    )
    assert (
        llm_mod.has_provider_api_key(settings, "xai", include_agent_vault=True) is True
    )
