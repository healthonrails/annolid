"""End-to-end regression tests for Annolid Bot thinking capture, streaming, and display."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import pytest

from annolid.core.agent.gui_backend.response_finalize import (
    sanitize_final_response_text,
)
from annolid.core.agent.gui_backend.session_io import (
    OutboundChatEvent,
    decode_outbound_chat_event,
    emit_thinking,
    encode_outbound_chat_event,
)
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.providers.background_chat import run_ollama_streaming_chat
from annolid.core.agent.providers.openai_codex_provider import _consume_event_stream
from annolid.core.agent.session_store import InMemorySessionStore
from annolid.core.agent.stream_progress import (
    StreamTokenProgressTracker,
    ThinkTagStreamParser,
    split_thinking_and_answer,
    strip_think_tags,
)
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry


class _EchoTool(FunctionTool):
    read_only = True

    @property
    def name(self) -> str:
        return "echo"

    @property
    def description(self) -> str:
        return "Echo a value."

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }

    async def execute(self, value: str = "", **kwargs: Any) -> str:
        del kwargs
        return f"echo:{value}"


def test_think_tag_parser_variants_and_unclosed_tail() -> None:
    parser = ThinkTagStreamParser()
    for ch in [
        "Intro ",
        "<THIN",
        "KING>Step 1\n",
        "Step 2</thin",
        "king>Middle ",
        "<thought>Note</thought>",
        " End",
    ]:
        parser.feed(ch)
    parser.flush()
    assert parser.thought_text == "Step 1\nStep 2Note"
    assert parser.output_text == "Intro Middle  End"

    # Unclosed <think> (e.g., max_tokens hit) must not leak into clean answer text.
    thinking, answer = split_thinking_and_answer(
        "Answer prefix\n<think>Truncated reasoning without closing tag"
    )
    assert thinking == "Truncated reasoning without closing tag"
    assert answer == "Answer prefix"
    assert strip_think_tags("<THINKING>unclosed secret chain") == ""
    assert (
        sanitize_final_response_text("<thinking>internal</thinking>\n\nClean answer")
        == "Clean answer"
    )
    assert sanitize_final_response_text("Clean\n<think>dangling") == "Clean"


def test_stream_token_progress_tracker_never_leaks_answer_into_progress() -> None:
    async def _run() -> None:
        progress_calls: List[str] = []
        chunks: List[str] = []
        events: List[Dict[str, Any]] = []
        bg: set[asyncio.Task[Any]] = set()

        async def _dispatch(cb: Callable[[str], Any], text: str) -> None:
            cb(text)

        # 1. Plain answer with no <think> must NEVER be sent to on_progress.
        tracker_plain = StreamTokenProgressTracker(
            on_progress=progress_calls.append,
            on_chunk=chunks.append,
            on_event=events.append,
            dispatch_progress=_dispatch,
            background_tasks=bg,
            notify_visualizer=lambda *a, **kw: None,
            active_node_id="planner",
            parent_id="",
        )
        tracker_plain.on_token("The answer is ")
        tracker_plain.on_token("42.")
        tracker_plain.flush()
        await tracker_plain.wait_drained()

        assert "".join(chunks) == "The answer is 42."
        assert progress_calls == []
        assert [e["type"] for e in events] == ["answer_delta", "answer_delta"]

        # 2. Thinking + answer with on_event wired routes thinking strictly to thinking_delta.
        progress_calls.clear()
        chunks.clear()
        events.clear()
        tracker_think = StreamTokenProgressTracker(
            on_progress=progress_calls.append,
            on_chunk=chunks.append,
            on_event=events.append,
            dispatch_progress=_dispatch,
            background_tasks=bg,
            notify_visualizer=lambda *a, **kw: None,
            active_node_id="planner",
            parent_id="",
        )
        tracker_think.on_token("<think>First line.\n")
        tracker_think.on_token("Second line.</think>")
        tracker_think.on_token("Visible reply.")
        tracker_think.flush()
        await tracker_think.wait_drained()

        thinking_joined = "".join(
            e["delta"] for e in events if e["type"] == "thinking_delta"
        )
        assert thinking_joined == "First line.\nSecond line."
        assert "".join(chunks) == "Visible reply."
        assert progress_calls == []
        assert tracker_think.saw_thinking is True

    asyncio.run(_run())


def test_agent_loop_captures_multi_iteration_streamed_and_non_streamed_thinking(
    tmp_path: Path,
) -> None:
    registry = FunctionToolRegistry()
    registry.register(_EchoTool())
    store = InMemorySessionStore()
    turn_idx = {"n": 0}
    events: List[Dict[str, Any]] = []
    streamed_chunks: List[str] = []

    async def fake_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Mapping[str, Any]:
        del messages, tools, model
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            # Non-streamed reasoning_content (e.g. Anthropic thinking block / non-streaming API)
            return {
                "content": "",
                "reasoning_content": "Inspecting input via echo tool first.",
                "tool_calls": [
                    {"id": "c1", "name": "echo", "arguments": {"value": "ok"}}
                ],
            }
        # Streamed thinking + answer on second iteration
        if callable(on_token):
            on_token("<think>Tool returned echo:ok, drafting answer.</think>")
            on_token("All checked: echo:ok.")
        return {
            "content": "<think>Tool returned echo:ok, drafting answer.</think>All checked: echo:ok.",
            "tool_calls": [],
        }

    loop = AgentLoop(
        tools=registry,
        llm_callable=fake_llm,
        model="fake-reasoning",
        memory_store=store,
        workspace=str(tmp_path),
    )
    result = asyncio.run(
        loop.run(
            "Check value",
            session_id="sess-think-1",
            on_chunk=streamed_chunks.append,
            on_event=events.append,
        )
    )

    assert result.content == "All checked: echo:ok."
    assert (
        result.thinking
        == "Inspecting input via echo tool first.\n\nTool returned echo:ok, drafting answer."
    )
    assert "".join(streamed_chunks) == "All checked: echo:ok."

    emitted_thinking = "".join(
        e["delta"] for e in events if e.get("type") == "thinking_delta"
    )
    assert (
        emitted_thinking
        == "Inspecting input via echo tool first.\n\nTool returned echo:ok, drafting answer."
    )

    # Persisted session history keeps answer content clean and stores thinking separately.
    history = store.get_history("sess-think-1")
    assistant_msgs = [m for m in history if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["content"] == "All checked: echo:ok."
    assert (
        assistant_msgs[0]["thinking"]
        == "Inspecting input via echo tool first.\n\nTool returned echo:ok, drafting answer."
    )


def test_codex_stream_and_ollama_streaming_chat_emit_thinking_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. OpenAI Codex streams reasoning_summary_text.delta into on_token(<think>...</think>).
    codex_tokens: List[str] = []

    async def _fake_codex_events():
        yield {
            "type": "response.reasoning_summary_text.delta",
            "delta": "Checking plan",
        }
        yield {"type": "response.output_text.delta", "delta": "Final Codex reply"}
        yield {"type": "response.completed", "response": {"status": "completed"}}

    content, tool_calls, finish_reason, reasoning = asyncio.run(
        _consume_event_stream(_fake_codex_events(), on_token=codex_tokens.append)
    )
    assert content == "Final Codex reply"
    assert tool_calls == []
    assert finish_reason == "stop"
    assert reasoning == "Checking plan"
    assert codex_tokens == ["<think>Checking plan</think>", "Final Codex reply"]

    # 2. run_ollama_streaming_chat splits native message.thinking AND inline <think> tags.
    fake_stream = [
        {"message": {"thinking": "Native thought 1. ", "content": ""}},
        {"message": {"content": "<think>Inline thought 2.</think>Clean "}},
        {"message": {"content": "Ollama answer."}},
    ]
    fake_ollama_mod = types.SimpleNamespace(
        chat=lambda **_kwargs: iter(fake_stream),
    )
    monkeypatch.setattr(
        "annolid.core.agent.providers.background_chat.importlib.import_module",
        lambda name: fake_ollama_mod if name == "ollama" else __import__(name),
    )
    monkeypatch.setattr(
        "annolid.core.agent.providers.background_chat.stream_ollama_chat",
        lambda *_a, **_kw: iter(fake_stream),
    )

    chunks: List[str] = []
    think_chunks: List[str] = []
    persisted: List[tuple[str, str]] = []
    finals: List[tuple[str, bool]] = []

    run_ollama_streaming_chat(
        prompt="Explain",
        image_path="",
        model="qwen3:8b",
        settings={"ollama": {}},
        load_history_messages=lambda: [],
        emit_chunk=chunks.append,
        emit_thinking=think_chunks.append,
        emit_final=lambda msg, err: finals.append((msg, err)),
        persist_turn=lambda u, a: persisted.append((u, a)),
    )

    assert "".join(think_chunks) == "Native thought 1. Inline thought 2."
    assert "".join(chunks) == "Clean Ollama answer."
    assert persisted == [("Explain", "Clean Ollama answer.")]
    assert finals == [("", False)]


def test_gui_thinking_bus_chronological_order_auto_hide_collapse_and_history_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets import ai_chat_widget as ai_chat_widget_mod
    from annolid.gui.widgets.ai_chat_bubble import _ChatBubble
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.services.chat_session import (
        AgentSessionManager,
        PersistentSessionStore,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    # 1. Dedicated "thinking" OutboundChatEvent round-trips and never drops repeated tokens.
    emitted_payloads: List[str] = []
    monkeypatch.setattr(
        "annolid.core.agent.gui_backend.session_io._invoke_queued_slot",
        lambda _w, _slot, payload: emitted_payloads.append(payload) or True,
    )
    emit_thinking(widget=object(), chunk="word ", turn_id="t1")
    emit_thinking(widget=object(), chunk="word ", turn_id="t1")
    assert len(emitted_payloads) == 2
    ev1 = decode_outbound_chat_event(emitted_payloads[0])
    ev2 = decode_outbound_chat_event(emitted_payloads[1])
    assert ev1 is not None and ev2 is not None
    assert ev1.kind == "thinking" and ev2.kind == "thinking"
    assert ev1.event_id != ev2.event_id
    assert ev1.idempotency_key != ev2.idempotency_key

    # 2. Defensive embedded <think> extraction in _ChatBubble.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    embedded_bubble = _ChatBubble(
        "Annolid Bot",
        "<thinking>Hidden reasoning step</thinking>\n\nVisible final text",
        is_user=False,
    )
    try:
        embedded_bubble.show()
        app.processEvents()
        assert embedded_bubble.text() == "Visible final text"
        assert embedded_bubble._thinking_text == "Hidden reasoning step"
        assert embedded_bubble.thinking_toggle_button is not None
        assert embedded_bubble.thinking_view is not None
        assert embedded_bubble.thinking_toggle_button.isVisible()
        assert not embedded_bubble.thinking_view.isVisible()
        assert "finished" in embedded_bubble.thinking_toggle_button.text().lower()
    finally:
        embedded_bubble.deleteLater()

    # 3. Full AIChatWidget streaming UX: placeholder auto-hide, chronological thinking,
    #    boilerplate filtering, answer-start auto-collapse, toggle signal, and history reload.
    store = PersistentSessionStore(
        AgentSessionManager(sessions_dir=tmp_path / "sessions")
    )
    monkeypatch.setattr(ai_chat_widget_mod, "get_chat_session_store", lambda: store)
    monkeypatch.setattr(
        ai_chat_widget_mod, "get_agent_workspace_path", lambda: tmp_path / "workspace"
    )
    widget = AIChatWidget()
    try:
        widget.show()
        app.processEvents()

        # Case A: Non-reasoning turn with no real thinking hides toggle button on completion.
        widget._prepare_streaming_turn_ui("Say hello")
        widget._chat_task_active = True
        widget._active_turn_id = "turn-plain"
        bubble_plain = widget._current_response_bubble
        assert bubble_plain is not None
        assert bubble_plain._thinking_is_placeholder is True
        widget.consume_outbound_chat_event(
            encode_outbound_chat_event(
                OutboundChatEvent(
                    direction="outbound",
                    kind="chunk",
                    text="Hello!",
                    turn_id="turn-plain",
                    event_id="c-1",
                )
            )
        )
        widget.consume_outbound_chat_event(
            encode_outbound_chat_event(
                OutboundChatEvent(
                    direction="outbound",
                    kind="final",
                    text="Hello!",
                    turn_id="turn-plain",
                )
            )
        )
        app.processEvents()
        assert bubble_plain.text() == "Hello!"
        assert bubble_plain.thinking_toggle_button is not None
        assert not bubble_plain.thinking_toggle_button.isVisible()
        assert bubble_plain.thinking_view is not None
        assert not bubble_plain.thinking_view.isVisible()

        # Case B: Chronological multi-paragraph thinking + boilerplate ignored + auto-collapse.
        widget._prepare_streaming_turn_ui("Analyze video")
        widget._chat_task_active = True
        widget._active_turn_id = "turn-think"
        bubble_think = widget._current_response_bubble
        assert bubble_think is not None

        toggled_signals: List[bool] = []
        bubble_think.thinkingToggled.connect(lambda: toggled_signals.append(True))

        for idx, delta in enumerate(
            ["First paragraph.\n\n", "Second paragraph.\n", "Third line."],
            start=1,
        ):
            widget.consume_outbound_chat_event(
                encode_outbound_chat_event(
                    OutboundChatEvent(
                        direction="outbound",
                        kind="thinking",
                        text=delta,
                        turn_id="turn-think",
                        event_id=f"th-{idx}",
                    )
                )
            )
        # Boilerplate status markers must NOT pollute thinking text!
        widget.stream_chat_progress("Finalizing response")
        widget.stream_chat_progress("Response ready")
        app.processEvents()

        assert (
            bubble_think._thinking_text
            == "First paragraph.\n\nSecond paragraph.\nThird line."
        )
        assert bubble_think.thinking_view is not None
        assert bubble_think.thinking_view.isVisible()
        assert bubble_think.thinking_toggle_button is not None
        assert "running" in bubble_think.thinking_toggle_button.text().lower()

        # First answer chunk transitions thinking to collapsed/finished automatically.
        widget.consume_outbound_chat_event(
            encode_outbound_chat_event(
                OutboundChatEvent(
                    direction="outbound",
                    kind="chunk",
                    text="Analysis complete.",
                    turn_id="turn-think",
                    event_id="ans-1",
                )
            )
        )
        app.processEvents()
        assert not bubble_think.thinking_view.isVisible()
        assert bubble_think.thinking_toggle_button.isVisible()
        assert "finished" in bubble_think.thinking_toggle_button.text().lower()

        # Manual toggle re-opens thinking and emits thinkingToggled for reflow.
        toggled_signals.clear()
        bubble_think.toggle_thinking_content()
        app.processEvents()
        assert bubble_think.thinking_view.isVisible()
        assert toggled_signals == [True]

        # Finalize turn (user explicitly expanded it, so finish_thinking respects user state).
        widget.consume_outbound_chat_event(
            encode_outbound_chat_event(
                OutboundChatEvent(
                    direction="outbound",
                    kind="final",
                    text="Analysis complete.",
                    turn_id="turn-think",
                )
            )
        )
        app.processEvents()
        assert bubble_think.text() == "Analysis complete."
        assert bubble_think.thinking_view.isVisible()

        # Case C: Reloading persisted session history restores collapsed thinking panel.
        reload_sid = "gui:annolid_bot:reload_think"
        store.append_history(
            reload_sid,
            [
                {"role": "user", "content": "Recall thinking"},
                {
                    "role": "assistant",
                    "content": "Restored answer",
                    "thinking": "Saved step 1\n\nSaved step 2",
                },
            ],
            max_messages=24,
        )
        widget._load_session_history_into_bubbles(reload_sid)
        app.processEvents()
        bubbles = widget._iter_chat_bubbles()
        assert len(bubbles) == 2
        restored = bubbles[1]
        assert restored.text() == "Restored answer"
        assert restored._thinking_text == "Saved step 1\n\nSaved step 2"
        assert restored.thinking_toggle_button is not None
        assert restored.thinking_toggle_button.isVisible()
        assert "finished" in restored.thinking_toggle_button.text().lower()
        assert restored.thinking_view is not None
        assert not restored.thinking_view.isVisible()
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_anthropic_streaming_thinking_text_and_tool_use() -> None:
    from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider

    captured_payloads: List[Dict[str, Any]] = []

    async def _fake_sse_events():
        yield {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 120, "cache_read_input_tokens": 20}},
        }
        yield {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        }
        yield {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 1. "},
        }
        yield {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 2."},
        }
        yield {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        }
        yield {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Hello "},
        }
        yield {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Claude!"},
        }
        yield {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "tool_use", "id": "tu_1", "name": "echo"},
        }
        yield {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": '{"value":'},
        }
        yield {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": ' "hi"}'},
        }
        yield {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 45},
        }

    class _FakeAnthropicMessages:
        async def create(self, **kwargs: Any) -> Any:
            captured_payloads.append(dict(kwargs))
            return _fake_sse_events()

    provider = UnifiedLLMProvider(
        provider_name="anthropic",
        api_key="test-ant-key",
        default_model="claude-sonnet-4-5",
        reasoning_effort="high",
    )
    provider._anthropic_client = types.SimpleNamespace(
        messages=_FakeAnthropicMessages()
    )

    tokens: List[str] = []
    resp = asyncio.run(
        provider.chat(
            messages=[{"role": "user", "content": "Test streaming"}],
            max_tokens=4096,
            on_token=tokens.append,
        )
    )

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["stream"] is True
    assert captured_payloads[0]["thinking"]["type"] == "enabled"
    assert tokens == [
        "<think>Step 1. </think>",
        "<think>Step 2.</think>",
        "Hello ",
        "Claude!",
    ]
    assert resp.reasoning_content == "Step 1. Step 2."
    assert resp.content == "Hello Claude!"
    assert resp.finish_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "tu_1"
    assert resp.tool_calls[0].name == "echo"
    assert resp.tool_calls[0].arguments == {"value": "hi"}
    assert resp.usage == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "cached_tokens": 20,
    }

    # Non-streaming mock fallback still emits both thinking and text to on_token.
    class _NonStreamingMessages:
        async def create(self, **kwargs: Any) -> Any:
            del kwargs
            return types.SimpleNamespace(
                content=[
                    types.SimpleNamespace(type="thinking", thinking="Offline chain"),
                    types.SimpleNamespace(type="text", text="Offline reply"),
                ],
                stop_reason="end_turn",
                usage=None,
            )

    provider._anthropic_client = types.SimpleNamespace(messages=_NonStreamingMessages())
    fallback_tokens: List[str] = []
    resp2 = asyncio.run(
        provider.chat(
            messages=[{"role": "user", "content": "Fallback"}],
            on_token=fallback_tokens.append,
        )
    )
    assert fallback_tokens == ["<think>Offline chain</think>", "Offline reply"]
    assert resp2.reasoning_content == "Offline chain"
    assert resp2.content == "Offline reply"


def test_openai_compat_reasoning_details_thinking_and_codex_delta_variants() -> None:
    from annolid.core.agent.providers.codex_cli_provider import (
        _extract_codex_cli_reasoning_delta,
    )
    from annolid.core.agent.providers.openai_stream_utils import (
        OpenAIStreamAccumulator,
        extract_reasoning_from_obj,
    )

    # Priority order prevents double-counting when multiple fields exist on one delta.
    assert (
        extract_reasoning_from_obj(
            {
                "reasoning_content": "primary",
                "reasoning_details": [{"text": "secondary"}],
            }
        )
        == "primary"
    )
    assert (
        extract_reasoning_from_obj(
            {"reasoning_details": [{"type": "reasoning.text", "text": "OpenRouter "}]}
        )
        == "OpenRouter "
    )
    assert extract_reasoning_from_obj({"thinking": "Ollama compat"}) == "Ollama compat"

    acc = OpenAIStreamAccumulator()
    emitted: List[str] = []
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "reasoning_details": [
                            {"type": "reasoning.summary", "summary": "Plan 1. "}
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"thinking": "Plan 2."}}]},
        {"choices": [{"delta": {"content": "Final output"}, "finish_reason": "stop"}]},
    ]
    for ch in chunks:
        acc.process_chunk(ch, on_token=emitted.append)
    resp = acc.to_response()
    assert emitted == [
        "<think>Plan 1. </think>",
        "<think>Plan 2.</think>",
        "Final output",
    ]
    assert resp.reasoning_content == "Plan 1. Plan 2."
    assert resp.content == "Final output"

    # Codex Responses API handles reasoning_text.delta, reasoning.delta, and part break.
    codex_tokens: List[str] = []

    async def _fake_codex_variants():
        yield {"type": "response.reasoning_text.delta", "delta": "Alpha"}
        yield {"type": "response.reasoning_summary_part.done"}
        yield {"type": "response.reasoning.delta", "delta": "Beta"}
        yield {"type": "response.output_text.delta", "delta": "Answer"}
        yield {"type": "response.completed", "response": {"status": "completed"}}

    content, _calls, _reason, reasoning = asyncio.run(
        _consume_event_stream(_fake_codex_variants(), on_token=codex_tokens.append)
    )
    assert content == "Answer"
    assert reasoning == "Alpha\n\nBeta"
    assert codex_tokens == [
        "<think>Alpha</think>",
        "<think>\n\n</think>",
        "<think>Beta</think>",
        "Answer",
    ]

    # Codex CLI JSONL reasoning extractor emits only incremental suffixes.
    seen: Dict[str, str] = {}
    assert (
        _extract_codex_cli_reasoning_delta(
            '{"type": "item.updated", "item": {"id": "r1", "type": "reasoning", "text": "Checking"}}',
            seen_item_texts=seen,
        )
        == "Checking"
    )
    assert (
        _extract_codex_cli_reasoning_delta(
            '{"type": "item.completed", "item": {"id": "r1", "type": "reasoning", "text": "Checking files"}}',
            seen_item_texts=seen,
        )
        == " files"
    )
    assert (
        _extract_codex_cli_reasoning_delta(
            '{"type": "item.completed", "item": {"id": "r1", "type": "reasoning", "text": "Checking files"}}',
            seen_item_texts=seen,
        )
        == ""
    )


def test_direct_provider_text_request_and_native_gemini_stream_thinking_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from annolid.core.agent.providers.background_chat import (
        _run_provider_text_request,
        run_gemini_chat,
    )
    from annolid.core.agent.providers.base import LLMProvider, LLMResponse

    class _StreamingProvider(LLMProvider):
        def get_default_model(self) -> str:
            return "reasoning-test"

        async def chat(
            self,
            *,
            messages: List[Dict[str, Any]],
            tools: Optional[List[Dict[str, Any]]] = None,
            model: Optional[str] = None,
            max_tokens: int = 4096,
            temperature: Optional[float] = 0.7,
            timeout_seconds: Optional[float] = None,
            on_token: Optional[Callable[[str], None]] = None,
        ) -> LLMResponse:
            del messages, tools, model, max_tokens, temperature, timeout_seconds
            if callable(on_token):
                on_token("<think>Live thought 1. </think>")
                on_token("<think>Live thought 2.</think>")
                on_token("Streamed ")
                on_token("answer.")
            return LLMResponse(
                content="Streamed answer.",
                reasoning_content="Live thought 1. Live thought 2.",
                finish_reason="stop",
            )

    think_deltas: List[str] = []
    answer_deltas: List[str] = []
    final_text = asyncio.run(
        _run_provider_text_request(
            provider=_StreamingProvider(),
            provider_name="openai",
            model="reasoning-test",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=512,
            timeout_s=10.0,
            temperature=0.7,
            emit_thinking=think_deltas.append,
            emit_chunk=answer_deltas.append,
        )
    )
    # Thinking streamed live and NOT duplicated after completion.
    assert think_deltas == ["Live thought 1. ", "Live thought 2."]
    assert answer_deltas == ["Streamed ", "answer."]
    assert final_text == "Streamed answer."

    # Native google.generativeai stream=True extracts part.thought live.
    captured_gem_kwargs: Dict[str, Any] = {}

    class _FakeGenModel:
        def __init__(self, model_name: str, **_kw: Any) -> None:
            self.model_name = model_name

        def generate_content(self, content_input: Any, **kwargs: Any) -> Any:
            del content_input
            captured_gem_kwargs.update(kwargs)
            return iter(
                [
                    types.SimpleNamespace(
                        candidates=[
                            types.SimpleNamespace(
                                content=types.SimpleNamespace(
                                    parts=[
                                        types.SimpleNamespace(
                                            text="Gemini thought 1. ", thought=True
                                        )
                                    ]
                                )
                            )
                        ]
                    ),
                    types.SimpleNamespace(
                        candidates=[
                            types.SimpleNamespace(
                                content=types.SimpleNamespace(
                                    parts=[
                                        types.SimpleNamespace(
                                            text="Gemini thought 2.", thought=True
                                        ),
                                        types.SimpleNamespace(
                                            text="Visible ", thought=False
                                        ),
                                    ]
                                )
                            )
                        ]
                    ),
                    types.SimpleNamespace(
                        candidates=[
                            types.SimpleNamespace(
                                content=types.SimpleNamespace(
                                    parts=[
                                        types.SimpleNamespace(
                                            text="Gemini reply.", thought=False
                                        )
                                    ]
                                )
                            )
                        ]
                    ),
                ]
            )

    fake_genai = types.SimpleNamespace(
        configure=lambda **_kw: None,
        GenerativeModel=_FakeGenModel,
    )
    fake_google = types.SimpleNamespace(generativeai=fake_genai)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)

    gem_thoughts: List[str] = []
    gem_chunks: List[str] = []
    _prompt, gem_text = run_gemini_chat(
        prompt="Explain",
        image_path="",
        model="gemini-2.5-pro",
        provider_name="gemini",
        settings={"gemini": {"api_key": "test-key"}},
        emit_thinking=gem_thoughts.append,
        emit_chunk=gem_chunks.append,
    )
    assert captured_gem_kwargs.get("stream") is True
    assert gem_thoughts == ["Gemini thought 1. ", "Gemini thought 2."]
    assert gem_chunks == ["Visible ", "Gemini reply."]
    assert gem_text == "Visible Gemini reply."


def test_gui_thinking_bus_batching_keep_expanded_and_multi_iteration_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets import ai_chat_widget as ai_chat_widget_mod
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.services.chat_session import (
        AgentSessionManager,
        PersistentSessionStore,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    store = PersistentSessionStore(
        AgentSessionManager(sessions_dir=tmp_path / "sessions")
    )
    monkeypatch.setattr(ai_chat_widget_mod, "get_chat_session_store", lambda: store)
    monkeypatch.setattr(
        ai_chat_widget_mod, "get_agent_workspace_path", lambda: tmp_path / "workspace"
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = AIChatWidget()
    try:
        widget.show()
        app.processEvents()

        # 1. Coalesced bus drain preserves order + keep_thinking_expanded keeps panel open.
        widget.keep_thinking_expanded_checkbox.setChecked(True)
        widget._prepare_streaming_turn_ui("Deep analysis")
        widget._chat_task_active = True
        widget._active_turn_id = "turn-batch"
        bubble = widget._current_response_bubble
        assert bubble is not None

        for idx, tok in enumerate(["Think ", "step ", "one. ", "Step ", "two."], 1):
            widget.enqueue_outbound_bus_message(
                encode_outbound_chat_event(
                    OutboundChatEvent(
                        direction="outbound",
                        kind="thinking",
                        text=tok,
                        turn_id="turn-batch",
                        event_id=f"tb-{idx}",
                    )
                )
            )
        widget._drain_outbound_bus_messages()
        app.processEvents()
        assert bubble._thinking_text == "Think step one. Step two."
        assert bubble.thinking_view is not None and bubble.thinking_view.isVisible()
        assert bubble.thinking_view.property("streaming") == "true"

        for idx, tok in enumerate(["Final ", "answer."], 1):
            widget.enqueue_outbound_bus_message(
                encode_outbound_chat_event(
                    OutboundChatEvent(
                        direction="outbound",
                        kind="chunk",
                        text=tok,
                        turn_id="turn-batch",
                        event_id=f"cb-{idx}",
                    )
                )
            )
        widget.enqueue_outbound_bus_message(
            encode_outbound_chat_event(
                OutboundChatEvent(
                    direction="outbound",
                    kind="final",
                    text="Final answer.",
                    turn_id="turn-batch",
                )
            )
        )
        widget._drain_outbound_bus_messages()
        app.processEvents()
        assert bubble.text() == "Final answer."
        # Keep-thinking-expanded keeps the panel open after finish!
        assert bubble.thinking_view.isVisible()
        assert bubble.thinking_view.property("streaming") == "false"
        assert "finished" in bubble.thinking_toggle_button.text().lower()

        # 2. Multi-iteration tool turn re-opens thinking on iter 2 and finishes on iter 2 answer.
        widget.keep_thinking_expanded_checkbox.setChecked(False)
        widget._prepare_streaming_turn_ui("Tool workflow")
        widget._chat_task_active = True
        widget._active_turn_id = "turn-multi"
        bubble2 = widget._current_response_bubble
        assert bubble2 is not None

        widget.stream_chat_thinking("Iter 1 plan")
        widget.stream_chat_chunk("Checking tool...")
        app.processEvents()
        assert bubble2.thinking_view is not None
        assert not bubble2.thinking_view.isVisible()
        assert "finished" in bubble2.thinking_toggle_button.text().lower()

        widget.stream_chat_thinking("\n\nIter 2 synthesis")
        app.processEvents()
        assert bubble2.thinking_view.isVisible()
        assert bubble2.thinking_view.property("streaming") == "true"
        assert "running" in bubble2.thinking_toggle_button.text().lower()

        widget.stream_chat_chunk(" Done.")
        app.processEvents()
        assert not bubble2.thinking_view.isVisible()
        assert bubble2.thinking_view.property("streaming") == "false"
        assert "finished" in bubble2.thinking_toggle_button.text().lower()
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_tool_execution_anthropic_forwards_reasoning_effort() -> None:
    from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider
    from annolid.core.agent.tool_execution import build_default_llm_callable
    from annolid.utils.llm_settings import LLMConfig

    _call, _model_name, provider_impl = build_default_llm_callable(
        provider="anthropic",
        model="claude-sonnet-4-5",
        profile="playground",
        default_temperature=0.5,
        resolve_llm_config_fn=lambda **_kw: LLMConfig(
            provider="anthropic",
            model="claude-sonnet-4-5",
            params={"api_key": "test-ant-key", "reasoning_effort": "high"},
        ),
        provider_kind_fn=lambda *_a, **_kw: "anthropic",
        load_llm_settings_fn=lambda: {},
        resolve_openai_compat_fn=lambda cfg: cfg,
        resolve_openai_codex_fn=lambda cfg: cfg,
        resolve_codex_cli_fn=lambda cfg: cfg,
        resolve_antigravity_cli_fn=lambda cfg: cfg,
        openai_compat_provider_cls=object,
        openai_codex_provider_cls=object,
        codex_cli_provider_cls=object,
        antigravity_cli_provider_cls=object,
        unified_llm_provider_cls=UnifiedLLMProvider,
        raise_for_error_response_fn=lambda *_a, **_kw: None,
        logger_obj=types.SimpleNamespace(warning=lambda *_a, **_kw: None),
    )
    assert isinstance(provider_impl, UnifiedLLMProvider)
    assert provider_impl.reasoning_effort == "high"
