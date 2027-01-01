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
