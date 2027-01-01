"""Ordered streaming progress, `<think>` parsing, and structured event dispatch."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import inspect
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from annolid.utils.logger import logger

__all__ = [
    "StreamTokenProgressTracker",
    "ThinkTagStreamParser",
    "apply_reasoning_content",
    "capture_iteration_thinking",
    "extract_think_tags",
    "split_thinking_and_answer",
    "strip_think_tags",
]

_THINK_TAG_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<thought>", "</thought>"),
)
_THINK_BLOCK_RE = re.compile(
    r"<(think|thinking|thought)>([\s\S]*?)</\1>",
    re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(think|thinking|thought)>([\s\S]*)$",
    re.IGNORECASE,
)


class ThinkTagStreamParser:
    """Incremental parser for `<think>`/`<thinking>`/`<thought>` tags split across chunks."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._active_close_tag = self._CLOSE_TAG
        self._pending = ""
        self._thought_chunks: List[str] = []
        self._output_chunks: List[str] = []

    @property
    def in_think(self) -> bool:
        return self._in_think

    @property
    def thought_text(self) -> str:
        return "".join(self._thought_chunks)

    @property
    def output_text(self) -> str:
        return "".join(self._output_chunks)

    @staticmethod
    def _trailing_partial_tag_len(text: str, tags: Tuple[str, ...]) -> int:
        lower = text.lower()
        best = 0
        for tag in tags:
            max_len = min(len(lower), len(tag) - 1)
            for length in range(max_len, best, -1):
                if lower.endswith(tag[:length]):
                    best = length
                    break
        return best

    @staticmethod
    def _find_next_open_tag(text: str) -> Tuple[int, str, str]:
        lower = text.lower()
        best_idx = -1
        best_open = ""
        best_close = ""
        for open_tag, close_tag in _THINK_TAG_PAIRS:
            idx = lower.find(open_tag)
            if idx >= 0 and (best_idx < 0 or idx < best_idx):
                best_idx = idx
                best_open = open_tag
                best_close = close_tag
        return best_idx, best_open, best_close

    def feed(self, chunk: str) -> Tuple[str, str]:
        raw = str(chunk or "")
        if not raw:
            return "", ""
        buf = self._pending + raw
        self._pending = ""
        thought_delta: List[str] = []
        output_delta: List[str] = []

        open_tags = tuple(pair[0] for pair in _THINK_TAG_PAIRS)

        while buf:
            if self._in_think:
                target = self._active_close_tag
                idx = buf.lower().find(target)
                if idx >= 0:
                    prefix = buf[:idx]
                    if prefix:
                        self._thought_chunks.append(prefix)
                        thought_delta.append(prefix)
                    buf = buf[idx + len(target) :]
                    self._in_think = False
                    self._active_close_tag = self._CLOSE_TAG
                    continue
                partial_len = self._trailing_partial_tag_len(buf, (target,))
                if partial_len:
                    emit = buf[:-partial_len]
                    self._pending = buf[-partial_len:]
                else:
                    emit = buf
                if emit:
                    self._thought_chunks.append(emit)
                    thought_delta.append(emit)
                break

            idx, open_tag, close_tag = self._find_next_open_tag(buf)
            if idx >= 0:
                prefix = buf[:idx]
                if prefix:
                    self._output_chunks.append(prefix)
                    output_delta.append(prefix)
                buf = buf[idx + len(open_tag) :]
                self._in_think = True
                self._active_close_tag = close_tag
                continue

            partial_len = self._trailing_partial_tag_len(buf, open_tags)
            if partial_len:
                emit = buf[:-partial_len]
                self._pending = buf[-partial_len:]
            else:
                emit = buf
            if emit:
                self._output_chunks.append(emit)
                output_delta.append(emit)
            break

        return "".join(thought_delta), "".join(output_delta)

    def flush(self) -> Tuple[str, str]:
        if not self._pending:
            return "", ""
        leftover = self._pending
        self._pending = ""
        if self._in_think:
            self._thought_chunks.append(leftover)
            return leftover, ""
        self._output_chunks.append(leftover)
        return "", leftover


def split_thinking_and_answer(text: str | None) -> Tuple[str, str]:
    """Split `<think>`/`<thinking>`/`<thought>` blocks (including unclosed tail) from answer text.

    Returns ``(thinking_text, clean_answer_text)``.
    """
    raw = str(text or "")
    if not raw:
        return "", ""
    thought_parts: List[str] = []

    def _collect_closed(match: re.Match[str]) -> str:
        body = str(match.group(2) or "").strip()
        if body:
            thought_parts.append(body)
        return ""

    without_closed = _THINK_BLOCK_RE.sub(_collect_closed, raw)
    unclosed_match = _UNCLOSED_THINK_RE.search(without_closed)
    if unclosed_match is not None:
        tail_body = str(unclosed_match.group(2) or "").strip()
        if tail_body:
            thought_parts.append(tail_body)
        without_closed = without_closed[: unclosed_match.start()]

    thinking = "\n\n".join(thought_parts).strip()
    answer = re.sub(r"\n{3,}", "\n\n", without_closed).strip()
    return thinking, answer


def strip_think_tags(text: str | None) -> str:
    """Remove `<think>`/`<thinking>`/`<thought>` sections (including unclosed tails)."""
    _, answer = split_thinking_and_answer(text)
    return answer


def extract_think_tags(text: str | None) -> str:
    """Return concatenated `<think>`/`<thinking>`/`<thought>` content when present."""
    thinking, _ = split_thinking_and_answer(text)
    return thinking


def apply_reasoning_content(response: Any) -> Tuple[str, str]:
    """Wrap response ``reasoning_content`` into a leading ``<think>`` block when needed."""
    assistant_text = str(response.get("content") or "")
    reasoning = str(response.get("reasoning_content") or "").strip()
    if reasoning and not re.match(
        r"^\s*<(?:think|thinking|thought)>", assistant_text, re.IGNORECASE
    ):
        assistant_text = f"<think>\n{reasoning}\n</think>\n\n{assistant_text}".strip()
        if isinstance(response, dict):
            response["content"] = assistant_text
    return assistant_text, reasoning


async def capture_iteration_thinking(
    *,
    stream_tracker: "StreamTokenProgressTracker",
    assistant_text: str,
    reasoning: str,
    has_prior_thinking: bool,
    has_tool_calls: bool,
    active_node_id: str,
    on_event: Optional[Callable[[Dict[str, Any]], Any]],
    on_progress: Optional[Callable[[str], Any]],
    dispatch_progress: Callable[[Callable[[str], Any], str], Awaitable[None]],
    extract_think_fn: Callable[[Optional[str]], str],
    logger_obj: Any = logger,
) -> str:
    """Collect iteration thinking and dispatch non-streamed reasoning cleanly."""
    if stream_tracker.saw_thinking:
        return stream_tracker.thought_text.strip()
    iter_thinking = str(reasoning or extract_think_fn(assistant_text) or "").strip()
    if not iter_thinking:
        return ""
    if on_event is not None:
        prefix = "\n\n" if has_prior_thinking else ""
        try:
            maybe = on_event(
                {
                    "type": "thinking_delta",
                    "delta": prefix + iter_thinking,
                    "node_id": active_node_id,
                }
            )
            if inspect.isawaitable(maybe):
                await maybe
        except Exception as exc:
            logger_obj.warning("on_event thinking_delta failed: %s", exc)
    elif on_progress is not None and not has_tool_calls:
        await dispatch_progress(on_progress, f"<think>{iter_thinking}</think>")
    return iter_thinking


class StreamTokenProgressTracker:
    """Coordinate `<think>` parsing, ordered progress/chunk callbacks, and visualizer ticks."""

    def __init__(
        self,
        *,
        on_progress: Optional[Callable[[str], Any]],
        dispatch_progress: Callable[[Callable[[str], Any], str], Awaitable[None]],
        background_tasks: set[asyncio.Task[Any]],
        notify_visualizer: Callable[..., None],
        active_node_id: str,
        parent_id: str,
        on_chunk: Optional[Callable[[str], Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        thinking_prefix: str = "",
        logger_obj: Any = logger,
    ) -> None:
        self._parser = ThinkTagStreamParser()
        self._on_progress = on_progress
        self._on_chunk = on_chunk
        self._on_event = on_event
        self._thinking_prefix = str(thinking_prefix or "")
        self._emitted_thinking_prefix = False
        self._dispatch_progress = dispatch_progress
        self._background_tasks = background_tasks
        self._notify_visualizer = notify_visualizer
        self._active_node_id = active_node_id
        self._parent_id = parent_id
        self._logger = logger_obj
        self._last_update = time.perf_counter()
        self._last_progress_at = 0.0
        self._last_progress_text = ""
        self._pending_progress_text = ""
        self._runtime_loop = asyncio.get_running_loop()
        # Preserve strict FIFO ordering across async callback invocations.
        self._queue: List[Tuple[str, Any]] = []
        self._drain_task: Optional[asyncio.Task[Any]] = None

    @property
    def thought_text(self) -> str:
        return self._parser.thought_text

    @property
    def output_text(self) -> str:
        return self._parser.output_text

    @property
    def saw_thinking(self) -> bool:
        return bool(self._parser.thought_text.strip())

    def _enqueue(self, kind: str, payload: Any) -> None:
        self._queue.append((kind, payload))
        if self._drain_task is None or self._drain_task.done():
            task = self._runtime_loop.create_task(self._drain_queue())
            self._drain_task = task
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _drain_queue(self) -> None:
        while self._queue:
            kind, payload = self._queue.pop(0)
            try:
                if kind == "progress" and self._on_progress is not None:
                    await self._dispatch_progress(self._on_progress, str(payload))
                elif kind == "chunk" and self._on_chunk is not None:
                    maybe = self._on_chunk(str(payload))
                    if inspect.isawaitable(maybe):
                        await maybe
                elif kind == "event" and self._on_event is not None:
                    maybe = self._on_event(dict(payload))
                    if inspect.isawaitable(maybe):
                        await maybe
            except Exception as exc:
                self._logger.warning("stream %s callback failed: %s", kind, exc)

    def _schedule_progress(self, text: str) -> None:
        if self._on_progress is None or not text or text == self._last_progress_text:
            return
        self._last_progress_text = text
        self._pending_progress_text = ""
        self._last_progress_at = time.perf_counter()
        self._enqueue("progress", text)

    def on_token(self, token: str) -> None:
        raw_token = str(token or "")
        if not raw_token:
            return
        thought_delta, output_delta = self._parser.feed(raw_token)
        if not thought_delta and not output_delta:
            return

        if thought_delta and self._on_event is not None:
            emit_delta = thought_delta
            if self._thinking_prefix and not self._emitted_thinking_prefix:
                emit_delta = self._thinking_prefix + emit_delta
                self._emitted_thinking_prefix = True
            self._enqueue(
                "event",
                {
                    "type": "thinking_delta",
                    "delta": emit_delta,
                    "node_id": self._active_node_id,
                },
            )

        if output_delta:
            if self._on_chunk is not None:
                self._enqueue("chunk", output_delta)
            if self._on_event is not None:
                self._enqueue(
                    "event",
                    {
                        "type": "answer_delta",
                        "delta": output_delta,
                        "node_id": self._active_node_id,
                    },
                )

        now = time.perf_counter()
        # Only forward thinking text through legacy `on_progress` when no
        # structured `on_event` consumer is attached, and wrap in `<think>` tags
        # so external bus channels strip private reasoning while visualizer hooks
        # recognize it cleanly. NEVER dump final answer `output_text` here.
        if self._on_progress is not None and self._on_event is None:
            raw_thought = self._parser.thought_text.strip()
            progress_text = f"<think>{raw_thought}</think>" if raw_thought else ""
            if progress_text and progress_text != self._last_progress_text:
                if (
                    self._last_progress_at == 0.0
                    or (now - self._last_progress_at) >= 0.05
                ):
                    self._schedule_progress(progress_text)
                else:
                    self._pending_progress_text = progress_text

        if now - self._last_update > 0.5:
            self._last_update = now
            current_thought = self._parser.thought_text
            current_output = self._parser.output_text
            short_thought = (
                (current_thought[-100:] + "...")
                if len(current_thought) > 100
                else current_thought
            )
            short_output = (
                (current_output[-100:] + "...")
                if len(current_output) > 100
                else current_output
            )
            self._notify_visualizer(
                self._active_node_id,
                "active",
                f"Output: {short_output}" if short_output else "Thinking...",
                thinking=short_thought,
                parent=self._parent_id.lower() if self._parent_id else "",
                context="streaming",
            )

    def flush(self) -> None:
        thought_tail, output_tail = self._parser.flush()
        if thought_tail and self._on_event is not None:
            emit_tail = thought_tail
            if self._thinking_prefix and not self._emitted_thinking_prefix:
                emit_tail = self._thinking_prefix + emit_tail
                self._emitted_thinking_prefix = True
            self._enqueue(
                "event",
                {
                    "type": "thinking_delta",
                    "delta": emit_tail,
                    "node_id": self._active_node_id,
                },
            )
        if output_tail:
            if self._on_chunk is not None:
                self._enqueue("chunk", output_tail)
            if self._on_event is not None:
                self._enqueue(
                    "event",
                    {
                        "type": "answer_delta",
                        "delta": output_tail,
                        "node_id": self._active_node_id,
                    },
                )
        if self._on_progress is not None and self._on_event is None:
            raw_thought = self._parser.thought_text.strip()
            flushed_text = self._pending_progress_text or (
                f"<think>{raw_thought}</think>" if raw_thought else ""
            )
            if flushed_text and flushed_text != self._last_progress_text:
                self._schedule_progress(flushed_text)

    async def wait_drained(self) -> None:
        task = self._drain_task
        if task is not None and not task.done():
            with suppress(Exception):
                await task
