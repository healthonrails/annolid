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
    "extract_think_tags",
    "strip_think_tags",
]


class ThinkTagStreamParser:
    """Incremental parser for `<think>...</think>` tags split across arbitrary chunks."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""
        self._thought_chunks: List[str] = []
        self._output_chunks: List[str] = []

    @property
    def thought_text(self) -> str:
        return "".join(self._thought_chunks)

    @property
    def output_text(self) -> str:
        return "".join(self._output_chunks)

    @staticmethod
    def _trailing_partial_tag_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0

    def feed(self, chunk: str) -> Tuple[str, str]:
        raw = str(chunk or "")
        if not raw:
            return "", ""
        buf = self._pending + raw
        self._pending = ""
        thought_delta: List[str] = []
        output_delta: List[str] = []

        while buf:
            target = self._CLOSE_TAG if self._in_think else self._OPEN_TAG
            idx = buf.find(target)
            if idx >= 0:
                prefix = buf[:idx]
                if prefix:
                    if self._in_think:
                        self._thought_chunks.append(prefix)
                        thought_delta.append(prefix)
                    else:
                        self._output_chunks.append(prefix)
                        output_delta.append(prefix)
                buf = buf[idx + len(target) :]
                self._in_think = not self._in_think
                continue

            partial_len = self._trailing_partial_tag_len(buf, target)
            if partial_len:
                emit = buf[:-partial_len]
                self._pending = buf[-partial_len:]
            else:
                emit = buf
            if emit:
                if self._in_think:
                    self._thought_chunks.append(emit)
                    thought_delta.append(emit)
                else:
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


def strip_think_tags(text: str | None) -> str:
    """Remove ``<think>...</think>`` sections from model content."""
    raw = str(text or "")
    if not raw:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()


def extract_think_tags(text: str | None) -> str:
    """Return concatenated ``<think>...</think>`` content when present."""
    raw = str(text or "")
    if not raw:
        return ""
    blocks = re.findall(r"<think>([\s\S]*?)</think>", raw)
    if not blocks:
        return ""
    return "\n".join(str(block or "").strip() for block in blocks if block).strip()


def apply_reasoning_content(response: Any) -> Tuple[str, str]:
    """Wrap response ``reasoning_content`` into a leading ``<think>`` block when needed."""
    assistant_text = str(response.get("content") or "")
    reasoning = str(response.get("reasoning_content") or "").strip()
    if reasoning and not assistant_text.startswith("<think>"):
        assistant_text = f"<think>\n{reasoning}\n</think>\n\n{assistant_text}".strip()
        if isinstance(response, dict):
            response["content"] = assistant_text
    return assistant_text, reasoning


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
        logger_obj: Any = logger,
    ) -> None:
        self._parser = ThinkTagStreamParser()
        self._on_progress = on_progress
        self._on_chunk = on_chunk
        self._on_event = on_event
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
            self._enqueue(
                "event",
                {
                    "type": "thinking_delta",
                    "delta": thought_delta,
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
        if self._on_progress is not None:
            progress_text = (
                self._parser.thought_text.strip() or self._parser.output_text.strip()
            )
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
            self._enqueue(
                "event",
                {
                    "type": "thinking_delta",
                    "delta": thought_tail,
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
        if self._on_progress is not None:
            flushed_text = (
                self._pending_progress_text
                or self._parser.thought_text.strip()
                or self._parser.output_text.strip()
            )
            if flushed_text and flushed_text != self._last_progress_text:
                self._schedule_progress(flushed_text)

    async def wait_drained(self) -> None:
        task = self._drain_task
        if task is not None and not task.done():
            with suppress(Exception):
                await task
