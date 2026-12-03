"""Session memory consolidation, history windowing, and layer sync for AgentLoop."""

from __future__ import annotations

import asyncio
from datetime import datetime
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from annolid.utils.logger import logger

from .memory import AgentMemoryStore
from .memory_store.flush import append_pre_compaction_flush
from .tool_call_utils import (
    extract_text_tool_calls,
    normalize_tool_arguments,
    sanitize_tool_call_requests,
)

MIN_CONSOLIDATION_TRANSCRIPT_CHARS = 64
REMEMBER_NOTE_RE = re.compile(
    r"^\s*(?:please\s+)?remember(?:\s+that)?\s+(.+?)\s*$",
    flags=re.IGNORECASE,
)


def strip_think_blocks(text: Optional[str]) -> str:
    """Remove <think>...</think> sections from model output."""
    raw = str(text or "")
    if not raw:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()


def format_memory_facts(facts: Mapping[str, str]) -> str:
    """Render session memory facts as a system-prompt bullet block."""
    lines = ["Session memory facts (use when relevant):"]
    for key, value in facts.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def format_consolidation_transcript(history: Sequence[Mapping[str, Any]]) -> str:
    """Format archived conversation turns into a compact consolidation transcript."""
    lines: List[str] = []
    for item in history:
        role = str(item.get("role") or "unknown").upper()
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        tools_used = item.get("tools_used")
        if isinstance(tools_used, (list, tuple)):
            used = [str(t).strip() for t in tools_used if str(t).strip()]
            if used:
                lines.append(f"{role} [tools: {', '.join(used)}]: {content}")
                continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines).strip()


def build_consolidation_prompt(transcript: str, current_memory: str) -> str:
    """Build the system prompt instructing the LLM how to consolidate memory."""
    return (
        "Consolidate the archived chat transcript into two outputs.\n"
        "Return strict JSON with keys: history_entry, memory_update.\n"
        "- history_entry: one compact grep-friendly line prefixed with "
        "[YYYY-MM-DD HH:MM].\n"
        "- memory_update: full updated MEMORY.md text. Keep facts stable and "
        "do not invent details.\n"
        "- If no long-term facts changed, return current memory unchanged.\n\n"
        f"Current MEMORY.md:\n{current_memory.strip()}\n\n"
        f"Archived Transcript:\n{transcript}"
    )


def build_save_memory_tool_schema() -> List[Dict[str, Any]]:
    """Return the OpenAI-style function tool schema for ``save_memory``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "save_memory",
                "description": (
                    "Save memory consolidation with history_entry and memory_update."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "history_entry": {
                            "type": "string",
                            "description": (
                                "One grep-friendly summary line prefixed with "
                                "[YYYY-MM-DD HH:MM]."
                            ),
                        },
                        "memory_update": {
                            "type": "string",
                            "description": "Full updated MEMORY.md markdown text.",
                        },
                    },
                    "required": ["history_entry", "memory_update"],
                },
            },
        }
    ]


def try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object directly or from the outermost brace slice."""
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return dict(parsed)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return dict(parsed)
    except Exception:
        return None
    return None


def normalize_history_entry(entry: str) -> str:
    """Ensure non-empty history entries carry a ``[YYYY-MM-DD HH:MM]`` prefix."""
    text = str(entry or "").strip()
    if not text:
        return ""
    if not text.startswith("["):
        stamp = datetime.now().strftime("[%Y-%m-%d %H:%M]")
        text = f"{stamp} {text}"
    return text


def fallback_history_entry(transcript: str) -> str:
    """Synthesize a bounded timestamped history line when LLM consolidation is skipped."""
    lines = [ln.strip() for ln in str(transcript or "").splitlines() if ln.strip()]
    summary = " | ".join(lines[:2])[:500]
    if not summary:
        summary = "Session history consolidated."
    return normalize_history_entry(summary)


def is_valid_memory_update(previous: str, candidate: str) -> bool:
    """Reject destructive shrink/bloat anomalies when updating MEMORY.md."""
    new_text = str(candidate or "")
    old_text = str(previous or "")
    if new_text == old_text:
        return True
    if not new_text.strip():
        return not old_text.strip()
    if old_text.strip():
        old_len = len(old_text.strip())
        new_len = len(new_text.strip())
        if new_len < max(40, int(old_len * 0.2)):
            return False
        if new_len > int(old_len * 4.0):
            return False
    return True


def _default_extract_tool_calls(response: Mapping[str, Any]) -> List[Dict[str, Any]]:
    raw_calls = response.get("tool_calls") or []
    normalized: List[Dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, Mapping):
            continue
        call_id = str(item.get("id") or "")
        name = str(item.get("name") or "")
        args = item.get("arguments", {})
        if not name:
            function = item.get("function")
            if isinstance(function, Mapping):
                name = str(function.get("name") or "")
                args = function.get("arguments", args)
        if not call_id:
            call_id = f"call_{len(normalized)}"
        if not name:
            continue
        normalized.append({"id": call_id, "name": name, "arguments": args})
    if not normalized:
        legacy = response.get("function_call")
        if isinstance(legacy, Mapping):
            legacy_name = str(legacy.get("name") or "").strip()
            if legacy_name:
                normalized.append(
                    {
                        "id": "call_0",
                        "name": legacy_name,
                        "arguments": legacy.get("arguments", {}),
                    }
                )
    if not normalized:
        content = str(response.get("content") or "")
        normalized.extend(extract_text_tool_calls(content))
    return normalized


class SessionMemoryConsolidator:
    """Owns history windowing, consolidation LLM requests, and MEMORY/HISTORY persistence."""

    MIN_CONSOLIDATION_TRANSCRIPT_CHARS = MIN_CONSOLIDATION_TRANSCRIPT_CHARS
    REMEMBER_NOTE_RE = REMEMBER_NOTE_RE

    def __init__(
        self,
        *,
        memory_store: Optional[Any] = None,
        memory_config: Optional[Any] = None,
        workspace: Optional[str | Path] = None,
        llm_callable: Optional[Any] = None,
        model: str = "unknown",
        llm_timeout_seconds: Optional[float] = None,
        get_memory_store: Optional[Callable[[], Any]] = None,
        get_memory_config: Optional[Callable[[], Any]] = None,
        get_workspace: Optional[Callable[[], Optional[str]]] = None,
        get_llm_callable: Optional[Callable[[], Any]] = None,
        get_model: Optional[Callable[[], str]] = None,
        get_llm_timeout_seconds: Optional[Callable[[], Optional[float]]] = None,
        extract_tool_calls: Optional[
            Callable[[Mapping[str, Any]], List[Dict[str, Any]]]
        ] = None,
        sanitize_tool_calls: Optional[Callable[..., List[Dict[str, Any]]]] = None,
        normalize_args: Optional[Callable[[Any], Dict[str, Any]]] = None,
        strip_think_fn: Optional[Callable[[Optional[str]], str]] = None,
        get_min_transcript_chars: Optional[Callable[[], int]] = None,
        logger_obj: Optional[Any] = None,
    ) -> None:
        self._memory_store_val = memory_store
        self._memory_config_val = memory_config
        self._workspace_val = str(workspace) if workspace is not None else None
        self._llm_callable_val = llm_callable
        self._model_val = str(model or "unknown")
        self._llm_timeout_val = llm_timeout_seconds
        self._get_memory_store = get_memory_store
        self._get_memory_config = get_memory_config
        self._get_workspace = get_workspace
        self._get_llm_callable = get_llm_callable
        self._get_model = get_model
        self._get_llm_timeout_seconds = get_llm_timeout_seconds
        self._extract_tool_calls_fn = extract_tool_calls
        self._sanitize_tool_calls_fn = sanitize_tool_calls
        self._normalize_args_fn = normalize_args
        self._strip_think_fn = strip_think_fn
        self._get_min_transcript_chars = get_min_transcript_chars
        self._logger = logger_obj or logger

    def _store(self) -> Any:
        if callable(self._get_memory_store):
            return self._get_memory_store()
        return self._memory_store_val

    def _config(self) -> Any:
        if callable(self._get_memory_config):
            return self._get_memory_config()
        return self._memory_config_val

    def _workspace(self) -> Optional[str]:
        if callable(self._get_workspace):
            return self._get_workspace()
        return self._workspace_val

    def _llm_callable(self) -> Any:
        if callable(self._get_llm_callable):
            return self._get_llm_callable()
        return self._llm_callable_val

    def _model(self) -> str:
        if callable(self._get_model):
            return str(self._get_model())
        return self._model_val

    def _llm_timeout(self) -> Optional[float]:
        if callable(self._get_llm_timeout_seconds):
            return self._get_llm_timeout_seconds()
        return self._llm_timeout_val

    def _min_transcript_chars(self) -> int:
        if callable(self._get_min_transcript_chars):
            return int(self._get_min_transcript_chars())
        return int(self.MIN_CONSOLIDATION_TRANSCRIPT_CHARS)

    def _extract_calls(self, response: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if callable(self._extract_tool_calls_fn):
            return self._extract_tool_calls_fn(response)
        return _default_extract_tool_calls(response)

    def _sanitize_calls(
        self,
        tool_calls: Sequence[Mapping[str, Any]],
        *,
        allowed_tool_names: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        if callable(self._sanitize_tool_calls_fn):
            return self._sanitize_tool_calls_fn(
                tool_calls, allowed_tool_names=allowed_tool_names
            )
        return sanitize_tool_call_requests(
            tool_calls,
            allowed_tool_names=sorted(str(n) for n in (allowed_tool_names or ())),
        )

    def _normalize_args(self, raw_args: Any) -> Dict[str, Any]:
        if callable(self._normalize_args_fn):
            return self._normalize_args_fn(raw_args)
        return normalize_tool_arguments(raw_args)

    def _strip_think(self, text: Optional[str]) -> str:
        if callable(self._strip_think_fn):
            return self._strip_think_fn(text)
        return strip_think_blocks(text)

    def remember(self, session_id: str, key: str, value: str) -> None:
        self._store().set_fact(session_id, key, value)
        workspace = self._workspace()
        if not workspace:
            return
        try:
            memory = AgentMemoryStore(Path(workspace))
            existing = memory.read_long_term().rstrip()
            entry = f"- {str(key).strip()}: {str(value).strip()}".strip()
            if not entry or entry == "- :":
                return
            if existing:
                memory.write_long_term(existing + "\n" + entry + "\n")
            else:
                memory.write_long_term(entry + "\n")
        except Exception:
            # Best-effort long-term persistence should not break the turn flow.
            return

    def persist_long_term_memory_note_from_user_text(self, text: str) -> None:
        workspace = self._workspace()
        if not workspace:
            return
        match = self.REMEMBER_NOTE_RE.match(str(text or ""))
        if match is None:
            return
        note = str(match.group(1) or "").strip()
        if not note:
            return
        line = f"- {note}"
        try:
            memory = AgentMemoryStore(Path(workspace))
            existing = memory.read_long_term().rstrip()
            existing_lines = {ln.strip() for ln in existing.splitlines() if ln.strip()}
            if line in existing_lines:
                return
            if existing:
                memory.write_long_term(existing + "\n" + line + "\n")
            else:
                memory.write_long_term(line + "\n")
        except Exception:
            return

    def history_persist_limit(self) -> int:
        cfg = self._config()
        max_hist = int(getattr(cfg, "max_history_messages", 24))
        window = int(getattr(cfg, "memory_window", 50))
        return max(4, max_hist, window * 2)

    async def consolidate_memory(
        self,
        *,
        session_id: str,
        history: Sequence[Mapping[str, Any]],
        request_consolidation: Optional[
            Callable[..., Awaitable[Dict[str, Any]]]
        ] = None,
    ) -> List[Dict[str, Any]]:
        started = time.perf_counter()
        cfg = self._config()
        window = max(4, int(getattr(cfg, "memory_window", 50)))
        if len(history) <= window:
            return [dict(m) for m in history]
        keep_count = min(10, max(2, window // 2))
        cursor = self.get_last_consolidated_cursor(
            session_id=session_id,
            history_len=len(history),
        )
        archive_end = max(0, len(history) - keep_count)
        keep = [dict(m) for m in history[archive_end:]]
        archive = [dict(m) for m in history[cursor:archive_end]]
        outcome = "noop"
        if not archive:
            if len(history) > len(keep):
                self.replace_session_history(session_id, keep)
                self.set_last_consolidated_cursor(session_id=session_id, value=0)
            outcome = "no_archive"
            self._logger.info(
                "memory consolidation session=%s outcome=%s history_len=%d archive_len=%d keep_len=%d cursor=%d elapsed_ms=%.1f",
                session_id,
                outcome,
                len(history),
                0,
                len(keep),
                cursor,
                (time.perf_counter() - started) * 1000.0,
            )
            return keep

        workspace = self._workspace()
        if not workspace:
            self.replace_session_history(session_id, keep)
            self.set_last_consolidated_cursor(session_id=session_id, value=0)
            outcome = "no_workspace"
            self._logger.info(
                "memory consolidation session=%s outcome=%s history_len=%d archive_len=%d keep_len=%d cursor=%d elapsed_ms=%.1f",
                session_id,
                outcome,
                len(history),
                len(archive),
                len(keep),
                cursor,
                (time.perf_counter() - started) * 1000.0,
            )
            return keep

        transcript = format_consolidation_transcript(archive)
        try:
            memory = AgentMemoryStore(Path(workspace))
            self.flush_archive_to_daily_log(
                memory=memory,
                session_id=session_id,
                transcript=transcript,
                archive_len=len(archive),
            )
            old_long_term = memory.read_long_term()
            if self.should_skip_memory_consolidation_llm(transcript=transcript):
                history_entry = fallback_history_entry(transcript)
                if history_entry:
                    memory.append_history(history_entry)
                    self.append_memory_audit(
                        session_id=session_id,
                        scope="working_memory",
                        mutation="consolidation_history_entry",
                        reason="append consolidation history entry",
                        before="",
                        after=history_entry,
                    )
                self.set_last_consolidated_cursor(session_id=session_id, value=0)
                outcome = "skipped_short_transcript"
                self._logger.info(
                    "memory consolidation session=%s outcome=%s history_len=%d archive_len=%d keep_len=%d cursor=%d transcript_chars=%d elapsed_ms=%.1f",
                    session_id,
                    outcome,
                    len(history),
                    len(archive),
                    len(keep),
                    cursor,
                    len(transcript),
                    (time.perf_counter() - started) * 1000.0,
                )
                self.replace_session_history(session_id, keep)
                return keep
            requester = (
                request_consolidation
                if callable(request_consolidation)
                else self.request_memory_consolidation
            )
            payload = await requester(
                transcript=transcript,
                current_memory=old_long_term,
            )
            history_entry = normalize_history_entry(
                str(payload.get("history_entry") or "").strip()
            )
            if history_entry:
                memory.append_history(history_entry)
            updated_memory = str(payload.get("memory_update") or "")
            if is_valid_memory_update(old_long_term, updated_memory):
                if updated_memory != old_long_term:
                    memory.write_long_term(updated_memory)
                    self.append_memory_audit(
                        session_id=session_id,
                        scope="long_term_memory",
                        mutation="consolidation_memory_update",
                        reason="apply LLM memory consolidation update",
                        before=old_long_term,
                        after=updated_memory,
                    )
            self.replace_session_history(session_id, keep)
            self.set_last_consolidated_cursor(session_id=session_id, value=0)
            outcome = "llm_consolidated"
        except Exception as exc:
            # Preserve unconsolidated session history when consolidation fails
            # so user context is not silently lost.
            outcome = "failed"
            self._logger.warning(
                "memory consolidation failed for session=%s: %s", session_id, exc
            )
        self._logger.info(
            "memory consolidation session=%s outcome=%s history_len=%d archive_len=%d keep_len=%d cursor=%d elapsed_ms=%.1f",
            session_id,
            outcome,
            len(history),
            len(archive),
            len(keep),
            cursor,
            (time.perf_counter() - started) * 1000.0,
        )
        self.record_memory_telemetry(
            session_id=session_id,
            outcome=outcome,
            history_len=len(history),
            archive_len=len(archive),
            keep_len=len(keep),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
        return history if outcome == "failed" else keep

    @staticmethod
    def flush_archive_to_daily_log(
        *,
        memory: AgentMemoryStore,
        session_id: str,
        transcript: str,
        archive_len: int,
    ) -> None:
        _ = append_pre_compaction_flush(
            store=memory,
            session_id=session_id,
            transcript=transcript,
            archive_len=archive_len,
            max_chars=6000,
        )

    def should_consolidate_memory(
        self,
        *,
        session_id: str,
        history_len: int,
        turn_seq: int,
    ) -> bool:
        cfg = self._config()
        window = max(4, int(getattr(cfg, "memory_window", 50)))
        if history_len <= max(2, window):
            return False
        next_turn = self.get_session_meta_int(
            session_id=session_id,
            key="next_consolidation_turn",
            default=1,
        )
        return int(turn_seq) >= int(next_turn)

    def set_next_consolidation_turn(self, *, session_id: str, turn_seq: int) -> None:
        cfg = self._config()
        spacing = max(2, int(getattr(cfg, "memory_window", 50)) // 3)
        self.update_session_meta(
            session_id=session_id,
            updates={"next_consolidation_turn": int(turn_seq) + int(spacing)},
        )

    def increment_session_turn_counter(self, session_id: str) -> int:
        current = self.get_session_meta_int(
            session_id=session_id,
            key="turn_counter",
            default=0,
        )
        nxt = int(current) + 1
        self.update_session_meta(session_id=session_id, updates={"turn_counter": nxt})
        return nxt

    def get_session_meta_int(self, *, session_id: str, key: str, default: int) -> int:
        getter = getattr(self._store(), "get_session_metadata", None)
        if not callable(getter):
            return int(default)
        try:
            meta = getter(session_id)
        except Exception:
            return int(default)
        if not isinstance(meta, Mapping):
            return int(default)
        try:
            return int(meta.get(str(key), default) or default)
        except Exception:
            return int(default)

    def update_session_meta(
        self, *, session_id: str, updates: Mapping[str, Any]
    ) -> None:
        setter = getattr(self._store(), "update_session_metadata", None)
        if not callable(setter):
            return
        try:
            setter(session_id, dict(updates or {}))
        except Exception:
            return

    def record_memory_telemetry(
        self,
        *,
        session_id: str,
        outcome: str,
        history_len: int,
        archive_len: int,
        keep_len: int,
        elapsed_ms: float,
    ) -> None:
        store = self._store()
        getter = getattr(store, "get_session_metadata", None)
        setter = getattr(store, "update_session_metadata", None)
        if not callable(getter) or not callable(setter):
            return
        try:
            meta = getter(session_id)
        except Exception:
            return
        rows = []
        if isinstance(meta, Mapping):
            rows = list(meta.get("memory_telemetry") or [])
        rows.append(
            {
                "timestamp": datetime.now().isoformat(),
                "outcome": str(outcome or "").strip().lower(),
                "history_len": int(history_len),
                "archive_len": int(archive_len),
                "keep_len": int(keep_len),
                "elapsed_ms": float(elapsed_ms),
            }
        )
        if len(rows) > 200:
            rows = rows[-200:]
        try:
            setter(session_id, {"memory_telemetry": rows})
        except Exception:
            return

    def append_memory_audit(
        self,
        *,
        session_id: str,
        scope: str,
        mutation: str,
        reason: str,
        before: str,
        after: str,
    ) -> None:
        appender = getattr(self._store(), "append_memory_audit", None)
        if not callable(appender):
            return
        try:
            appender(
                session_id,
                scope=scope,
                mutation=mutation,
                reason=reason,
                before=before,
                after=after,
            )
        except Exception:
            return

    def sync_memory_layers(
        self,
        *,
        session_id: str,
        reason: str,
        turn_id: str = "",
    ) -> None:
        store = self._store()
        history = store.get_history(session_id)
        facts = store.get_facts(session_id)
        working_lines: List[str] = []
        for msg in history[-8:]:
            role = str(msg.get("role") or "").strip().lower()
            content = str(msg.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            working_lines.append(f"{role}: {content}")
        working_payload = "\n".join(working_lines).strip()
        long_term_lines = [
            f"{k}: {v}" for k, v in sorted(facts.items()) if str(k).strip()
        ]
        long_term_payload = "\n".join(long_term_lines).strip()
        self.set_store_text(
            "set_working_memory",
            session_id=session_id,
            text=working_payload,
            reason=reason,
            turn_id=turn_id,
        )
        self.set_store_text(
            "set_long_term_memory",
            session_id=session_id,
            text=long_term_payload,
            reason=reason,
            turn_id=turn_id,
        )

    def set_store_text(
        self,
        method_name: str,
        *,
        session_id: str,
        text: str,
        reason: str,
        turn_id: str = "",
    ) -> None:
        method = getattr(self._store(), method_name, None)
        if not callable(method):
            return
        try:
            method(
                session_id,
                text,
                reason=reason,
                turn_id=turn_id,
            )
        except Exception:
            return

    def get_store_text(self, method_name: str, *, session_id: str) -> str:
        method = getattr(self._store(), method_name, None)
        if not callable(method):
            return ""
        try:
            return str(method(session_id) or "")
        except Exception:
            return ""

    def record_session_event(
        self,
        *,
        session_id: str,
        direction: str,
        kind: str,
        payload: Mapping[str, Any],
        turn_id: str = "",
        event_id: str = "",
        idempotency_key: str = "",
    ) -> None:
        recorder = getattr(self._store(), "record_event", None)
        if not callable(recorder):
            return
        try:
            recorder(
                session_id,
                direction=str(direction or "").strip().lower() or "event",
                kind=str(kind or "").strip().lower() or "event",
                payload=dict(payload or {}),
                turn_id=str(turn_id or "").strip(),
                event_id=str(event_id or "").strip(),
                idempotency_key=str(idempotency_key or "").strip(),
            )
        except Exception:
            return

    def get_last_consolidated_cursor(self, *, session_id: str, history_len: int) -> int:
        default = 0
        getter = getattr(self._store(), "get_session_metadata", None)
        if not callable(getter):
            return default
        try:
            meta = getter(session_id)
        except Exception:
            return default
        if not isinstance(meta, Mapping):
            return default
        try:
            cursor = int(meta.get("last_consolidated", 0) or 0)
        except Exception:
            return default
        return max(0, min(cursor, max(0, int(history_len))))

    def set_last_consolidated_cursor(self, *, session_id: str, value: int) -> None:
        setter = getattr(self._store(), "update_session_metadata", None)
        if not callable(setter):
            return
        try:
            setter(session_id, {"last_consolidated": int(max(0, value))})
        except Exception:
            return

    def replace_session_history(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> None:
        store = self._store()
        store.clear_history(session_id)
        if not messages:
            return
        store.append_history(
            session_id,
            [dict(m) for m in messages],
            max_messages=self.history_persist_limit(),
        )

    async def request_memory_consolidation(
        self,
        *,
        transcript: str,
        current_memory: str,
    ) -> Dict[str, Any]:
        prompt = build_consolidation_prompt(transcript, current_memory)
        save_memory_tool = build_save_memory_tool_schema()
        consolidation_messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    "Consolidate the archived chat transcript above and return "
                    "the result via `save_memory` or strict JSON."
                ),
            },
        ]
        llm_callable = self._llm_callable()
        try:
            sig = inspect.signature(llm_callable)
            params = list(sig.parameters.values())
            accepts_on_token = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
            ) or (
                sum(
                    1
                    for p in params
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                )
                >= 4
            )
        except (TypeError, ValueError):
            accepts_on_token = True

        model_name = self._model()
        if accepts_on_token:
            llm_call = llm_callable(
                consolidation_messages,
                save_memory_tool,
                model_name,
                None,
            )
        else:
            llm_call = llm_callable(
                consolidation_messages,
                save_memory_tool,
                model_name,
            )
        timeout_s = self._llm_timeout()
        if timeout_s is not None:
            resp = await asyncio.wait_for(llm_call, timeout=timeout_s)
        else:
            resp = await llm_call
        for call in self._sanitize_calls(
            self._extract_calls(resp),
            allowed_tool_names=("save_memory",),
        ):
            if str(call.get("name") or "").strip() != "save_memory":
                continue
            args = self._normalize_args(call.get("arguments"))
            if isinstance(args, Mapping):
                return dict(args)
        content = self._strip_think(str(resp.get("content") or "").strip())
        parsed = try_parse_json_object(content)
        if parsed is None:
            return {
                "history_entry": fallback_history_entry(transcript),
                "memory_update": current_memory,
            }
        return parsed

    def should_skip_memory_consolidation_llm(self, *, transcript: str) -> bool:
        return len(str(transcript or "").strip()) < self._min_transcript_chars()


__all__ = [
    "MIN_CONSOLIDATION_TRANSCRIPT_CHARS",
    "REMEMBER_NOTE_RE",
    "SessionMemoryConsolidator",
    "build_consolidation_prompt",
    "build_save_memory_tool_schema",
    "fallback_history_entry",
    "format_consolidation_transcript",
    "format_memory_facts",
    "is_valid_memory_update",
    "normalize_history_entry",
    "strip_think_blocks",
    "try_parse_json_object",
]
