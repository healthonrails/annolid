"""Session store models, history windowing/sanitization, and turn persistence helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import inspect
from pathlib import Path
from threading import RLock
import time
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from annolid.utils.logger import logger

from .eval.telemetry import RunTraceStore


@dataclass(frozen=True)
class AgentToolRun:
    call_id: str
    name: str
    arguments: Dict[str, Any]
    result: str


@dataclass(frozen=True)
class AgentLoopResult:
    content: str
    messages: Sequence[Dict[str, Any]]
    iterations: int
    tool_runs: Sequence[AgentToolRun] = field(default_factory=tuple)
    media: Sequence[str] = field(default_factory=tuple)
    stopped_reason: str = "done"
    thinking: str = ""


@dataclass(frozen=True)
class AgentMemoryConfig:
    enabled: bool = True
    max_history_messages: int = 24
    memory_window: int = 50
    include_facts_in_system_prompt: bool = True


class InMemorySessionStore:
    """Thread-safe in-process memory store for chat history and facts."""

    def __init__(self) -> None:
        self._history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._facts: Dict[str, Dict[str, str]] = defaultdict(dict)
        self._metadata: Dict[str, Dict[str, Any]] = defaultdict(dict)
        self._lock = RLock()

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(m) for m in self._history.get(session_id, [])]

    def append_history(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_messages: int,
    ) -> None:
        with self._lock:
            self._history[session_id].extend([dict(m) for m in messages])
            self._history[session_id] = window_history_messages(
                self._history[session_id],
                max_messages=max_messages,
            )

    def clear_history(self, session_id: str) -> None:
        with self._lock:
            self._history.pop(session_id, None)

    def get_facts(self, session_id: str) -> Dict[str, str]:
        with self._lock:
            return dict(self._facts.get(session_id, {}))

    def set_fact(self, session_id: str, key: str, value: str) -> None:
        with self._lock:
            self._facts[session_id][str(key)] = str(value)

    def delete_fact(self, session_id: str, key: str) -> bool:
        with self._lock:
            facts = self._facts.get(session_id)
            if not facts or key not in facts:
                return False
            facts.pop(key, None)
            return True

    def clear_facts(self, session_id: str) -> None:
        with self._lock:
            self._facts.pop(session_id, None)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._history.pop(session_id, None)
            self._facts.pop(session_id, None)
            self._metadata.pop(session_id, None)

    def get_session_metadata(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._metadata.get(session_id, {}))

    def update_session_metadata(
        self, session_id: str, updates: Mapping[str, Any]
    ) -> None:
        with self._lock:
            meta = self._metadata[session_id]
            for raw_key, raw_value in dict(updates or {}).items():
                key = str(raw_key or "").strip()
                if not key:
                    continue
                meta[key] = raw_value


class SessionStoreProtocol(Protocol):
    def get_history(self, session_id: str) -> List[Dict[str, Any]]: ...
    def append_history(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_messages: int,
    ) -> None: ...
    def clear_history(self, session_id: str) -> None: ...
    def get_facts(self, session_id: str) -> Dict[str, str]: ...
    def set_fact(self, session_id: str, key: str, value: str) -> None: ...
    def delete_fact(self, session_id: str, key: str) -> bool: ...
    def clear_facts(self, session_id: str) -> None: ...
    def clear_session(self, session_id: str) -> None: ...
    def get_session_metadata(self, session_id: str) -> Dict[str, Any]: ...
    def update_session_metadata(
        self, session_id: str, updates: Mapping[str, Any]
    ) -> None: ...


def window_history_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_messages: int,
) -> List[Dict[str, Any]]:
    """Return a defensive list of history messages capped to the latest ``max_messages``."""
    max_keep = max(1, int(max_messages))
    copied = [dict(m) for m in messages if isinstance(m, Mapping)]
    if len(copied) > max_keep:
        return copied[-max_keep:]
    return copied


def sanitize_history_messages(
    messages: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Copy and normalize history entries, dropping malformed non-mapping records."""
    sanitized: List[Dict[str, Any]] = []
    for raw in messages or ():
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        role = str(item.get("role") or "").strip().lower()
        if not role:
            continue
        item["role"] = role
        if "content" not in item:
            item["content"] = ""
        sanitized.append(item)
    return sanitized


def extract_tools_used(tool_runs: Sequence[AgentToolRun]) -> List[str]:
    """Return deduplicated tool names in invocation order."""
    if not tool_runs:
        return []
    ordered: List[str] = []
    seen: set[str] = set()
    for run in tool_runs:
        name = str(run.name or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def persist_early_user_turn(
    memory_store: SessionStoreProtocol,
    *,
    session_id: str,
    user_message_text: str,
    max_messages: int,
    sync_memory_layers: Callable[..., None],
    turn_id: str,
    logger_obj: Any = logger,
) -> bool:
    """Persist the user message before model execution so interrupted turns survive."""
    if not str(user_message_text or "").strip():
        return False
    try:
        memory_store.append_history(
            session_id,
            [{"role": "user", "content": user_message_text}],
            max_messages=max_messages,
        )
        sync_memory_layers(
            session_id=session_id,
            reason="append_user_early",
            turn_id=turn_id,
        )
        return True
    except Exception as exc:
        logger_obj.warning(
            "annolid-bot early user persistence failed session=%s turn=%s err=%s",
            session_id,
            turn_id,
            exc,
        )
        return False


def rollback_early_user_turn(
    memory_store: SessionStoreProtocol,
    *,
    session_id: str,
    user_message_text: str,
    final_text: str,
    tool_runs: Sequence[AgentToolRun],
    max_messages: int,
    sync_memory_layers: Callable[..., None],
    turn_id: str,
    logger_obj: Any = logger,
) -> bool:
    """Roll back an early-persisted user message if the turn ended empty with no tools."""
    if str(final_text or "").strip() or tool_runs:
        return False
    try:
        history_rows = list(memory_store.get_history(session_id))
        if not history_rows:
            return False
        last = dict(history_rows[-1] or {})
        if str(last.get("role") or "") != "user":
            return False
        if str(last.get("content") or "") != user_message_text:
            return False
        remaining = [dict(row) for row in history_rows[:-1]]
        memory_store.clear_history(session_id)
        if remaining:
            memory_store.append_history(
                session_id,
                remaining,
                max_messages=max_messages,
            )
        sync_memory_layers(
            session_id=session_id,
            reason="rollback_user_early_empty",
            turn_id=turn_id,
        )
        return True
    except Exception as exc:
        logger_obj.warning(
            "annolid-bot early user rollback failed session=%s turn=%s err=%s",
            session_id,
            turn_id,
            exc,
        )
        return False


def persist_completed_turn_history(
    memory_store: SessionStoreProtocol,
    *,
    session_id: str,
    user_message_text: str,
    final_content: str,
    tool_runs: Sequence[AgentToolRun],
    user_persisted_early: bool,
    max_messages: int,
    sync_memory_layers: Callable[..., None],
    turn_id: str,
    thinking: str = "",
    media_items: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Append the completed assistant (and if needed, user) messages to history."""
    tools_used = extract_tools_used(tool_runs)
    turn_messages: List[Dict[str, Any]] = []
    if not user_persisted_early:
        turn_messages.append({"role": "user", "content": user_message_text})
    assistant_entry: Dict[str, Any] = {
        "role": "assistant",
        "content": str(final_content),
        "tools_used": tools_used,
    }
    clean_thinking = str(thinking or "").strip()
    if clean_thinking:
        assistant_entry["thinking"] = clean_thinking
    normalized_media = [
        dict(item) for item in (media_items or ()) if isinstance(item, Mapping)
    ]
    if normalized_media:
        assistant_entry["media"] = normalized_media
    turn_messages.append(assistant_entry)
    memory_store.append_history(
        session_id,
        turn_messages,
        max_messages=max_messages,
    )
    sync_memory_layers(
        session_id=session_id,
        reason="append_turn_history",
        turn_id=turn_id,
    )


def resolve_system_prompt_content(
    *,
    context_builder: Any,
    system_prompt: Optional[str],
    user_message_text: str,
    skill_names: Optional[List[str]],
    channel: Optional[str],
    chat_id: Optional[str],
) -> str:
    """Compose explicit system prompt with workspace context builder without duplicating sections."""
    base_prompt = str(system_prompt or "").strip()
    if context_builder is None:
        return base_prompt

    exclude_sections: List[str] = []
    exclude_bootstrap_files: List[str] = []
    omit_identity = False
    if base_prompt:
        base_lower = base_prompt.lower()
        # Avoid injecting duplicate identity/time, workspace instructions,
        # MEMORY.md, or skills index when the caller already built them.
        if (
            "you are annolid bot" in base_lower
            and "source of truth for relative time" in base_lower
        ):
            omit_identity = True
        if "## agents.md" in base_lower:
            exclude_sections.append("bootstrap")
        elif "# workspace instructions" in base_lower:
            # GUI compact prompt embeds AGENTS.md only; retain SOUL/USER/TOOLS/IDENTITY.
            exclude_bootstrap_files.append("AGENTS.md")
        if "# long-term memory" in base_lower or "\n# memory\n" in base_lower:
            exclude_sections.append("memory")
        if (
            "available skills exist in workspace" in base_lower
            or "\n# skills\n" in base_lower
        ):
            exclude_sections.append("skills_summary")

    build_fn = context_builder.build_system_prompt
    build_kwargs: Dict[str, Any] = {
        "skill_names": skill_names,
        "task_hint": user_message_text,
    }
    try:
        sig = inspect.signature(build_fn)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if exclude_sections and ("exclude_sections" in params or has_var_kw):
            build_kwargs["exclude_sections"] = exclude_sections
        if exclude_bootstrap_files and (
            "exclude_bootstrap_files" in params or has_var_kw
        ):
            build_kwargs["exclude_bootstrap_files"] = exclude_bootstrap_files
        elif exclude_bootstrap_files and ("exclude_sections" in params or has_var_kw):
            build_kwargs["exclude_sections"] = [*exclude_sections, "bootstrap"]
        if omit_identity and ("omit_identity" in params or has_var_kw):
            build_kwargs["omit_identity"] = True
    except (TypeError, ValueError):
        pass

    contextual = build_fn(**build_kwargs)
    if channel and chat_id:
        contextual += (
            "\n\n## Current Session\n"
            f"Channel: {context_builder.redact_session_value(channel)}\n"
            f"Chat ID: {context_builder.redact_session_value(chat_id)}"
        )
    contextual = str(contextual or "").strip()
    if base_prompt and contextual:
        return f"{base_prompt}\n\n---\n\n{contextual}"
    return base_prompt or contextual


async def build_initial_messages(
    *,
    user_message_text: str,
    session_id: str,
    system_prompt: Optional[str],
    memory_enabled: bool,
    channel: Optional[str],
    chat_id: Optional[str],
    media: Optional[List[str]],
    skill_names: Optional[List[str]],
    history: Optional[Sequence[Mapping[str, Any]]],
    turn_seq: int,
    memory_store: SessionStoreProtocol,
    memory_config: AgentMemoryConfig,
    context_builder: Any,
    persist_long_term_note: Callable[[str], None],
    should_consolidate_memory: Callable[..., bool],
    consolidate_memory: Callable[..., Awaitable[List[Dict[str, Any]]]],
    set_next_consolidation_turn: Callable[..., None],
    record_memory_telemetry: Callable[..., None],
    sync_memory_layers: Callable[..., None],
    resolve_system_prompt: Callable[..., str],
    format_memory_facts_fn: Callable[[Mapping[str, str]], str],
    get_store_text: Callable[..., str],
) -> List[Dict[str, Any]]:
    """Assemble initial system, memory, history, and user messages for a turn."""
    messages: List[Dict[str, Any]] = []
    memory_history: List[Dict[str, Any]] = []
    memory_facts: Dict[str, str] = {}
    if memory_enabled:
        persist_long_term_note(user_message_text)
        memory_history = memory_store.get_history(session_id)
        memory_facts = memory_store.get_facts(session_id)
        if should_consolidate_memory(
            session_id=session_id,
            history_len=len(memory_history),
            turn_seq=turn_seq,
        ):
            memory_history = await consolidate_memory(
                session_id=session_id,
                history=memory_history,
            )
            set_next_consolidation_turn(
                session_id=session_id,
                turn_seq=turn_seq,
            )
        else:
            record_memory_telemetry(
                session_id=session_id,
                outcome="not_due",
                history_len=len(memory_history),
                archive_len=0,
                keep_len=len(memory_history),
                elapsed_ms=0.0,
            )
        sync_memory_layers(
            session_id=session_id,
            reason="pre_prompt_build",
        )

    resolved_system_prompt = resolve_system_prompt(
        system_prompt=system_prompt,
        user_message_text=user_message_text,
        skill_names=skill_names,
        channel=channel,
        chat_id=chat_id,
    )
    if resolved_system_prompt:
        messages.append({"role": "system", "content": resolved_system_prompt})
    if memory_enabled and memory_facts and memory_config.include_facts_in_system_prompt:
        messages.append(
            {
                "role": "system",
                "content": format_memory_facts_fn(memory_facts),
            }
        )
    working_memory = get_store_text(
        "get_working_memory",
        session_id=session_id,
    )
    if memory_enabled and working_memory.strip():
        messages.append(
            {
                "role": "system",
                "content": "Working memory summary (latest turns):\n"
                + working_memory.strip(),
            }
        )
    if memory_enabled and memory_history:
        messages.extend(memory_history)
    if history:
        messages.extend([dict(m) for m in history])
    if context_builder is not None and media:
        user_payload = context_builder.build_user_content(user_message_text, media)
        messages.append({"role": "user", "content": user_payload})
    else:
        messages.append({"role": "user", "content": user_message_text})
    return messages


def compute_turn_profile_summary(
    *,
    total_ms: float,
    mcp_connect_ms: float,
    message_build_ms: float,
    llm_total_ms: float,
    tool_exec_total_ms: float,
) -> Tuple[str, float, float]:
    """Compute `(bottleneck_name, bottleneck_ms, other_ms)` for a completed turn."""
    known_ms = mcp_connect_ms + message_build_ms + llm_total_ms + tool_exec_total_ms
    other_ms = max(0.0, total_ms - known_ms)
    buckets = {
        "llm": llm_total_ms,
        "tool_exec": tool_exec_total_ms,
        "mcp_connect": mcp_connect_ms,
        "message_build": message_build_ms,
        "other": other_ms,
    }
    bottleneck_name, bottleneck_ms = max(buckets.items(), key=lambda item: item[1])
    return bottleneck_name, bottleneck_ms, other_ms


def build_turn_snapshot_payload(
    *,
    session_id: str,
    turn_id: str,
    provider: Optional[str],
    model: str,
    result: Optional[AgentLoopResult],
    total_ms: float,
    mcp_connect_ms: float,
    message_build_ms: float,
    llm_total_ms: float,
    tool_exec_total_ms: float,
    tool_call_count: int,
    empty_final_repair_passes: int,
    bottleneck_name: str,
    bottleneck_ms: float,
    other_ms: float,
    context_compaction_runs: int,
    context_messages_trimmed: int,
    context_compaction_skipped_active_tasks: int = 0,
) -> Dict[str, Any]:
    """Build structured telemetry snapshot payload for a finished agent turn."""
    tool_runs = list(result.tool_runs) if result is not None else []
    tool_names = sorted(
        {
            str(run.name).strip()
            for run in tool_runs
            if str(getattr(run, "name", "")).strip()
        }
    )
    content_preview = ""
    if result is not None:
        content_preview = str(result.content or "").strip().replace("\n", " ")
        if len(content_preview) > 280:
            content_preview = content_preview[:280].rstrip() + "..."
    usage_by_tool: Dict[str, int] = {}
    for run in tool_runs:
        name = str(getattr(run, "name", "")).strip()
        if not name:
            continue
        usage_by_tool[name] = usage_by_tool.get(name, 0) + 1
    return {
        "session_id": str(session_id or ""),
        "turn_id": str(turn_id or ""),
        "provider": str(provider or ""),
        "model": str(model or ""),
        "stopped_reason": (
            str(result.stopped_reason or "") if result is not None else "aborted"
        ),
        "iterations": int(result.iterations if result is not None else 0),
        "tool_call_count": int(max(0, int(tool_call_count))),
        "tool_run_count": len(tool_runs),
        "tools_invoked": tool_names,
        "tool_usage_counts": usage_by_tool,
        "durations_ms": {
            "total": float(total_ms),
            "mcp_connect": float(mcp_connect_ms),
            "message_build": float(message_build_ms),
            "llm_total": float(llm_total_ms),
            "tool_exec_total": float(tool_exec_total_ms),
            "other": float(other_ms),
            "bottleneck": {
                "name": str(bottleneck_name or ""),
                "duration_ms": float(bottleneck_ms),
            },
        },
        "empty_final_repair_passes": int(max(0, int(empty_final_repair_passes))),
        "context_compaction": {
            "runs": int(max(0, int(context_compaction_runs))),
            "messages_trimmed": int(max(0, int(context_messages_trimmed))),
            "skipped_active_tasks": int(
                max(0, int(context_compaction_skipped_active_tasks))
            ),
        },
        "final_content_preview": content_preview,
    }


def record_turn_snapshot(
    memory_store: Any,
    *,
    session_id: str,
    payload: Mapping[str, Any],
    limit: int = 200,
    logger_obj: Any = logger,
) -> None:
    """Persist a turn snapshot payload when supported by ``memory_store``."""
    recorder = getattr(memory_store, "record_turn_snapshot", None)
    if not callable(recorder):
        return
    try:
        recorder(session_id, payload=dict(payload), limit=limit)
    except Exception as exc:
        logger_obj.warning(
            "annolid-bot turn snapshot record failed session=%s err=%s",
            session_id,
            exc,
        )


def capture_shadow_routing(
    *,
    shadow_mode_enabled: bool,
    workspace: Optional[str],
    shadow_routing_policy: str,
    session_id: str,
    primary: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    iteration: int,
    logger_obj: Any = logger,
) -> None:
    """Record shadow tool-routing telemetry when shadow mode is enabled."""
    if not shadow_mode_enabled or not workspace:
        return
    try:
        store = RunTraceStore(Path(workspace))
        primary_names = [
            str((row.get("function") or {}).get("name") or "")
            for row in primary
            if isinstance(row, Mapping)
        ]
        candidate_names = [
            str((row.get("function") or {}).get("name") or "")
            for row in candidate
            if isinstance(row, Mapping)
        ]
        store.capture_shadow_routing(
            session_id=session_id,
            primary_tools=primary_names,
            candidate_tools=candidate_names,
            policy_name=shadow_routing_policy,
            metadata={"iteration": int(iteration)},
        )
    except Exception as exc:
        logger_obj.debug(
            "annolid-bot shadow routing capture skipped session=%s err=%s",
            session_id,
            exc,
        )


def capture_anonymized_run_trace(
    *,
    workspace: Optional[str],
    session_id: str,
    channel: Optional[str],
    chat_id: Optional[str],
    user_message_text: str,
    result: AgentLoopResult,
    turn_id: str,
    logger_obj: Any = logger,
) -> None:
    """Capture an anonymized run trace for evaluation telemetry when workspace is set."""
    if not workspace:
        return
    try:
        store = RunTraceStore(Path(workspace))
        store.capture_run(
            session_id=session_id,
            channel=channel,
            chat_id=chat_id,
            user_message=user_message_text,
            assistant_response=str(result.content or ""),
            tool_names=[run.name for run in result.tool_runs],
            metadata={
                "turn_id": str(turn_id or ""),
                "iterations": int(result.iterations),
                "stopped_reason": str(result.stopped_reason or ""),
            },
        )
    except Exception as exc:
        logger_obj.debug(
            "annolid-bot anonymized run trace capture skipped session=%s err=%s",
            session_id,
            exc,
        )


def record_meta_learning_turn(
    *,
    meta_learner: Any,
    session_id: str,
    user_message_text: str,
    result: AgentLoopResult,
    tool_runs: Sequence[AgentToolRun],
    empty_final_repair_used: bool,
    llm_total_ms: float,
    run_started: float,
    logger_obj: Any = logger,
) -> None:
    """Record turn outcome in meta-learner and log any newly evolved skills."""
    if meta_learner is None:
        return
    try:
        meta = meta_learner.record_turn(
            session_id=session_id,
            user_text=user_message_text,
            assistant_text=str(result.content or ""),
            tool_runs=tool_runs,
            stopped_reason=result.stopped_reason,
            empty_repair_used=empty_final_repair_used,
            llm_total_ms=llm_total_ms,
            total_ms=(time.perf_counter() - run_started) * 1000.0,
        )
    except Exception as exc:
        logger_obj.warning(
            "annolid-bot meta-learning record failed session=%s err=%s",
            session_id,
            exc,
        )
        return
    evolved = meta.get("evolved_skills", []) if isinstance(meta, Mapping) else []
    if evolved:
        logger_obj.info(
            "annolid-bot meta-learning evolved_skills session=%s count=%d skills=%s",
            session_id,
            len(evolved),
            ",".join(str(s) for s in evolved),
        )


def finalize_turn_outputs(
    *,
    memory_store: SessionStoreProtocol,
    session_id: str,
    channel: Optional[str],
    chat_id: Optional[str],
    user_message_text: str,
    turn_id: str,
    raw_final_content: str,
    final_content: str,
    messages: List[Dict[str, Any]],
    iterations: int,
    tool_runs: Sequence[AgentToolRun],
    messages_media: Sequence[str],
    stopped_reason: str,
    memory_enabled: bool,
    user_persisted_early: bool,
    persist_on_empty_content: bool,
    max_history_persist: int,
    sync_memory_layers: Callable[..., None],
    record_session_event: Callable[..., None],
    notify_swarm_visualizer_final: Callable[..., None],
    capture_run_trace: Callable[..., None],
    record_meta_learning: Callable[..., None],
    empty_final_repair_used: bool,
    llm_total_ms: float,
    run_started: float,
    thinking: str = "",
    logger_obj: Any = logger,
) -> AgentLoopResult:
    """Persist history/events, notify swarm visualizer, capture traces, and build result."""
    clean_thinking = str(thinking or "").strip()
    if memory_enabled and (persist_on_empty_content or str(final_content).strip()):
        persist_completed_turn_history(
            memory_store,
            session_id=session_id,
            user_message_text=user_message_text,
            final_content=final_content,
            tool_runs=tool_runs,
            user_persisted_early=user_persisted_early,
            max_messages=max_history_persist,
            sync_memory_layers=sync_memory_layers,
            turn_id=turn_id,
            thinking=clean_thinking,
        )
    record_session_event(
        session_id=session_id,
        direction="outbound",
        kind="assistant",
        turn_id=turn_id,
        payload={"text": str(final_content or "")},
    )
    if memory_enabled and user_persisted_early:
        rollback_early_user_turn(
            memory_store,
            session_id=session_id,
            user_message_text=user_message_text,
            final_text=str(final_content or ""),
            tool_runs=tool_runs,
            max_messages=max_history_persist,
            sync_memory_layers=sync_memory_layers,
            turn_id=turn_id,
            logger_obj=logger_obj,
        )
    notify_swarm_visualizer_final(
        session_id=session_id,
        raw_content=raw_final_content,
        final_content=final_content,
    )
    result = AgentLoopResult(
        content=final_content,
        messages=messages,
        iterations=iterations,
        tool_runs=tuple(tool_runs),
        media=tuple(messages_media),
        stopped_reason=stopped_reason,
        thinking=clean_thinking,
    )
    capture_run_trace(
        session_id=session_id,
        channel=channel,
        chat_id=chat_id,
        user_message_text=user_message_text,
        result=result,
        turn_id=turn_id,
    )
    record_meta_learning(
        session_id=session_id,
        user_message_text=user_message_text,
        result=result,
        tool_runs=tool_runs,
        empty_final_repair_used=empty_final_repair_used,
        llm_total_ms=llm_total_ms,
        run_started=run_started,
    )
    return result


def emit_turn_profile_and_snapshot(
    *,
    session_id: str,
    model: str,
    turn_id: str,
    result: Optional[AgentLoopResult],
    run_started: float,
    mcp_connect_ms: float,
    message_build_ms: float,
    llm_total_ms: float,
    tool_exec_total_ms: float,
    tool_call_count: int,
    empty_final_repair_passes: int,
    context_compaction_runs: int,
    context_messages_trimmed: int,
    context_compaction_skipped_active_tasks: int,
    record_snapshot_cb: Callable[..., None],
    logger_obj: Any = logger,
) -> None:
    """Log per-turn profiling summaries and record the turn telemetry snapshot."""
    total_ms = (time.perf_counter() - run_started) * 1000.0
    bottleneck_name, bottleneck_ms, other_ms = compute_turn_profile_summary(
        total_ms=total_ms,
        mcp_connect_ms=mcp_connect_ms,
        message_build_ms=message_build_ms,
        llm_total_ms=llm_total_ms,
        tool_exec_total_ms=tool_exec_total_ms,
    )
    logger_obj.info(
        "annolid-bot profile summary session=%s model=%s total_ms=%.1f mcp_connect_ms=%.1f message_build_ms=%.1f llm_total_ms=%.1f tool_exec_total_ms=%.1f tool_calls=%d empty_repair_passes=%d",
        session_id,
        model,
        total_ms,
        mcp_connect_ms,
        message_build_ms,
        llm_total_ms,
        tool_exec_total_ms,
        tool_call_count,
        empty_final_repair_passes,
    )
    logger_obj.info(
        "annolid-bot profile bottleneck session=%s model=%s bottleneck=%s bottleneck_ms=%.1f other_ms=%.1f",
        session_id,
        model,
        bottleneck_name,
        bottleneck_ms,
        other_ms,
    )
    record_snapshot_cb(
        session_id=session_id,
        turn_id=turn_id,
        result=result,
        total_ms=total_ms,
        mcp_connect_ms=mcp_connect_ms,
        message_build_ms=message_build_ms,
        llm_total_ms=llm_total_ms,
        tool_exec_total_ms=tool_exec_total_ms,
        tool_call_count=tool_call_count,
        empty_final_repair_passes=empty_final_repair_passes,
        bottleneck_name=bottleneck_name,
        bottleneck_ms=bottleneck_ms,
        other_ms=other_ms,
        context_compaction_runs=context_compaction_runs,
        context_messages_trimmed=context_messages_trimmed,
        context_compaction_skipped_active_tasks=context_compaction_skipped_active_tasks,
    )


__all__ = [
    "AgentLoopResult",
    "AgentMemoryConfig",
    "AgentToolRun",
    "InMemorySessionStore",
    "SessionStoreProtocol",
    "build_initial_messages",
    "build_turn_snapshot_payload",
    "capture_anonymized_run_trace",
    "capture_shadow_routing",
    "compute_turn_profile_summary",
    "emit_turn_profile_and_snapshot",
    "extract_tools_used",
    "finalize_turn_outputs",
    "persist_completed_turn_history",
    "persist_early_user_turn",
    "record_meta_learning_turn",
    "record_turn_snapshot",
    "resolve_system_prompt_content",
    "rollback_early_user_turn",
    "sanitize_history_messages",
    "window_history_messages",
]
