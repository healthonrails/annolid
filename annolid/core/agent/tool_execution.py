"""Tool execution context, dispatch/validation/retry helpers, and output compaction."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import inspect
import json
import os
from pathlib import Path
import re
import time
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.utils.logger import logger

from .observability import emit_governance_event
from .session_store import AgentToolRun
from .stream_progress import (
    StreamTokenProgressTracker,
    ThinkTagStreamParser,
    apply_reasoning_content,
    extract_think_tags,
    strip_think_tags,
)
from .tool_call_utils import (
    extract_tool_calls_from_response,
    normalize_tool_arguments,
    sanitize_tool_call_id,
    sanitize_tool_call_id_segment,
    sanitize_tool_call_requests,
    sanitize_tool_name,
    strip_tool_call_markup,
)
from .tool_selector import (
    ToolSchemaIndex,
    build_tool_tokens,
    compile_tool_index,
    score_tool_schema,
    select_default_tool_definitions,
    select_relevant_tool_definitions,
    tokenize_text,
    tool_signature,
)
from .tools.common import reset_turn_tool_context, set_turn_tool_context
from .tools.policy import (
    CONCURRENCY_SAFE_READ_ONLY_TOOLS,
    HIGH_RISK_INTENT_MARKERS,
    HIGH_RISK_TOOL_AUTOMATION,
    HIGH_RISK_TOOL_MESSAGING,
    HIGH_RISK_TOOL_RUNTIME_AUTOMATION,
    HIGH_RISK_TOOL_RUNTIME_EXEC,
    canonicalize_tool_name,
    classify_destructive_tool_call,
)
from .web_prompt_utils import derive_web_lookup_prompt_from_messages

_SNAPSHOT_TOOL_NAMES = frozenset(
    {"check_stream_source", "gui_check_stream_source", "camera_snapshot"}
)
_COMPACTABLE_STRING_KEYS = (
    "text",
    "output",
    "stdout",
    "stderr",
    "content",
    "message",
    "stdout_tail",
    "reply",
    "last_response",
    "result",
)
_COMPACTABLE_LIST_KEYS = (
    "results",
    "items",
    "entries",
    "lines",
    "matches",
    "files",
)


@dataclass(frozen=True)
class ToolExecutionContext:
    """Thread- and async-task-isolated context for active agent tool execution."""

    session_id: str = "default"
    workspace: Optional[str] = None
    channel: str = "cli"
    chat_id: str = "direct"
    turn_id: str = ""
    parent_id: str = ""
    iteration: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def with_iteration(self, iteration: int) -> "ToolExecutionContext":
        """Return a copy of this context bound to ``iteration``."""
        return ToolExecutionContext(
            session_id=self.session_id,
            workspace=self.workspace,
            channel=self.channel,
            chat_id=self.chat_id,
            turn_id=self.turn_id,
            parent_id=self.parent_id,
            iteration=int(iteration),
            metadata=self.metadata,
        )


_TOOL_EXECUTION_CONTEXT: ContextVar[Optional[ToolExecutionContext]] = ContextVar(
    "annolid_tool_execution_context",
    default=None,
)


def get_tool_execution_context() -> Optional[ToolExecutionContext]:
    """Return the active ``ToolExecutionContext`` for the current task/thread."""
    return _TOOL_EXECUTION_CONTEXT.get()


def set_tool_execution_context(
    context: ToolExecutionContext,
) -> Token[Optional[ToolExecutionContext]]:
    """Bind ``context`` in the current ``ContextVar`` scope and return its reset token."""
    return _TOOL_EXECUTION_CONTEXT.set(context)


def reset_tool_execution_context(
    token: Token[Optional[ToolExecutionContext]],
) -> None:
    """Restore the previous ``ToolExecutionContext`` using ``token``."""
    _TOOL_EXECUTION_CONTEXT.reset(token)


@contextmanager
def tool_execution_context(
    context: ToolExecutionContext,
) -> Iterator[ToolExecutionContext]:
    """Scope ``ToolExecutionContext``, turn tool context, and violation counts safely."""
    from collections import OrderedDict

    from .tools.function_registry import _TURN_VIOLATION_COUNTS

    ctx_token = set_tool_execution_context(context)
    turn_token = set_turn_tool_context(context.channel, context.chat_id)
    viol_token = _TURN_VIOLATION_COUNTS.set(OrderedDict())
    try:
        yield context
    finally:
        _TURN_VIOLATION_COUNTS.reset(viol_token)
        reset_turn_tool_context(turn_token)
        reset_tool_execution_context(ctx_token)


_POLLING_EXEMPT_TOOL_NAMES = frozenset(
    {
        "coding_session_poll",
        "coding_session_list",
        "gui_get_realtime_status",
        "list_tasks",
        "get_task_result",
    }
)


def _is_polling_tool_cycle(tool_calls: Sequence[Mapping[str, Any]]) -> bool:
    """Return True when every call in a cycle is a legitimate polling status check."""
    if not tool_calls:
        return False
    for call in tool_calls:
        name = canonicalize_tool_name(str(call.get("name") or ""))
        if name in _POLLING_EXEMPT_TOOL_NAMES:
            continue
        args = call.get("arguments")
        action = (
            str(args.get("action") or "").strip().lower()
            if isinstance(args, Mapping)
            else ""
        )
        if name in {"exec_process", "annolid_job_process"} and action in {
            "poll",
            "status",
            "log",
            "list",
        }:
            continue
        if name == "delegate_to_agent" and action in {
            "poll",
            "list_sessions",
            "list_agents",
        }:
            continue
        if name == "sim2real_workflow" and action in {"job_status", "list_jobs"}:
            continue
        if name == "google_colab" and action in {"status", "logs", "list_jobs"}:
            continue
        return False
    return True


def _is_cancel_requested(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    is_set = getattr(cancel_event, "is_set", None)
    if callable(is_set):
        try:
            return bool(is_set())
        except Exception:
            return False
    return bool(cancel_event)


async def _emit_structured_event(
    on_event: Optional[Callable[[Dict[str, Any]], Any]],
    payload: Dict[str, Any],
    *,
    logger_obj: Any = logger,
) -> None:
    if on_event is None:
        return
    try:
        outcome = on_event(payload)
        if inspect.isawaitable(outcome):
            await outcome
    except Exception as exc:
        logger_obj.debug("on_event callback failed: %s", exc)


def format_tool_hint(tool_calls: Sequence[Mapping[str, Any]]) -> str:
    """Build a compact progress hint describing one or more tool calls."""

    def _format_call(call: Mapping[str, Any]) -> str:
        name = str(call.get("name") or "").strip() or "tool"
        args = call.get("arguments")
        first_value: Any = None
        if isinstance(args, Mapping) and args:
            try:
                first_value = next(iter(args.values()))
            except StopIteration:
                first_value = None
        if isinstance(first_value, str):
            preview = first_value[:40]
            if len(first_value) > 40:
                preview = f"{preview}..."
            return f'{name}("{preview}")'
        return name

    return ", ".join(_format_call(call) for call in tool_calls if call)


def format_openai_tool_call(call: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert an internal normalized tool call dict into OpenAI assistant format."""
    args = call.get("arguments")
    if isinstance(args, str):
        args_json = args
    else:
        args_json = json.dumps(args or {}, ensure_ascii=False)
    return {
        "id": str(call.get("id") or ""),
        "type": "function",
        "function": {
            "name": str(call.get("name") or ""),
            "arguments": args_json,
        },
    }


def build_tool_cycle_signature(
    tool_calls: Sequence[Mapping[str, Any]],
) -> Tuple[str, ...]:
    """Create a deterministic signature for detecting repeated identical tool cycles."""
    return tuple(
        f"{canonicalize_tool_name(str(call.get('name', '')))}:{json.dumps(call.get('arguments', {}), ensure_ascii=False, sort_keys=True)}"
        for call in tool_calls
    )


def build_unknown_tool_recovery_message(
    *,
    raw_extracted_calls: Sequence[Mapping[str, Any]],
    tool_definitions: Sequence[Mapping[str, Any]],
    registered_tool_names: Sequence[str],
) -> Optional[Dict[str, str]]:
    """Build a one-shot system correction message for hallucinated tool names."""
    unknown_valid_names = [
        clean
        for clean in (sanitize_tool_name(c.get("name")) for c in raw_extracted_calls)
        if clean
    ]
    if not unknown_valid_names or not registered_tool_names:
        return None
    available_names = [
        str((t.get("function") or {}).get("name") or "")
        for t in tool_definitions
        if isinstance(t, Mapping)
    ]
    available_names = [n for n in available_names if n] or list(
        registered_tool_names[:20]
    )
    return {
        "role": "system",
        "content": (
            f"Unavailable tool call(s) ignored: {', '.join(unknown_valid_names)}. "
            f"Use ONLY available tools ({', '.join(available_names)}) "
            "or answer directly without tools."
        ),
    }


def build_max_iterations_fallback_message(
    *,
    iteration: int,
    tool_runs: Sequence[AgentToolRun],
) -> str:
    """Format a user-facing summary when the agent loop hits ``max_iterations``."""
    if tool_runs:
        tool_names = ", ".join([r.name for r in tool_runs])
        return (
            f"Execution stopped after reaching the maximum number of iterations ({iteration}). "
            f"The following tools were used during this process: [{tool_names}]. "
            "Please refine your request or provide further guidance."
        )
    return "Reached max iterations before producing a final response."


def has_explicit_high_risk_intent(
    user_message: str,
    *,
    inbound_metadata: Optional[Mapping[str, Any]] = None,
    markers: Sequence[str] = tuple(sorted(HIGH_RISK_INTENT_MARKERS)),
) -> bool:
    """Return True if the user message or metadata explicitly authorizes high-risk tools."""
    text = str(user_message or "").strip().lower()
    if any(marker in text for marker in markers):
        return True
    if re.search(
        r"\b(i|we)\s+(explicitly\s+)?(allow|approve|authorize|consent)\b.*\b(high[\s_-]?risk|dangerous)\b",
        text,
    ):
        return True
    meta = dict(inbound_metadata or {})
    if bool(meta.get("high_risk_intent")):
        return True
    for key in ("allow", "allow_patterns", "intent_markers"):
        raw = meta.get(key)
        if isinstance(raw, (list, tuple, set)):
            joined = " ".join(str(v) for v in raw)
        else:
            joined = str(raw or "")
        lowered = joined.lower()
        if any(marker in lowered for marker in markers):
            return True
    return False


def evaluate_high_risk_block_reason(
    *,
    tool_name: str,
    executed_tools: set[str],
    explicit_high_risk_intent: bool,
    strict_runtime_tool_guard: bool,
    runtime_exec_tools: Sequence[str] | frozenset[str] = HIGH_RISK_TOOL_RUNTIME_EXEC,
    messaging_tools: Sequence[str] | frozenset[str] = HIGH_RISK_TOOL_MESSAGING,
    automation_tools: Sequence[str] | frozenset[str] = HIGH_RISK_TOOL_AUTOMATION,
    runtime_automation_tools: Sequence[str]
    | frozenset[str] = HIGH_RISK_TOOL_RUNTIME_AUTOMATION,
) -> str:
    """Evaluate multi-tool safety guardrails and return a block reason or empty string."""
    if not strict_runtime_tool_guard or explicit_high_risk_intent:
        return ""
    candidate = set(executed_tools)
    candidate.add(str(tool_name or "").strip())
    has_exec = bool(candidate.intersection(runtime_exec_tools))
    has_messaging = bool(candidate.intersection(messaging_tools))
    has_automation = bool(candidate.intersection(automation_tools))
    has_runtime_automation = bool(candidate.intersection(runtime_automation_tools))
    if has_exec and (has_messaging or has_automation):
        return (
            "Blocked by safety policy: runtime execution cannot be combined with "
            "messaging/automation tools without explicit high-risk intent."
        )
    if "read_file" in candidate and has_messaging and has_runtime_automation:
        return (
            "Blocked by safety policy: read_file + messaging + runtime automation "
            "requires explicit high-risk intent."
        )
    return ""


def _resolve_effective_tool_timeout_seconds(
    *,
    canonical_name: str,
    args: Mapping[str, Any],
    base_timeout: Optional[float],
) -> Optional[float]:
    """Honor explicit bounded wait timeouts on delegation/swarm tools without undercutting outer guard."""
    if base_timeout is None:
        return None
    effective = float(base_timeout)
    if canonical_name == "delegate_to_agent":
        action = str(args.get("action") or "run").strip().lower()
        if action == "run_batch" or bool(args.get("wait", False)):
            try:
                requested = float(args.get("timeout_s") or 300.0)
            except (TypeError, ValueError):
                requested = 300.0
            requested = max(5.0, min(1800.0, requested))
            effective = max(effective, requested + 15.0)
    elif canonical_name == "get_task_result":
        try:
            wait_s = float(args.get("wait_seconds") or 0.0)
        except (TypeError, ValueError):
            wait_s = 0.0
        if wait_s > 0.0:
            effective = max(effective, min(120.0, wait_s) + 10.0)
    elif canonical_name == "run_swarm":
        effective = max(effective, 300.0)
    return effective


async def run_single_tool_call(
    *,
    tools: Any,
    session_id: str,
    model: str,
    iteration: int,
    name: str,
    canonical_name: str,
    args: Dict[str, Any],
    executed_tools: set[str],
    explicit_high_risk_intent: bool,
    tool_permission_context: Optional[Any],
    high_risk_block_reason_fn: Callable[..., str],
    tool_approval_callback: Optional[Callable[[str, Dict[str, Any], str], Any]],
    tool_timeout_seconds: Optional[float],
    on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
    cancel_event: Optional[Any] = None,
    logger_obj: Any = logger,
) -> Tuple[str, float, bool]:
    """Execute one tool call after permission, high-risk, approval, and timeout checks."""
    tool_started = time.perf_counter()
    block_reason = ""
    if _is_cancel_requested(cancel_event):
        return "Error: Cancelled by user.", 0.0, False
    await _emit_structured_event(
        on_event,
        {
            "type": "tool_call_start",
            "iteration": iteration,
            "tool": name,
            "canonical_tool": canonical_name,
            "args": dict(args),
        },
        logger_obj=logger_obj,
    )
    try:
        if tool_permission_context is not None and (
            tool_permission_context.blocks(canonical_name)
            or (canonical_name != name and tool_permission_context.blocks(name))
        ):
            block_reason = f"Tool '{name}' is blocked by tool permission policy."
        if not block_reason:
            block_reason = high_risk_block_reason_fn(
                tool_name=canonical_name,
                executed_tools=executed_tools,
                explicit_high_risk_intent=explicit_high_risk_intent,
            )
        if not block_reason and tool_approval_callback is not None:
            risk_reason = classify_destructive_tool_call(canonical_name, args)
            if not risk_reason:
                tool_obj = tools.get(canonical_name)
                if bool(getattr(tool_obj, "destructive", False)):
                    risk_reason = f"Execute destructive tool '{canonical_name}'"
            if risk_reason:
                approved = False
                deny_note = ""
                try:
                    decision = tool_approval_callback(
                        canonical_name, dict(args), risk_reason
                    )
                    if inspect.isawaitable(decision):
                        decision = await decision
                    if isinstance(decision, Mapping):
                        approved = bool(decision.get("approved"))
                        deny_note = str(decision.get("note") or "").strip()
                    else:
                        approved = bool(decision)
                except Exception as exc:
                    logger_obj.warning(
                        "Destructive tool approval callback failed for %s; denying execution: %s",
                        canonical_name,
                        exc,
                    )
                    approved = False
                with suppress(Exception):
                    emit_governance_event(
                        event_type="tool_approval",
                        action=canonical_name,
                        outcome="approved" if approved else "denied",
                        actor="user",
                        details={
                            "session_id": session_id,
                            "risk_reason": risk_reason,
                            **({"note": deny_note} if deny_note else {}),
                        },
                    )
                if not approved:
                    note_suffix = f" User note: {deny_note}" if deny_note else ""
                    block_reason = (
                        f"Tool '{name}' was denied by user confirmation "
                        f"({risk_reason}).{note_suffix}"
                    )
        effective_timeout = _resolve_effective_tool_timeout_seconds(
            canonical_name=canonical_name,
            args=args,
            base_timeout=tool_timeout_seconds,
        )
        if block_reason:
            result = f"Error: {block_reason}"
        else:
            if effective_timeout is not None:
                result = await asyncio.wait_for(
                    tools.execute(name, args),
                    timeout=effective_timeout,
                )
            else:
                result = await tools.execute(name, args)
    except asyncio.TimeoutError:
        timeout_val = float(
            _resolve_effective_tool_timeout_seconds(
                canonical_name=canonical_name,
                args=args,
                base_timeout=tool_timeout_seconds,
            )
            or 0.0
        )
        result = f"Error: Tool '{name}' timed out after {timeout_val:.1f}s"
        logger_obj.warning(
            "annolid-bot tool timeout session=%s model=%s iteration=%d tool=%s timeout_s=%.1f",
            session_id,
            model,
            iteration,
            name,
            timeout_val,
        )
    tool_elapsed_ms = (time.perf_counter() - tool_started) * 1000.0
    result_text = str(result)
    status = (
        "blocked"
        if block_reason
        else ("error" if result_text.lstrip().lower().startswith("error:") else "ok")
    )
    await _emit_structured_event(
        on_event,
        {
            "type": "tool_call_end",
            "iteration": iteration,
            "tool": name,
            "canonical_tool": canonical_name,
            "status": status,
            "elapsed_ms": round(tool_elapsed_ms, 1),
            "preview": result_text[:200],
        },
        logger_obj=logger_obj,
    )
    return result_text, tool_elapsed_ms, not bool(block_reason)


async def execute_tool_cycle(
    *,
    tools: Any,
    session_id: str,
    model: str,
    workspace: Optional[str],
    iteration: int,
    tool_calls: Sequence[Mapping[str, Any]],
    messages: List[Dict[str, Any]],
    tool_runs: List[AgentToolRun],
    media_list: List[str],
    executed_tools: set[str],
    explicit_high_risk_intent: bool,
    max_concurrent_read_only_tools: int,
    canonical_tool_name_fn: Callable[[str], str],
    normalize_args_fn: Callable[[Any], Dict[str, Any]],
    repair_args_fn: Callable[..., Dict[str, Any]],
    run_single_tool_fn: Callable[..., Awaitable[Tuple[str, float, bool]]],
    compact_tool_result_fn: Callable[..., str],
    append_post_tool_guidance_fn: Callable[[List[Dict[str, Any]]], None],
    on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
    cancel_event: Optional[Any] = None,
    routine_recorder: Optional[Any] = None,
    logger_obj: Any = logger,
) -> Tuple[float, int]:
    """Execute one LLM iteration's tool calls with read-only parallel batching."""
    cycle_exec_ms = 0.0
    cycle_call_count = 0

    prepared: List[Tuple[str, str, str, Dict[str, Any], bool]] = []
    for call in tool_calls:
        call_id = str(call.get("id") or "")
        name = str(call.get("name") or "")
        canonical_name = canonical_tool_name_fn(name)
        args = normalize_args_fn(call.get("arguments"))
        args = repair_args_fn(
            name=canonical_name,
            args=args,
            messages=messages,
        )
        tool_obj = tools.get(canonical_name)
        is_parallel = is_concurrency_safe_tool_call(
            canonical_name=canonical_name,
            tool_obj=tool_obj,
            args=args,
        )
        prepared.append((call_id, name, canonical_name, args, is_parallel))

    batches = partition_tool_calls_for_execution([item[4] for item in prepared])
    sem = asyncio.Semaphore(max(1, int(max_concurrent_read_only_tools)))

    def _record_result(
        *,
        call_id: str,
        name: str,
        canonical_name: str,
        args: Dict[str, Any],
        result: str,
        tool_elapsed_ms: float,
        was_executed: bool,
    ) -> None:
        nonlocal cycle_exec_ms, cycle_call_count
        cycle_exec_ms += tool_elapsed_ms
        cycle_call_count += 1
        if was_executed:
            executed_tools.add(canonical_name)
        if tool_elapsed_ms >= 500.0:
            logger_obj.info(
                "annolid-bot profile tool session=%s model=%s iteration=%d tool=%s elapsed_ms=%.1f",
                session_id,
                model,
                iteration,
                name,
                tool_elapsed_ms,
            )
        tool_runs.append(
            AgentToolRun(
                call_id=call_id,
                name=name,
                arguments=dict(args),
                result=result,
            )
        )
        if routine_recorder is not None:
            record_fn = getattr(routine_recorder, "record_step", None)
            if callable(record_fn):
                with suppress(Exception):
                    record_fn(
                        tool_name=canonical_name or name,
                        arguments=dict(args),
                        result=result,
                        elapsed_ms=tool_elapsed_ms,
                        success=was_executed
                        and not str(result).lstrip().lower().startswith("error:"),
                    )
        try:
            media_path = extract_snapshot_media_path(
                name=canonical_name,
                result=result,
                workspace=workspace,
            )
            if media_path:
                media_list.append(media_path)
        except Exception as exc:
            logger_obj.debug(
                "Tool result media extraction failed for %s: %s",
                name,
                exc,
            )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": compact_tool_result_fn(name=name, result=result),
            }
        )

    cancelled = False
    for is_parallel_batch, indices in batches:
        if _is_cancel_requested(cancel_event):
            cancelled = True
        if cancelled:
            # Keep assistant(tool_calls) <-> tool message pairs strictly balanced.
            for idx in indices:
                call_id, name, canonical_name, args, _ = prepared[idx]
                _record_result(
                    call_id=call_id,
                    name=name,
                    canonical_name=canonical_name,
                    args=args,
                    result="Error: Cancelled by user.",
                    tool_elapsed_ms=0.0,
                    was_executed=False,
                )
            continue
        batch_tools = [prepared[i][1] for i in indices]
        await _emit_structured_event(
            on_event,
            {
                "type": "tool_batch_start",
                "iteration": iteration,
                "parallel": bool(is_parallel_batch and len(indices) > 1),
                "tools": batch_tools,
            },
            logger_obj=logger_obj,
        )
        if not is_parallel_batch:
            idx = indices[0]
            call_id, name, canonical_name, args, _ = prepared[idx]
            result, elapsed_ms, was_executed = await run_single_tool_fn(
                session_id=session_id,
                iteration=iteration,
                name=name,
                canonical_name=canonical_name,
                args=args,
                executed_tools=executed_tools,
                explicit_high_risk_intent=explicit_high_risk_intent,
                on_event=on_event,
                cancel_event=cancel_event,
            )
            _record_result(
                call_id=call_id,
                name=name,
                canonical_name=canonical_name,
                args=args,
                result=result,
                tool_elapsed_ms=elapsed_ms,
                was_executed=was_executed,
            )
            continue

        snapshot_executed = set(executed_tools)

        async def _run_bounded(
            idx: int,
            *,
            _snapshot_executed: set[str] = snapshot_executed,
        ) -> Tuple[str, float, bool]:
            _, item_name, item_canonical, item_args, _ = prepared[idx]
            async with sem:
                return await run_single_tool_fn(
                    session_id=session_id,
                    iteration=iteration,
                    name=item_name,
                    canonical_name=item_canonical,
                    args=item_args,
                    executed_tools=_snapshot_executed,
                    explicit_high_risk_intent=explicit_high_risk_intent,
                    on_event=on_event,
                    cancel_event=cancel_event,
                )

        outcomes = await asyncio.gather(*(_run_bounded(i) for i in indices))
        for idx, (result, elapsed_ms, was_executed) in zip(indices, outcomes):
            call_id, name, canonical_name, args, _ = prepared[idx]
            _record_result(
                call_id=call_id,
                name=name,
                canonical_name=canonical_name,
                args=args,
                result=result,
                tool_elapsed_ms=elapsed_ms,
                was_executed=was_executed,
            )

    append_post_tool_guidance_fn(messages)
    return cycle_exec_ms, cycle_call_count


def build_default_llm_callable(
    *,
    profile: Optional[str],
    provider: Optional[str],
    model: Optional[str],
    default_temperature: float,
    resolve_llm_config_fn: Callable[..., Any],
    load_llm_settings_fn: Callable[[], Any],
    provider_kind_fn: Callable[..., str],
    resolve_openai_codex_fn: Callable[[Any], Any],
    openai_codex_provider_cls: Any,
    resolve_codex_cli_fn: Callable[[Any], Any],
    codex_cli_provider_cls: Any,
    resolve_antigravity_cli_fn: Callable[[Any], Any],
    antigravity_cli_provider_cls: Any,
    resolve_openai_compat_fn: Callable[[Any], Any],
    openai_compat_provider_cls: Any,
    unified_llm_provider_cls: Any,
    raise_for_error_response_fn: Callable[..., None],
    logger_obj: Any = logger,
) -> Tuple[Callable[..., Awaitable[Mapping[str, Any]]], str, Any]:
    """Resolve provider configuration and construct the default async LLM callable."""
    try:
        cfg = resolve_llm_config_fn(
            profile=profile,
            provider=provider,
            model=model,
            persist=False,
        )
        provider_name = str(cfg.provider or "").strip().lower()
        model_name = str(cfg.model)
        resolved_kind = provider_kind_fn(load_llm_settings_fn(), provider_name)
        if provider_name == "openai_codex" or resolved_kind == "openai_codex":
            resolved = resolve_openai_codex_fn(cfg)
            model_name = resolved.model
            provider_impl = openai_codex_provider_cls(resolved=resolved)
        elif provider_name == "codex_cli" or resolved_kind == "codex_cli":
            resolved = resolve_codex_cli_fn(cfg)
            model_name = resolved.model
            provider_impl = codex_cli_provider_cls(resolved=resolved)
        elif provider_name == "antigravity_cli" or resolved_kind == "antigravity_cli":
            resolved = resolve_antigravity_cli_fn(cfg)
            model_name = resolved.model
            provider_impl = antigravity_cli_provider_cls(resolved=resolved)
        elif provider_name == "anthropic" or resolved_kind == "anthropic":
            api_key = str(cfg.params.get("api_key") or "").strip()
            if not api_key:
                raise ValueError(
                    "Anthropic provider requires API key for tool-calling chat."
                )
            base_url = str(cfg.params.get("base_url") or "").strip()
            if base_url.rstrip("/") == "https://api.anthropic.com":
                base_url = ""
            provider_impl = unified_llm_provider_cls(
                provider_name="anthropic",
                api_key=api_key,
                api_base=base_url or None,
                default_model=model_name,
                extra_headers=cfg.params.get("extra_headers"),
                reasoning_effort=cfg.params.get("reasoning_effort"),
            )
        else:
            try:
                resolved = resolve_openai_compat_fn(cfg)
                model_name = resolved.model
                provider_impl = openai_compat_provider_cls(resolved=resolved)
            except ValueError:
                provider_impl = unified_llm_provider_cls(
                    provider_name=provider_name or None,
                    api_key=cfg.params.get("api_key"),
                    api_base=cfg.params.get("base_url") or cfg.params.get("host"),
                    default_model=model_name,
                    extra_headers=cfg.params.get("extra_headers"),
                    reasoning_effort=cfg.params.get("reasoning_effort"),
                )
    except (ValueError, KeyError, ImportError) as exc:
        error_text = str(exc)
        logger_obj.warning(
            "Failed to resolve LLM configuration for %s: %s. "
            "The agent loop will start but LLM requests will fail until configured.",
            provider or "default",
            error_text,
        )
        model_name = model or "unconfigured"
        provider_impl = unified_llm_provider_cls(
            provider_name="placeholder",
            default_model=model_name,
        )

        async def _error_call(
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]],
            model_id: str,
            on_token: Optional[Callable[[str], None]] = None,
        ) -> Mapping[str, Any]:
            del messages, tools, model_id
            error_msg = (
                f"LLM is not configured correctly: {error_text}. "
                "Please check your LLM settings in the preferences."
            )
            if on_token:
                on_token(error_msg)
            return {
                "content": error_msg,
                "tool_calls": [],
                "finish_reason": "error",
                "usage": {},
                "reasoning_content": None,
            }

        return _error_call, model_name, provider_impl

    async def _call(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model_id: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Mapping[str, Any]:
        resp = await provider_impl.chat_with_retry(
            messages=list(messages),
            tools=list(tools) if tools else None,
            model=model_id,
            temperature=default_temperature,
            on_token=on_token,
        )
        raise_for_error_response_fn(
            resp,
            provider=provider_name,
            model=model_id,
        )
        tool_calls: List[Dict[str, Any]] = []
        for tc in resp.tool_calls:
            tool_calls.append(
                {"id": tc.id, "name": tc.name, "arguments": dict(tc.arguments)}
            )
        return {
            "content": resp.content or "",
            "tool_calls": tool_calls,
            "finish_reason": resp.finish_reason,
            "usage": dict(resp.usage),
            "reasoning_content": resp.reasoning_content,
        }

    return _call, model_name, provider_impl


def _trim_head_tail(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    omitted = len(value) - max_chars
    marker = f"\n...[truncated {omitted} middle chars]...\n"
    usable = max(64, max_chars - len(marker))
    head = int(usable * 0.6)
    tail = max(0, usable - head)
    if tail >= 64 and len(value) > head + tail:
        return value[:head].rstrip() + marker + value[-tail:].lstrip()
    return value[:max_chars]


def compact_tool_result_for_llm(
    *,
    name: str,
    result: str,
    limit: int = 32000,
) -> str:
    """Compact oversized tool output while preserving valid JSON structure when possible."""
    del name
    text = str(result or "")
    max_chars = max(512, int(limit))
    if len(text) <= max_chars:
        return text

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        payload = None

    if isinstance(payload, dict):
        mutated = False
        # 1. Trim large string fields (preserving head + tail so errors/summaries remain visible).
        reserve = 400
        for key in _COMPACTABLE_STRING_KEYS:
            value = payload.get(key)
            if not isinstance(value, str) or not value:
                continue
            max_field = max(1000, max_chars - reserve)
            if len(value) > max_field:
                payload[key] = _trim_head_tail(value, max_field)
                payload["truncated_for_llm"] = True
                payload[f"original_{key}_length"] = len(value)
                mutated = True

        # 2. Trim large list fields if serialized payload still exceeds budget.
        serialized = json.dumps(payload, ensure_ascii=False)
        if len(serialized) > max_chars + 300:
            for key in _COMPACTABLE_LIST_KEYS:
                value = payload.get(key)
                if not isinstance(value, list) or len(value) <= 10:
                    continue
                orig_count = len(value)
                keep = min(len(value), 50)
                while keep >= 5:
                    payload[key] = value[:keep]
                    payload["truncated_for_llm"] = True
                    payload[f"original_{key}_count"] = orig_count
                    mutated = True
                    serialized = json.dumps(payload, ensure_ascii=False)
                    if len(serialized) <= max_chars + 300:
                        break
                    keep = keep // 2
                if len(serialized) <= max_chars + 300:
                    break

        # 3. Final shrink pass across all string fields if still over budget.
        if len(serialized) > max_chars + 300:
            str_keys = [
                k for k, v in payload.items() if isinstance(v, str) and len(v) > 512
            ]
            if str_keys:
                per_key_cap = max(256, (max_chars - reserve) // max(1, len(str_keys)))
                for key in str_keys:
                    val = str(payload[key])
                    if len(val) > per_key_cap:
                        payload.setdefault(f"original_{key}_length", len(val))
                        payload[key] = _trim_head_tail(val, per_key_cap)
                        payload["truncated_for_llm"] = True
                        mutated = True
                serialized = json.dumps(payload, ensure_ascii=False)

        if mutated and len(serialized) <= max_chars + 300:
            return serialized

    omitted = max(0, len(text) - max_chars)
    head_chars = int(max_chars * 0.65)
    tail_chars = max(0, max_chars - head_chars)
    if tail_chars >= 128 and len(text) > head_chars + tail_chars:
        return (
            text[:head_chars].rstrip()
            + f"\n...[tool output truncated for LLM; omitted {omitted} middle chars]...\n"
            + text[-tail_chars:].lstrip()
        )
    return (
        text[:max_chars]
        + f"\n...[tool output truncated for LLM; omitted {omitted} chars]"
    )


def is_concurrency_safe_tool_call(
    *,
    canonical_name: str,
    tool_obj: Any,
    args: Mapping[str, Any],
) -> bool:
    """Return True if a tool call is side-effect-free and safe to run concurrently."""
    name = str(canonical_name or "").strip().lower()
    if not name:
        return False
    # Never run GUI bridge callbacks or shared browser-tab actions concurrently.
    if name.startswith("gui_") or name.startswith("mcp_browser"):
        return False
    if name in HIGH_RISK_TOOL_RUNTIME_AUTOMATION:
        return False
    if classify_destructive_tool_call(name, dict(args or {})) is not None:
        return False
    if bool(getattr(tool_obj, "destructive", False)):
        return False
    action = (
        str(args.get("action") or "").strip().lower()
        if isinstance(args, Mapping)
        else ""
    )
    if name in {"exec_process", "annolid_job_process"}:
        return action in {"poll", "status", "log", "list"}
    if name in HIGH_RISK_TOOL_RUNTIME_EXEC:
        return False
    if name == "delegate_to_agent":
        if action in {"list_agents", "poll", "list_sessions"}:
            return True
        if action in {"", "run"} and bool(args.get("wait", False)):
            sandbox = str(args.get("sandbox") or "read-only").strip().lower()
            return sandbox in {"", "read-only", "read_only", "readonly"}
        return False
    if bool(getattr(tool_obj, "read_only", False)):
        return True
    return name in CONCURRENCY_SAFE_READ_ONLY_TOOLS


def partition_tool_calls_for_execution(
    flags: Sequence[bool],
) -> List[Tuple[bool, List[int]]]:
    """Partition ordered tool indices into parallel read-only vs sequential batches."""
    batches: List[Tuple[bool, List[int]]] = []
    current_parallel: List[int] = []

    def _flush_parallel() -> None:
        nonlocal current_parallel
        if not current_parallel:
            return
        batches.append((len(current_parallel) > 1, current_parallel))
        current_parallel = []

    for idx, is_parallel in enumerate(flags):
        if is_parallel:
            current_parallel.append(idx)
        else:
            _flush_parallel()
            batches.append((False, [idx]))
    _flush_parallel()
    return batches


def extract_snapshot_media_path(
    *,
    name: str,
    result: str,
    workspace: Optional[str],
) -> Optional[str]:
    """Extract an absolute snapshot path from camera/stream check tool output."""
    if name not in _SNAPSHOT_TOOL_NAMES:
        return None
    res_data = json.loads(str(result or "{}"))
    if not isinstance(res_data, dict) or not res_data.get("ok"):
        return None

    def _find_snapshot_path(data: Any) -> str:
        if not isinstance(data, dict):
            return ""
        path = str(data.get("snapshot_path") or "").strip()
        if path:
            return path
        for key in ("payload", "steps", "capture"):
            if key in data:
                nested = _find_snapshot_path(data[key])
                if nested:
                    return nested
        return ""

    snapshot_path = _find_snapshot_path(res_data)
    payload_dict = res_data.get("payload")
    email_to = str(
        res_data.get("email_to")
        or (payload_dict.get("email_to") if isinstance(payload_dict, dict) else "")
        or ""
    ).strip()
    if not snapshot_path or email_to:
        return None

    path_obj = Path(snapshot_path)
    if not path_obj.is_absolute():
        base = Path(workspace or Path.cwd()).resolve()
        path_obj = (base / path_obj).resolve()
    return str(path_obj)


def extract_tool_result_preview_from_payload(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("error", "text", "content", "message", "result", "output"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, dict):
                nested = extract_tool_result_preview_from_payload(value)
                if nested:
                    return nested
        if isinstance(payload.get("items"), list):
            parts: list[str] = []
            for item in payload.get("items")[:3]:
                nested = extract_tool_result_preview_from_payload(item)
                if nested:
                    parts.append(nested)
            if parts:
                return "\n".join(parts)
    if isinstance(payload, list):
        parts = []
        for item in payload[:3]:
            nested = extract_tool_result_preview_from_payload(item)
            if nested:
                parts.append(nested)
        if parts:
            return "\n".join(parts)
    return ""


def extract_tool_result_preview(raw_result: Any) -> str:
    raw = str(raw_result or "").strip()
    if not raw:
        return ""
    try:
        payload = json.loads(raw)
        preview = extract_tool_result_preview_from_payload(payload)
    except Exception:
        preview = raw
    preview = re.sub(r"<think>[\s\S]*?</think>", "", str(preview or ""))
    preview = strip_tool_call_markup(preview)
    preview = re.sub(r"\s+", " ", preview).strip()
    return preview


def tool_result_looks_user_ready(tool_name: str, preview: str) -> bool:
    name = str(tool_name or "").strip().lower()
    text = str(preview or "").strip()
    if not text:
        return False
    if name in {
        "web_search",
        "gui_web_get_dom_text",
        "gui_pdf_get_text",
        "gui_pdf_summarize",
    }:
        return True
    if name in {"read_file", "extract_pdf_text"} and len(text) >= 80:
        return True
    if text.lower().startswith(("results for:", "current conditions", "weather")):
        return True
    return False


def build_tool_only_fallback_answer(tool_runs: Sequence[Any]) -> str:
    if not tool_runs:
        return ""
    last = tool_runs[-1]
    preview = extract_tool_result_preview(last.result)
    if preview:
        if tool_result_looks_user_ready(last.name, preview):
            return preview[:800]
        return (
            f"I ran `{last.name}` and recovered the tool output below because the "
            "model returned an empty final response.\n\n"
            f"{preview[:800]}"
        )
    return (
        f"I ran `{last.name}` but the model returned an empty final response and "
        "the tool did not provide readable output. Please retry."
    )


def can_skip_empty_final_repair(tool_runs: Sequence[Any]) -> bool:
    raw = str(os.getenv("ANNOLID_AGENT_EMPTY_FINAL_FASTPATH", "1")).strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if not tool_runs:
        return False
    last = tool_runs[-1]
    preview = extract_tool_result_preview(last.result)
    if not preview:
        return False
    return tool_result_looks_user_ready(last.name, preview)


def repair_tool_arguments_for_execution(
    *,
    name: str,
    args: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    repaired = dict(args or {})
    tool_name = str(name or "").strip().lower()
    if tool_name != "web_search":
        return repaired, False
    query = str(repaired.get("query") or repaired.get("q") or "").strip()
    if query:
        repaired["query"] = query
        return repaired, False
    derived_query, repaired_prompt = derive_web_lookup_prompt_from_messages(messages)
    if derived_query:
        repaired["query"] = derived_query
        return repaired, bool(repaired_prompt)
    return repaired, False


def notify_text_tools_visualizer(
    *,
    assistant_text: str,
    active_node_id: str,
    notify_visualizer: Callable[..., None],
) -> None:
    """Emit swarm visualizer status for inline text-format tool mentions and reset."""
    text_tools = re.findall(
        r"(?:functions\.|<\|tool_call_begin\|>\s*)([a-zA-Z0-9_]+)",
        assistant_text,
    )
    if text_tools:
        notify_visualizer(
            active_node_id,
            "active",
            f"Executing: {', '.join(set(text_tools))}",
            context="text-tool",
        )
    notify_visualizer(
        active_node_id,
        "idle",
        "Awaiting Tasks",
        context="text-tool reset",
    )


async def execute_llm_cycle(
    *,
    llm_callable: Callable[..., Awaitable[Mapping[str, Any]]],
    model: str,
    session_id: str,
    iteration: int,
    messages: Sequence[Mapping[str, Any]],
    tool_definitions: Sequence[Mapping[str, Any]],
    llm_timeout_seconds: Optional[float],
    on_token: Optional[Callable[[str], None]] = None,
    logger_obj: Any = logger,
) -> Tuple[Dict[str, Any], float]:
    """Execute one timed LLM invocation with optional timeout enforcement."""
    llm_started = time.perf_counter()
    llm_call = llm_callable(messages, tool_definitions, model, on_token)
    try:
        if llm_timeout_seconds is not None:
            response = await asyncio.wait_for(llm_call, timeout=llm_timeout_seconds)
        else:
            response = await llm_call
    except asyncio.TimeoutError as exc:
        llm_elapsed_ms = (time.perf_counter() - llm_started) * 1000.0
        logger_obj.warning(
            "annolid-bot profile iteration timeout session=%s model=%s iteration=%d llm_ms=%.1f timeout_s=%.1f",
            session_id,
            model,
            iteration,
            llm_elapsed_ms,
            float(llm_timeout_seconds or 0.0),
        )
        raise TimeoutError(
            f"LLM timed out after {float(llm_timeout_seconds or 0.0):.1f}s "
            f"(iteration={iteration}, model={model})"
        ) from exc
    llm_elapsed_ms = (time.perf_counter() - llm_started) * 1000.0
    return dict(response), llm_elapsed_ms


async def handle_tool_calls_iteration(
    *,
    session_id: str,
    iteration: int,
    assistant_text: str,
    reasoning: str,
    tool_calls: Sequence[Mapping[str, Any]],
    messages: List[Dict[str, Any]],
    tool_runs: List[AgentToolRun],
    media_list: List[str],
    executed_tools: set[str],
    explicit_high_risk_intent: bool,
    active_node_id: str,
    on_progress: Optional[Callable[[str], Any]],
    dispatch_progress: Callable[[Callable[[str], Any], str], Awaitable[None]],
    notify_visualizer: Callable[..., None],
    extract_think_fn: Callable[[Optional[str]], str],
    strip_think_fn: Callable[[Optional[str]], str],
    tool_hint_fn: Callable[[Sequence[Mapping[str, Any]]], str],
    to_openai_tool_call_fn: Callable[[Mapping[str, Any]], Dict[str, Any]],
    execute_tool_cycle_fn: Callable[..., Awaitable[Tuple[float, int]]],
    repeated_tool_cycles: int,
    last_tool_cycle_signature: Optional[Tuple[str, ...]],
    recent_tool_cycle_signatures: Optional[List[Tuple[str, ...]]] = None,
    on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
    cancel_event: Optional[Any] = None,
    routine_recorder: Optional[Any] = None,
    logger_obj: Any = logger,
) -> Tuple[bool, str, str, int, Optional[Tuple[str, ...]], float, int]:
    """Run one tool-calling iteration, returning stall state and timing counts."""
    if on_progress is not None:
        if on_event is not None:
            # Structured event consumers already receive thinking on the dedicated
            # `thinking_delta` channel; emit only the concise tool-call hint here.
            progress_text = tool_hint_fn(tool_calls)
        else:
            progress_text = (
                extract_think_fn(assistant_text)
                or strip_think_fn(assistant_text)
                or tool_hint_fn(tool_calls)
            )
        if progress_text:
            try:
                await dispatch_progress(on_progress, progress_text)
            except Exception as exc:
                logger_obj.warning("on_progress callback failed: %s", exc)
    tools_str = ", ".join(str(tc.get("name") or "") for tc in tool_calls)
    notify_visualizer(
        active_node_id,
        "active",
        f"Executing: {tools_str}",
        thinking=reasoning or strip_think_fn(assistant_text),
        context="tool",
    )
    tool_cycle_signature = build_tool_cycle_signature(tool_calls)
    is_polling = _is_polling_tool_cycle(tool_calls)
    if recent_tool_cycle_signatures is not None and not is_polling:
        recent_tool_cycle_signatures.append(tool_cycle_signature)
        if len(recent_tool_cycle_signatures) > 8:
            del recent_tool_cycle_signatures[:-8]
    oscillating = (
        recent_tool_cycle_signatures is not None
        and not is_polling
        and len(recent_tool_cycle_signatures) >= 4
        and recent_tool_cycle_signatures[-1] == recent_tool_cycle_signatures[-3]
        and recent_tool_cycle_signatures[-2] == recent_tool_cycle_signatures[-4]
        and recent_tool_cycle_signatures[-1] != recent_tool_cycle_signatures[-2]
    )
    if not is_polling and tool_cycle_signature == last_tool_cycle_signature:
        repeated_tool_cycles += 1
    else:
        repeated_tool_cycles = 0
        last_tool_cycle_signature = tool_cycle_signature
    if repeated_tool_cycles >= 2 or oscillating:
        reason_text = (
            "Agent tool loop stalled on oscillating tool calls (A-B-A-B). "
            "Please revise the prompt or switch model."
            if oscillating
            else (
                "Agent tool loop stalled on repeated identical tool calls. "
                "Please revise the prompt or switch model."
            )
        )
        return (
            True,
            "repeated_tool_calls",
            reason_text,
            repeated_tool_cycles,
            last_tool_cycle_signature,
            0.0,
            0,
        )

    clean_assistant_text = strip_tool_call_markup(assistant_text)
    messages.append(
        {
            "role": "assistant",
            "content": clean_assistant_text,
            "tool_calls": [to_openai_tool_call_fn(tc) for tc in tool_calls],
        }
    )
    cycle_kwargs: Dict[str, Any] = {
        "session_id": session_id,
        "iteration": iteration,
        "tool_calls": tool_calls,
        "messages": messages,
        "tool_runs": tool_runs,
        "media_list": media_list,
        "executed_tools": executed_tools,
        "explicit_high_risk_intent": explicit_high_risk_intent,
    }
    try:
        sig = inspect.signature(execute_tool_cycle_fn)
        if "on_event" in sig.parameters:
            cycle_kwargs["on_event"] = on_event
        if "cancel_event" in sig.parameters:
            cycle_kwargs["cancel_event"] = cancel_event
        if "routine_recorder" in sig.parameters:
            cycle_kwargs["routine_recorder"] = routine_recorder
    except (TypeError, ValueError):
        pass
    cycle_exec_ms, cycle_call_count = await execute_tool_cycle_fn(**cycle_kwargs)
    if repeated_tool_cycles == 1:
        messages.append(
            {
                "role": "system",
                "content": (
                    "The previous tool call repeated identical arguments. "
                    "Do not repeat the same call again—inspect the error or output, "
                    "change strategy or arguments, or answer concisely with what is blocking."
                ),
            }
        )
    notify_visualizer(active_node_id, "idle", "Awaiting Tasks", context="idle")
    return (
        False,
        "done",
        "",
        repeated_tool_cycles,
        last_tool_cycle_signature,
        cycle_exec_ms,
        cycle_call_count,
    )


async def resolve_empty_final_answer(
    *,
    session_id: str,
    model: str,
    iteration: int,
    raw_final_content: str,
    final_content: str,
    tool_runs: Sequence[Any],
    messages: List[Dict[str, Any]],
    empty_final_repair_used: bool,
    on_token: Optional[Callable[[str], None]],
    can_skip_repair_fn: Callable[..., bool],
    build_fallback_fn: Callable[..., str],
    repair_empty_final_fn: Callable[..., Awaitable[Tuple[str, float]]],
    logger_obj: Any = logger,
) -> Tuple[str, str, bool, int, float]:
    """Repair or synthesize a final answer when the model returns empty text after tool runs."""
    if str(final_content or "").strip() or not tool_runs or empty_final_repair_used:
        return final_content, raw_final_content, empty_final_repair_used, 0, 0.0

    if can_skip_repair_fn(tool_runs=tool_runs):
        synthesized = build_fallback_fn(tool_runs=tool_runs)
        logger_obj.info(
            "annolid-bot empty final response session=%s model=%s iteration=%d; synthesized from tool output without repair pass",
            session_id,
            model,
            iteration,
        )
        return synthesized, raw_final_content, empty_final_repair_used, 0, 0.0

    logger_obj.info(
        "annolid-bot empty final response session=%s model=%s iteration=%d; requesting no-tool finalization pass",
        session_id,
        model,
        iteration,
    )
    repair_started = time.perf_counter()
    try:
        repaired_text, repair_llm_ms = await repair_empty_final_fn(
            session_id=session_id,
            iteration=iteration,
            messages=messages,
            on_token=on_token,
        )
    finally:
        llm_delta_ms = (time.perf_counter() - repair_started) * 1000.0

    if str(repaired_text or "").strip():
        updated_raw = raw_final_content
        if messages and str(messages[-1].get("role") or "") == "assistant":
            updated_raw = str(messages[-1].get("content") or repaired_text)
        logger_obj.info(
            "annolid-bot empty final response repaired session=%s model=%s iteration=%d repair_llm_ms=%.1f",
            session_id,
            model,
            iteration,
            repair_llm_ms,
        )
        return repaired_text, updated_raw, True, 1, llm_delta_ms

    fallback_text = build_fallback_fn(tool_runs=tool_runs)
    logger_obj.warning(
        "annolid-bot synthesized fallback final response session=%s model=%s iteration=%d tool_runs=%d",
        session_id,
        model,
        iteration,
        len(tool_runs),
    )
    return fallback_text, raw_final_content, True, 1, llm_delta_ms


class AgentToolExecutionMixin:
    """Mixin encapsulating AgentLoop tool selection, policy, dispatch, and formatting."""

    def _canonical_tool_name(self, name: str) -> str:
        resolver = getattr(self._tools, "canonical_name", None)
        if callable(resolver):
            resolved = str(resolver(name) or "").strip()
            if resolved:
                return resolved
        return str(name or "").strip()

    async def _run_single_tool_call(
        self,
        *,
        session_id: str,
        iteration: int,
        name: str,
        canonical_name: str,
        args: Dict[str, Any],
        executed_tools: set[str],
        explicit_high_risk_intent: bool,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        cancel_event: Optional[Any] = None,
    ) -> tuple[str, float, bool]:
        """Execute a single tool call after policy, high-risk, and approval checks."""
        return await run_single_tool_call(
            tools=self._tools,
            session_id=session_id,
            model=self.model,
            iteration=iteration,
            name=name,
            canonical_name=canonical_name,
            args=args,
            executed_tools=executed_tools,
            explicit_high_risk_intent=explicit_high_risk_intent,
            tool_permission_context=self._tool_permission_context,
            high_risk_block_reason_fn=self._high_risk_block_reason,
            tool_approval_callback=self._tool_approval_callback,
            tool_timeout_seconds=self._tool_timeout_seconds,
            on_event=on_event,
            cancel_event=cancel_event,
            logger_obj=self._logger,
        )

    async def _execute_tool_cycle(
        self,
        *,
        session_id: str,
        iteration: int,
        tool_calls: Sequence[Mapping[str, Any]],
        messages: List[Dict[str, Any]],
        tool_runs: List[AgentToolRun],
        media_list: List[str],
        executed_tools: set[str],
        explicit_high_risk_intent: bool,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        cancel_event: Optional[Any] = None,
        routine_recorder: Optional[Any] = None,
    ) -> tuple[float, int]:
        return await execute_tool_cycle(
            tools=self._tools,
            session_id=session_id,
            model=self.model,
            workspace=self._workspace,
            iteration=iteration,
            tool_calls=tool_calls,
            messages=messages,
            tool_runs=tool_runs,
            media_list=media_list,
            executed_tools=executed_tools,
            explicit_high_risk_intent=explicit_high_risk_intent,
            max_concurrent_read_only_tools=int(self._MAX_CONCURRENT_READ_ONLY_TOOLS),
            canonical_tool_name_fn=self._canonical_tool_name,
            normalize_args_fn=self._normalize_args,
            repair_args_fn=self._repair_tool_arguments_for_execution,
            run_single_tool_fn=self._run_single_tool_call,
            compact_tool_result_fn=self._compact_tool_result_for_llm,
            append_post_tool_guidance_fn=self._append_post_tool_guidance,
            on_event=on_event,
            cancel_event=cancel_event,
            routine_recorder=routine_recorder,
            logger_obj=self._logger,
        )

    def _compact_tool_result_for_llm(self, *, name: str, result: str) -> str:
        return compact_tool_result_for_llm(
            name=name,
            result=result,
            limit=int(self._MAX_TOOL_RESULT_CHARS_FOR_LLM),
        )

    @staticmethod
    def _build_tool_only_fallback_answer(*, tool_runs: Sequence[AgentToolRun]) -> str:
        return build_tool_only_fallback_answer(tool_runs)

    @staticmethod
    def _extract_tool_result_preview(raw_result: Any) -> str:
        return extract_tool_result_preview(raw_result)

    @staticmethod
    def _extract_tool_result_preview_from_payload(payload: Any) -> str:
        return extract_tool_result_preview_from_payload(payload)

    def _repair_tool_arguments_for_execution(
        self,
        *,
        name: str,
        args: Mapping[str, Any],
        messages: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        repaired, repaired_prompt = repair_tool_arguments_for_execution(
            name=name,
            args=args,
            messages=messages,
        )
        if repaired_prompt:
            self._logger.info(
                "annolid-bot repaired missing web_search query from prompt"
            )
        return repaired

    @staticmethod
    def _tool_result_looks_user_ready(tool_name: str, preview: str) -> bool:
        return tool_result_looks_user_ready(tool_name, preview)

    @staticmethod
    def _can_skip_empty_final_repair(*, tool_runs: Sequence[AgentToolRun]) -> bool:
        return can_skip_empty_final_repair(tool_runs)

    async def _repair_empty_final_answer(
        self,
        *,
        session_id: str,
        iteration: int,
        messages: List[Dict[str, Any]],
        on_token: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, float]:
        repair_prompt = {
            "role": "user",
            "content": self._FINAL_ANSWER_REPAIR_PROMPT,
        }
        repair_messages = [*messages, repair_prompt]
        response, llm_elapsed_ms = await self._execute_llm_cycle(
            session_id=session_id,
            iteration=iteration,
            messages=repair_messages,
            tool_definitions=[],
            on_token=on_token,
        )
        assistant_text = str(response.get("content") or "")
        reasoning = str(response.get("reasoning_content") or "").strip()
        if reasoning and not assistant_text.startswith("<think>"):
            assistant_text = (
                f"<think>\n{reasoning}\n</think>\n\n{assistant_text}".strip()
            )
        final_content = self._strip_think(assistant_text)
        messages.append(repair_prompt)
        messages.append({"role": "assistant", "content": assistant_text})
        return final_content, llm_elapsed_ms

    def _prepare_tool_selection(
        self,
    ) -> tuple[
        List[Dict[str, Any]],
        tuple[tuple[str, str, str], ...],
        List[ToolSchemaIndex],
        List[Dict[str, Any]],
    ]:
        all_tool_definitions = self._tools.get_definitions()
        tool_signature_val = self._tool_signature(all_tool_definitions)
        tool_index = self._get_cached_tool_index(
            all_tool_definitions, tool_signature_val
        )
        default_tools = self._get_cached_default_tools(tool_index, tool_signature_val)
        return all_tool_definitions, tool_signature_val, tool_index, default_tools

    @classmethod
    def _has_explicit_high_risk_intent(
        cls,
        user_message: str,
        *,
        inbound_metadata: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        return has_explicit_high_risk_intent(
            user_message,
            inbound_metadata=inbound_metadata,
            markers=cls._HIGH_RISK_INTENT_MARKERS,
        )

    def _high_risk_block_reason(
        self,
        *,
        tool_name: str,
        executed_tools: set[str],
        explicit_high_risk_intent: bool,
    ) -> str:
        return evaluate_high_risk_block_reason(
            tool_name=tool_name,
            executed_tools=executed_tools,
            explicit_high_risk_intent=explicit_high_risk_intent,
            strict_runtime_tool_guard=self._strict_runtime_tool_guard,
            runtime_exec_tools=self._HIGH_RISK_TOOL_RUNTIME_EXEC,
            messaging_tools=self._HIGH_RISK_TOOL_MESSAGING,
            automation_tools=self._HIGH_RISK_TOOL_AUTOMATION,
            runtime_automation_tools=self._HIGH_RISK_TOOL_RUNTIME_AUTOMATION,
        )

    @classmethod
    def _tokenize_text(cls, text: str) -> List[str]:
        del cls
        return tokenize_text(text)

    @classmethod
    def _build_tool_tokens(cls, schema: Mapping[str, Any]) -> set[str]:
        del cls
        return build_tool_tokens(schema)

    @classmethod
    def _score_tool_schema(
        cls,
        tool_entry: ToolSchemaIndex,
        query_tokens: Sequence[str],
    ) -> int:
        del cls
        return score_tool_schema(tool_entry, query_tokens)

    @classmethod
    def _compile_tool_index(
        cls,
        all_tool_definitions: Sequence[Mapping[str, Any]],
    ) -> List[ToolSchemaIndex]:
        del cls
        return compile_tool_index(all_tool_definitions)

    @staticmethod
    def _tool_signature(
        all_tool_definitions: Sequence[Mapping[str, Any]],
    ) -> tuple[tuple[str, str, str], ...]:
        return tool_signature(all_tool_definitions)

    def _get_cached_tool_index(
        self,
        all_tool_definitions: Sequence[Mapping[str, Any]],
        signature: tuple[tuple[str, str, str], ...],
    ) -> List[ToolSchemaIndex]:
        if self._cached_tool_signature == signature and len(
            self._cached_tool_index
        ) == len(signature):
            return list(self._cached_tool_index)
        compiled = self._compile_tool_index(all_tool_definitions)
        self._cached_tool_signature = signature
        self._cached_tool_index = list(compiled)
        self._cached_default_tools = []
        return compiled

    def _get_cached_default_tools(
        self,
        tool_index: Sequence[ToolSchemaIndex],
        signature: tuple[tuple[str, str, str], ...],
    ) -> List[Dict[str, Any]]:
        if self._cached_tool_signature == signature and self._cached_default_tools:
            return list(self._cached_default_tools)
        tools = [entry.schema for entry in tool_index]
        defaults = self._select_default_tool_definitions(tools)
        self._cached_default_tools = list(defaults)
        return defaults

    def _select_relevant_tool_definitions(
        self,
        *,
        all_tool_definitions: Sequence[Mapping[str, Any]],
        tool_index: Sequence[ToolSchemaIndex],
        default_tool_definitions: Sequence[Mapping[str, Any]],
        user_message_text: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        registered_names = (
            set(self._tools.tool_names)
            if hasattr(self._tools, "tool_names")
            and isinstance(self._tools.tool_names, (list, tuple, set))
            else None
        )
        return select_relevant_tool_definitions(
            all_tool_definitions=all_tool_definitions,
            tool_index=tool_index,
            default_tool_definitions=default_tool_definitions,
            user_message_text=user_message_text,
            messages=messages,
            registered_tool_names=registered_names,
            browser_first_for_web=self._browser_first_for_web,
            max_selected_tools=self._max_selected_tools,
        )

    @classmethod
    def _select_default_tool_definitions(
        cls,
        tools: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        return select_default_tool_definitions(
            tools,
            max_tools=cls._DEFAULT_TOOL_SELECTION_MAX,
        )

    def _sanitize_tool_calls(
        self,
        tool_calls: Sequence[Mapping[str, Any]],
        *,
        allowed_tool_names: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        names = set(self._tools.tool_names)
        aliases = getattr(self._tools, "_aliases", None)
        if isinstance(aliases, Mapping):
            for alias_name in aliases:
                clean = sanitize_tool_name(alias_name)
                if clean:
                    names.add(clean)
        for name in allowed_tool_names or ():
            clean = sanitize_tool_name(name)
            if clean:
                names.add(clean)
        return sanitize_tool_call_requests(
            tool_calls,
            allowed_tool_names=sorted(names),
        )

    def _is_registered_tool_name(self, name: str) -> bool:
        tool_name = sanitize_tool_name(name)
        return bool(tool_name) and self._tools.has(tool_name)

    @classmethod
    def _sanitize_tool_call_id(cls, raw_id: Any, *, default_index: int) -> str:
        return sanitize_tool_call_id(raw_id, default_index=default_index)

    @classmethod
    def _sanitize_tool_call_id_segment(cls, value: Any) -> str:
        return sanitize_tool_call_id_segment(value)

    def _append_post_tool_guidance(self, messages: List[Dict[str, Any]]) -> None:
        if not self._interleave_post_tool_guidance:
            return
        # Deduplicate across the full message list so multi-iteration turns
        # do not repeatedly inject identical system guidance or bust KV caches.
        for msg in messages:
            if (
                str(msg.get("role") or "") == "system"
                and str(msg.get("content") or "").strip()
                == self._POST_TOOL_SYSTEM_GUIDANCE
            ):
                return
        messages.append({"role": "system", "content": self._POST_TOOL_SYSTEM_GUIDANCE})

    def _extract_tool_calls(self, response: Mapping[str, Any]) -> List[Dict[str, Any]]:
        return extract_tool_calls_from_response(response)

    def _to_openai_tool_call(self, call: Mapping[str, Any]) -> Dict[str, Any]:
        return format_openai_tool_call(call)

    @staticmethod
    def _strip_think(text: str | None) -> str:
        """Remove <think>...</think> sections from model content."""
        return strip_think_tags(text)

    @staticmethod
    def _extract_think(text: str | None) -> str:
        """Return concatenated <think>...</think> content when present."""
        return extract_think_tags(text)

    @staticmethod
    def _tool_hint(tool_calls: Sequence[Mapping[str, Any]]) -> str:
        """Compact string describing one or more tool calls."""
        return format_tool_hint(tool_calls)

    @staticmethod
    async def _dispatch_progress(
        callback: Callable[[str], Any],
        content: str,
    ) -> None:
        """Dispatch progress update to sync or async callback."""
        outcome = callback(content)
        if inspect.isawaitable(outcome):
            await outcome

    @staticmethod
    def _normalize_args(raw_args: Any) -> Dict[str, Any]:
        return normalize_tool_arguments(raw_args)


__all__ = [
    "AgentToolExecutionMixin",
    "StreamTokenProgressTracker",
    "ThinkTagStreamParser",
    "ToolExecutionContext",
    "apply_reasoning_content",
    "build_default_llm_callable",
    "build_max_iterations_fallback_message",
    "build_tool_cycle_signature",
    "build_tool_only_fallback_answer",
    "build_unknown_tool_recovery_message",
    "can_skip_empty_final_repair",
    "compact_tool_result_for_llm",
    "evaluate_high_risk_block_reason",
    "execute_llm_cycle",
    "execute_tool_cycle",
    "extract_snapshot_media_path",
    "extract_think_tags",
    "extract_tool_calls_from_response",
    "extract_tool_result_preview",
    "extract_tool_result_preview_from_payload",
    "format_openai_tool_call",
    "format_tool_hint",
    "get_tool_execution_context",
    "handle_tool_calls_iteration",
    "has_explicit_high_risk_intent",
    "is_concurrency_safe_tool_call",
    "normalize_tool_arguments",
    "notify_text_tools_visualizer",
    "partition_tool_calls_for_execution",
    "repair_tool_arguments_for_execution",
    "reset_tool_execution_context",
    "resolve_empty_final_answer",
    "run_single_tool_call",
    "set_tool_execution_context",
    "strip_think_tags",
    "tool_execution_context",
    "tool_result_looks_user_ready",
]
