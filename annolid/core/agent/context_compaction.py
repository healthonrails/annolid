from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class ContextCompactionDecision:
    messages: Sequence[Dict[str, Any]]
    trimmed_count: int = 0
    skipped_due_to_active_tasks: bool = False
    trimmed_chars: int = 0
    masked_observations: int = 0


def _estimate_message_chars(message: Mapping[str, Any]) -> int:
    """Estimate serialized prompt characters contributed by a single message."""
    total = 0
    content = message.get("content")
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, Sequence):
        for part in content:
            if isinstance(part, Mapping):
                part_type = str(part.get("type") or "").strip().lower()
                if part_type == "image_url":
                    total += 128
                else:
                    total += len(str(part.get("text") or part))
            else:
                total += len(str(part))
    elif content is not None:
        total += len(str(content))
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
        for call in tool_calls:
            if isinstance(call, Mapping):
                fn = call.get("function")
                if isinstance(fn, Mapping):
                    total += len(str(fn.get("name") or ""))
                    total += len(str(fn.get("arguments") or ""))
                else:
                    total += len(str(call))
            else:
                total += len(str(call))
    name = message.get("name")
    if name:
        total += len(str(name))
    return total


def _assistant_tool_call_ids(message: Mapping[str, Any]) -> List[str]:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    ids: List[str] = []
    for call in tool_calls:
        if isinstance(call, Mapping):
            ids.append(str(call.get("id") or "").strip())
    return ids


def has_unresolved_tool_tasks(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if any assistant tool_call lacks a matching tool result message."""
    pending_counts: Dict[str, int] = {}
    pending_idless = 0
    for message in messages:
        role = str(message.get("role") or "").strip().lower()
        if role == "assistant":
            call_ids = _assistant_tool_call_ids(message)
            for call_id in call_ids:
                if call_id:
                    pending_counts[call_id] = pending_counts.get(call_id, 0) + 1
                else:
                    pending_idless += 1
            continue
        if role == "tool":
            tool_call_id = str(message.get("tool_call_id") or "").strip()
            if tool_call_id and pending_counts.get(tool_call_id, 0) > 0:
                pending_counts[tool_call_id] -= 1
                if pending_counts[tool_call_id] <= 0:
                    pending_counts.pop(tool_call_id, None)
            elif not tool_call_id and pending_idless > 0:
                pending_idless -= 1
    return bool(pending_counts) or pending_idless > 0


def _drop_orphaned_tool_indices(
    materialized: Sequence[Mapping[str, Any]],
    kept_non_system: List[int],
) -> List[int]:
    """Ensure compacted history has balanced assistant(tool_calls) <-> tool pairs.

    OpenAI, Anthropic, and Codex APIs reject BOTH:
    - a `tool` result without its originating `assistant(tool_calls)` message, AND
    - an `assistant(tool_calls)` message whose required `tool` result(s) are missing.
    """
    if not kept_non_system:
        return []

    # Drop any leading `tool` messages whose parent assistant message was trimmed.
    trimmed = list(kept_non_system)
    while trimmed:
        first_role = str(materialized[trimmed[0]].get("role") or "").strip().lower()
        if first_role != "tool":
            break
        trimmed.pop(0)

    if not trimmed:
        return []

    # Pass 1: Drop any `tool` message whose tool_call_id has no preceding kept assistant call.
    seen_assistant_call_ids: set[str] = set()
    saw_assistant_with_calls = False
    cleaned: List[int] = []
    for idx in trimmed:
        msg = materialized[idx]
        role = str(msg.get("role") or "").strip().lower()
        if role == "assistant":
            call_ids = _assistant_tool_call_ids(msg)
            if call_ids:
                saw_assistant_with_calls = True
                for call_id in call_ids:
                    if call_id:
                        seen_assistant_call_ids.add(call_id)
            cleaned.append(idx)
            continue
        if role == "tool":
            call_id = str(msg.get("tool_call_id") or "").strip()
            if call_id:
                if call_id not in seen_assistant_call_ids:
                    continue
            elif not saw_assistant_with_calls:
                continue
            cleaned.append(idx)
            continue
        cleaned.append(idx)

    # Pass 2: Drop any dangling `assistant(tool_calls)` whose matching `tool`
    # responses are not all present later in `cleaned`, then prune any tools that
    # belonged to dropped assistant messages.
    if not cleaned:
        return []
    available_tool_ids: set[str] = set()
    has_any_idless_tool = False
    for idx in cleaned:
        msg = materialized[idx]
        if str(msg.get("role") or "").strip().lower() == "tool":
            cid = str(msg.get("tool_call_id") or "").strip()
            if cid:
                available_tool_ids.add(cid)
            else:
                has_any_idless_tool = True

    dropped_assistant_call_ids: set[str] = set()
    balanced: List[int] = []
    for idx in cleaned:
        msg = materialized[idx]
        role = str(msg.get("role") or "").strip().lower()
        if role == "assistant":
            call_ids = _assistant_tool_call_ids(msg)
            if call_ids:
                missing = any(
                    (cid and cid not in available_tool_ids)
                    or (not cid and not has_any_idless_tool)
                    for cid in call_ids
                )
                if missing:
                    for cid in call_ids:
                        if cid:
                            dropped_assistant_call_ids.add(cid)
                    continue
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "").strip()
            if cid and cid in dropped_assistant_call_ids:
                continue
        balanced.append(idx)

    return balanced


def _mask_older_tool_observations(
    materialized: List[Dict[str, Any]],
    kept_non_system: Sequence[int],
    *,
    preserve_recent_non_system: int = 4,
    min_mask_chars: int = 1200,
    preview_chars: int = 240,
) -> int:
    """Replace verbose older tool outputs with compact stubs to save context budget."""
    if len(kept_non_system) <= preserve_recent_non_system:
        return 0
    protected = set(kept_non_system[-preserve_recent_non_system:])
    masked_count = 0
    for idx in kept_non_system:
        if idx in protected:
            continue
        msg = materialized[idx]
        if str(msg.get("role") or "").strip().lower() != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or len(content) < min_mask_chars:
            continue
        if content.startswith("[Earlier tool observation masked"):
            continue
        tool_name = str(msg.get("name") or "tool").strip()
        preview = " ".join(content[:preview_chars].split())
        msg["content"] = (
            f"[Earlier tool observation masked: tool={tool_name}, "
            f"original_chars={len(content)}] Preview: {preview}..."
        )
        masked_count += 1
    return masked_count


def plan_context_compaction(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_messages: int = 48,
    max_non_system_messages: int = 36,
    max_chars: int | None = None,
) -> ContextCompactionDecision:
    """Trim older non-system messages while keeping system prompts and tool pairs intact."""
    materialized = [dict(msg) for msg in messages]
    total_count = len(materialized)
    max_total = max(1, int(max_messages))
    max_non_system = max(1, int(max_non_system_messages))
    char_limit = (
        max(1, int(max_chars)) if max_chars is not None and int(max_chars) > 0 else None
    )
    msg_chars = [_estimate_message_chars(msg) for msg in materialized]
    total_chars = sum(msg_chars)

    if total_count <= max_total and (char_limit is None or total_chars <= char_limit):
        return ContextCompactionDecision(
            messages=materialized, trimmed_count=0, trimmed_chars=0
        )
    if has_unresolved_tool_tasks(materialized):
        # Do not compact while there are unresolved assistant->tool links.
        return ContextCompactionDecision(
            messages=materialized,
            trimmed_count=0,
            skipped_due_to_active_tasks=True,
            trimmed_chars=0,
        )

    system_indices = [
        idx
        for idx, msg in enumerate(materialized)
        if str(msg.get("role") or "").strip().lower() == "system"
    ]
    system_set = set(system_indices)
    non_system_indices = [idx for idx in range(total_count) if idx not in system_set]
    kept_non_system = non_system_indices[-max_non_system:]

    system_budget = max(0, max_total - len(kept_non_system))
    kept_system: List[int] = []
    if system_indices and system_budget > 0:
        if len(system_indices) <= system_budget:
            kept_system = list(system_indices)
        elif system_budget == 1:
            kept_system = [system_indices[0]]
        else:
            first = system_indices[0]
            tail = system_indices[-(system_budget - 1) :]
            kept_system = [first] + [idx for idx in tail if idx != first]
    elif system_indices and max_total > 1:
        # Preserve the first system message when possible, then keep newest context.
        kept_system = [system_indices[0]]
        kept_non_system = kept_non_system[-(max_total - 1) :]
    elif system_indices and max_total == 1:
        kept_system = [system_indices[0]]
        kept_non_system = []
    elif len(kept_non_system) > max_total:
        kept_non_system = kept_non_system[-max_total:]

    kept_non_system = _drop_orphaned_tool_indices(materialized, kept_non_system)
    masked_observations = 0
    if char_limit is not None and len(kept_non_system) > 1:
        system_chars = sum(msg_chars[idx] for idx in kept_system)
        if system_chars + sum(msg_chars[idx] for idx in kept_non_system) > char_limit:
            # First pass: mask verbose older tool outputs while preserving turn skeleton.
            masked_observations = _mask_older_tool_observations(
                materialized, kept_non_system
            )
            if masked_observations > 0:
                msg_chars = [_estimate_message_chars(msg) for msg in materialized]
        while len(kept_non_system) > 1 and (
            system_chars + sum(msg_chars[idx] for idx in kept_non_system) > char_limit
        ):
            kept_non_system.pop(0)
            kept_non_system = _drop_orphaned_tool_indices(materialized, kept_non_system)
            if not kept_non_system:
                break

    if not kept_non_system and non_system_indices and max_total > len(kept_system):
        # Fallback: keep the most recent valid non-tool message WITHOUT dangling tool_calls
        # so OpenAI/Anthropic/Codex APIs never reject the compacted payload with HTTP 400.
        for idx in reversed(non_system_indices):
            msg = materialized[idx]
            role = str(msg.get("role") or "").strip().lower()
            if role == "tool":
                continue
            if role == "assistant" and _assistant_tool_call_ids(msg):
                continue
            kept_non_system = [idx]
            break

    kept_indices = sorted(set(kept_system + kept_non_system))
    compacted = [materialized[idx] for idx in kept_indices]
    if len(compacted) > max_total:
        compacted = compacted[-max_total:]
        final_system_indices = [
            idx
            for idx, msg in enumerate(compacted)
            if str(msg.get("role") or "").strip().lower() == "system"
        ]
        final_system_set = set(final_system_indices)
        final_non_system = _drop_orphaned_tool_indices(
            compacted,
            [idx for idx in range(len(compacted)) if idx not in final_system_set],
        )
        compacted = [
            compacted[idx]
            for idx in sorted(set(final_system_indices + final_non_system))
        ]
    trimmed = max(0, total_count - len(compacted))
    compacted_chars = sum(_estimate_message_chars(msg) for msg in compacted)
    trimmed_chars = max(0, total_chars - compacted_chars)
    return ContextCompactionDecision(
        messages=compacted,
        trimmed_count=trimmed,
        skipped_due_to_active_tasks=False,
        trimmed_chars=trimmed_chars,
        masked_observations=masked_observations,
    )


__all__ = [
    "ContextCompactionDecision",
    "has_unresolved_tool_tasks",
    "plan_context_compaction",
]
