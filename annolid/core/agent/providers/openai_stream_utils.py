"""Shared OpenAI-compatible streaming and request normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from annolid.utils.llm_settings import normalize_reasoning_effort

from ..tool_call_utils import normalize_tool_arguments
from .base import LLMResponse, ToolCallRequest
from .model_capabilities import resolve_model_capabilities

NON_REASONING_EFFORT_PROVIDERS: frozenset[str] = frozenset(
    {
        "ollama",
        "vllm",
        "lmstudio",
    }
)


def get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from either a dict-like mapping or an SDK response object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def supports_reasoning_effort(provider_name: str) -> bool:
    """Return True if an OpenAI-compatible provider accepts ``reasoning_effort``."""
    normalized = str(provider_name or "").strip().lower()
    return normalized not in NON_REASONING_EFFORT_PROVIDERS


def apply_reasoning_effort(
    payload: Dict[str, Any],
    *,
    reasoning_effort: Any,
    provider_name: str,
    model: str = "",
) -> str:
    """Normalize and attach model-compatible ``reasoning_effort`` to payload."""
    normalized = normalize_reasoning_effort(reasoning_effort)
    if not normalized or not supports_reasoning_effort(provider_name):
        return ""
    if model:
        caps = resolve_model_capabilities(provider=provider_name, model=model)
        if caps.reasoning_mode in {"none", "always_on", "ollama_think"}:
            return ""
        if caps.reasoning_mode == "effort_xai_low_high":
            if normalized in {"none"}:
                return ""
            mapped = "low" if normalized in {"minimal", "low"} else "high"
            payload["reasoning_effort"] = mapped
            return mapped
    payload["reasoning_effort"] = normalized
    return normalized


def extract_reasoning_from_obj(obj: Any) -> str:
    """Extract reasoning/thinking text from an OpenAI-compatible delta or message.

    Checks ``reasoning_content`` (DeepSeek/xAI/vLLM), ``reasoning`` (OpenRouter),
    ``thinking`` (Ollama/proxy servers), and ``reasoning_details`` (OpenRouter
    structured reasoning blocks) in priority order to avoid double-counting.
    """
    if obj is None:
        return ""
    for field_name in ("reasoning_content", "reasoning", "thinking"):
        val = get_attr_or_key(obj, field_name, None)
        if isinstance(val, str) and val:
            return val
        if isinstance(val, dict):
            nested = val.get("text") or val.get("summary") or val.get("thinking")
            if isinstance(nested, str) and nested:
                return nested
    details = get_attr_or_key(obj, "reasoning_details", None)
    if isinstance(details, (list, tuple)):
        parts: List[str] = []
        for item in details:
            if isinstance(item, str) and item:
                parts.append(item)
                continue
            text = (
                get_attr_or_key(item, "text", None)
                or get_attr_or_key(item, "summary", None)
                or get_attr_or_key(item, "thinking", None)
            )
            if isinstance(text, str) and text:
                parts.append(text)
        if parts:
            return "".join(parts)
    return ""


def extract_openai_usage(usage_obj: Any) -> Dict[str, int]:
    """Normalize an OpenAI-compatible usage payload to an integer token dict."""
    if usage_obj is None:
        return {}
    out: Dict[str, int] = {
        "prompt_tokens": int(get_attr_or_key(usage_obj, "prompt_tokens", 0) or 0),
        "completion_tokens": int(
            get_attr_or_key(usage_obj, "completion_tokens", 0) or 0
        ),
        "total_tokens": int(get_attr_or_key(usage_obj, "total_tokens", 0) or 0),
    }
    prompt_details = get_attr_or_key(usage_obj, "prompt_tokens_details", None)
    if prompt_details is not None:
        cached = int(get_attr_or_key(prompt_details, "cached_tokens", 0) or 0)
        if cached > 0:
            out["cached_tokens"] = cached
    completion_details = get_attr_or_key(usage_obj, "completion_tokens_details", None)
    if completion_details is not None:
        reasoning_tokens = int(
            get_attr_or_key(completion_details, "reasoning_tokens", 0) or 0
        )
        if reasoning_tokens > 0:
            out["reasoning_tokens"] = reasoning_tokens
    return out


def accumulate_tool_call_deltas(
    streamed_tool_calls: Dict[int, Dict[str, Any]],
    delta_tool_calls: Any,
) -> None:
    """Merge incremental OpenAI ``delta.tool_calls`` fragments into indexed slots."""
    if not isinstance(delta_tool_calls, (list, tuple)):
        return
    for fallback_idx, tc_delta in enumerate(delta_tool_calls):
        raw_idx = get_attr_or_key(tc_delta, "index", None)
        slot = (
            int(raw_idx)
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
            else fallback_idx
        )
        entry = streamed_tool_calls.setdefault(
            slot,
            {"id": "", "name": "", "arguments": []},
        )
        tc_id = str(get_attr_or_key(tc_delta, "id", "") or "").strip()
        if tc_id:
            entry["id"] = tc_id
        fn_delta = get_attr_or_key(tc_delta, "function", None)
        if fn_delta is not None:
            fn_name = str(get_attr_or_key(fn_delta, "name", "") or "").strip()
            if fn_name:
                entry["name"] = fn_name
            fn_args = get_attr_or_key(fn_delta, "arguments", None)
            if isinstance(fn_args, str) and fn_args:
                entry["arguments"].append(fn_args)


def finalize_streamed_tool_calls(
    streamed_tool_calls: Dict[int, Dict[str, Any]],
    *,
    parse_arguments: Callable[[Any], Dict[str, Any]] = normalize_tool_arguments,
) -> List[ToolCallRequest]:
    """Convert accumulated stream tool-call slots into ``ToolCallRequest`` items."""
    parsed: List[ToolCallRequest] = []
    for idx, slot in enumerate(sorted(streamed_tool_calls)):
        entry = streamed_tool_calls[slot]
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        raw_args_str = "".join(entry.get("arguments") or [])
        parsed.append(
            ToolCallRequest(
                id=str(entry.get("id") or f"call_{idx}"),
                name=name,
                arguments=parse_arguments(raw_args_str),
            )
        )
    return parsed


@dataclass
class OpenAIStreamAccumulator:
    """Stateful accumulator for OpenAI-compatible streamed chat completions."""

    content_chunks: List[str] = field(default_factory=list)
    reasoning_chunks: List[str] = field(default_factory=list)
    tool_calls: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    finish_reason: str = "stop"
    usage: Dict[str, int] = field(default_factory=dict)

    def process_chunk(
        self,
        chunk: Any,
        *,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> None:
        chunk_usage = get_attr_or_key(chunk, "usage", None)
        if chunk_usage:
            self.usage = extract_openai_usage(chunk_usage)

        choices = get_attr_or_key(chunk, "choices", None)
        if not choices:
            return

        first_choice = choices[0]
        delta = get_attr_or_key(first_choice, "delta", None)
        content = str(get_attr_or_key(delta, "content", "") or "")
        # Support DeepSeek/xAI/vLLM (`reasoning_content`), OpenRouter (`reasoning`
        # or `reasoning_details`), and Ollama/proxy (`thinking`).
        reasoning = extract_reasoning_from_obj(delta)

        if reasoning:
            if on_token is not None:
                on_token(f"<think>{reasoning}</think>")
            self.reasoning_chunks.append(reasoning)

        if content:
            if on_token is not None:
                on_token(content)
            self.content_chunks.append(content)

        accumulate_tool_call_deltas(
            self.tool_calls,
            get_attr_or_key(delta, "tool_calls", None),
        )

        chunk_finish = get_attr_or_key(first_choice, "finish_reason", None)
        if chunk_finish:
            self.finish_reason = str(chunk_finish)

    def to_response(
        self,
        *,
        parse_arguments: Callable[[Any], Dict[str, Any]] = normalize_tool_arguments,
    ) -> LLMResponse:
        parsed_tool_calls = finalize_streamed_tool_calls(
            self.tool_calls,
            parse_arguments=parse_arguments,
        )
        content_text = "".join(self.content_chunks)
        reasoning_text = (
            "".join(self.reasoning_chunks) if self.reasoning_chunks else None
        )
        if (
            not content_text
            and not parsed_tool_calls
            and not reasoning_text
            and self.finish_reason == "stop"
        ):
            return LLMResponse(
                content="Model provider returned an empty streamed response.",
                finish_reason="error",
                usage=self.usage,
                error_kind="empty",
                error_should_retry=True,
            )
        return LLMResponse(
            content=content_text,
            tool_calls=parsed_tool_calls,
            finish_reason=self.finish_reason,
            usage=self.usage,
            reasoning_content=reasoning_text,
        )


async def consume_openai_chat_stream(
    stream: Any,
    *,
    on_token: Optional[Callable[[str], None]] = None,
    parse_arguments: Callable[[Any], Dict[str, Any]] = normalize_tool_arguments,
) -> LLMResponse:
    """Consume an async OpenAI-compatible chat completion stream into an LLMResponse."""
    accumulator = OpenAIStreamAccumulator()
    async for chunk in stream:
        accumulator.process_chunk(chunk, on_token=on_token)
    return accumulator.to_response(parse_arguments=parse_arguments)


__all__ = [
    "NON_REASONING_EFFORT_PROVIDERS",
    "OpenAIStreamAccumulator",
    "accumulate_tool_call_deltas",
    "apply_reasoning_effort",
    "consume_openai_chat_stream",
    "extract_openai_usage",
    "extract_reasoning_from_obj",
    "finalize_streamed_tool_calls",
    "get_attr_or_key",
    "supports_reasoning_effort",
]
