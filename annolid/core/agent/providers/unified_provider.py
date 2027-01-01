from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from annolid.utils.llm_settings import normalize_reasoning_effort
from annolid.utils.logger import logger

from .base import (
    LLMProvider,
    LLMResponse,
    ToolCallRequest,
    error_response_from_exception,
)
from .call_runtime import (
    sanitize_openai_messages,
    sanitize_provider_error,
    sanitize_tool_schemas,
)
from .model_capabilities import resolve_model_capabilities
from .openai_stream_utils import (
    apply_reasoning_effort,
    consume_openai_chat_stream,
    extract_openai_usage,
    extract_reasoning_from_obj,
    get_attr_or_key,
)
from .registry import find_by_model, find_by_name, find_gateway


class UnifiedLLMProvider(LLMProvider):
    """Compatibility adapter backed by OpenAI-compatible and Anthropic SDKs."""

    _runtime_logging_configured = False

    def __init__(
        self,
        *,
        provider_name: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        default_model: str,
        extra_headers: Optional[Dict[str, str]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.provider_name = str(provider_name or "").strip().lower() or None
        self.api_key = str(api_key or "").strip() or None
        self.api_base = str(api_base or "").strip() or None
        self.default_model = str(default_model)
        self.extra_headers = dict(extra_headers or {})
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self._openai_client: Any = None
        self._anthropic_client: Any = None

        self._gateway = find_gateway(
            provider_name=self.provider_name,
            api_key=self.api_key,
            api_base=self.api_base,
        )

    def get_default_model(self) -> str:
        return self.default_model

    def _provider_spec(self):
        return (
            self._gateway
            or find_by_name(self.provider_name or "")
            or find_by_model(self.default_model)
        )

    @staticmethod
    def _get_value(obj: Any, key: str, default: Any = None) -> Any:
        return get_attr_or_key(obj, key, default)

    def _resolve_model(self, model: str) -> str:
        model_name = str(model or self.default_model)

        # If the model looks like it has an explicit prefix, try to find that specific spec first
        model_spec = find_by_model(model_name) if "/" in model_name else None
        spec = model_spec or self._provider_spec() or find_by_model(model_name)
        if spec is None:
            return model_name

        if spec.strip_model_prefix and "/" in model_name:
            # Only strip the specific provider prefix if it matches
            prefixes_to_strip = [f"{spec.name}/", f"{spec.model_prefix}/"]
            for pfx in prefixes_to_strip:
                if model_name.startswith(pfx):
                    model_name = model_name[len(pfx) :]
                    break

        if spec.model_prefix:
            if not any(model_name.startswith(prefix) for prefix in spec.skip_prefixes):
                if not model_name.startswith(f"{spec.model_prefix}/"):
                    model_name = f"{spec.model_prefix}/{model_name}"
        return model_name

    def _apply_model_overrides(self, model: str, payload: Dict[str, Any]) -> None:
        spec = self._provider_spec() or find_by_model(model)
        if spec is None:
            return
        lowered = model.lower()
        for pattern, overrides in spec.model_overrides:
            if pattern in lowered:
                payload.update(dict(overrides))
                return

    @staticmethod
    def _sanitize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sanitize_openai_messages(messages)

    @classmethod
    def _to_openai_messages(
        cls, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Normalize messages to OpenAI-compatible shape."""
        sanitized = cls._sanitize_messages(messages)
        normalized: List[Dict[str, Any]] = []
        for msg in sanitized:
            clean = dict(msg)
            clean.pop("reasoning_content", None)
            normalized.append(clean)
        return normalized

    @staticmethod
    def _parse_tool_call_arguments(raw_args: Any) -> Dict[str, Any]:
        from annolid.core.agent.tool_call_utils import normalize_tool_arguments

        return normalize_tool_arguments(raw_args)

    def _resolved_provider_name(self, model: Optional[str] = None) -> str:
        # Respect explicit non-Anthropic gateways/providers (e.g. OpenRouter serving
        # `anthropic/claude-3.5-sonnet`) so gateway keys are never misrouted to the
        # native Anthropic SDK.
        if self._gateway is not None:
            return str(self._gateway.name)
        if self.provider_name and self.provider_name not in {"anthropic", "claude"}:
            spec = find_by_name(self.provider_name)
            return str(getattr(spec, "name", "") or self.provider_name)
        model_name = str(model or self.default_model or "")
        explicit = model_name.split("/", 1)[0].lower() if "/" in model_name else ""
        if explicit in {
            "anthropic",
            "claude",
        }:
            return "anthropic"
        spec = self._provider_spec() or find_by_model(model_name)
        return str(getattr(spec, "name", "") or "")

    def _ensure_openai_client(self) -> Any:
        if self._openai_client is not None:
            return self._openai_client
        try:
            from openai import AsyncOpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "openai package is required for UnifiedLLMProvider."
            ) from exc
        spec = self._provider_spec()
        resolved_base = self.api_base or (
            str(getattr(spec, "default_api_base", "") or "").strip() or None
            if spec is not None
            else None
        )
        self._openai_client = AsyncOpenAI(
            api_key=self.api_key or "no-key",
            base_url=resolved_base,
            default_headers=(dict(self.extra_headers) if self.extra_headers else None),
            max_retries=0,
        )
        return self._openai_client

    def _ensure_anthropic_client(self) -> Any:
        if self._anthropic_client is not None:
            return self._anthropic_client
        try:
            from anthropic import AsyncAnthropic  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "anthropic package is required for Anthropic models. "
                "Install with `pip install anthropic`."
            ) from exc
        kwargs: Dict[str, Any] = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["base_url"] = self.api_base
        if self.extra_headers:
            kwargs["default_headers"] = dict(self.extra_headers)
        kwargs["max_retries"] = 0
        self._anthropic_client = AsyncAnthropic(**kwargs)
        return self._anthropic_client

    @staticmethod
    def _strip_known_model_prefix(model_name: str, provider_name: str) -> str:
        prefix = f"{provider_name}/"
        if model_name.startswith(prefix):
            return model_name[len(prefix) :]
        return model_name

    def _convert_tools_for_anthropic(
        self, tools: Optional[List[Dict[str, Any]]]
    ) -> Optional[List[Dict[str, Any]]]:
        if not tools:
            return None
        converted: List[Dict[str, Any]] = []
        for tool in tools:
            fn = dict(tool.get("function") or tool)
            entry = {
                "name": str(fn.get("name") or ""),
                "input_schema": fn.get(
                    "parameters",
                    {"type": "object", "properties": {}},
                ),
            }
            description = fn.get("description")
            if description:
                entry["description"] = str(description)
            converted.append(entry)
        return converted

    @staticmethod
    def _convert_content_blocks_for_anthropic(
        content: Any,
    ) -> str | List[Dict[str, Any]]:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return json.dumps(content, ensure_ascii=False, default=str)

        blocks: List[Dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    blocks.append({"type": "text", "text": item})
                continue
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            if item_type == "text":
                text = str(item.get("text") or "")
                if text:
                    blocks.append({"type": "text", "text": text})
                continue
            if item_type == "image_url":
                image_obj = item.get("image_url")
                url = (
                    str(image_obj.get("url") or "").strip()
                    if isinstance(image_obj, dict)
                    else str(image_obj or "").strip()
                )
                if not url:
                    continue
                if url.startswith("data:") and ";base64," in url:
                    header, b64_data = url.split(";base64,", 1)
                    media_type = header[5:].strip() or "image/png"
                    if b64_data:
                        blocks.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": b64_data,
                                },
                            }
                        )
                elif url.startswith(("http://", "https://")):
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": url,
                            },
                        }
                    )
                continue
            if item_type in {"image", "document", "tool_use", "tool_result"}:
                blocks.append(dict(item))
        return blocks

    def _convert_messages_for_anthropic(
        self, messages: List[Dict[str, Any]]
    ) -> tuple[str, List[Dict[str, Any]]]:
        system_parts: List[str] = []
        converted: List[Dict[str, Any]] = []

        for msg in self._sanitize_messages(messages):
            role = str(msg.get("role") or "")
            content = msg.get("content")
            if role == "system":
                if isinstance(content, str):
                    if content.strip():
                        system_parts.append(content)
                elif content is not None:
                    system_parts.append(str(content))
                continue

            if role == "tool":
                tool_content = self._convert_content_blocks_for_anthropic(content)
                if isinstance(tool_content, list) and not tool_content:
                    tool_content = ""
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": str(msg.get("tool_call_id") or ""),
                                "content": tool_content,
                            }
                        ],
                    }
                )
                continue

            if role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if isinstance(content, str) and content:
                    blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    converted_blocks = self._convert_content_blocks_for_anthropic(
                        content
                    )
                    if isinstance(converted_blocks, list):
                        blocks.extend(converted_blocks)
                for idx, tc in enumerate(list(msg.get("tool_calls") or [])):
                    fn = dict(tc.get("function") or {})
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "name": str(fn.get("name") or ""),
                            "input": self._parse_tool_call_arguments(
                                fn.get("arguments", "{}")
                            ),
                        }
                    )
                if not blocks:
                    # Anthropic rejects empty assistant text blocks; skip no-op turns.
                    continue
                converted.append(
                    {
                        "role": "assistant",
                        "content": blocks,
                    }
                )
                continue

            user_content = self._convert_content_blocks_for_anthropic(content)
            if isinstance(user_content, list) and not user_content:
                user_content = ""
            converted.append(
                {
                    "role": "user",
                    "content": user_content,
                }
            )

        merged: List[Dict[str, Any]] = []
        for msg in converted:
            if merged and merged[-1]["role"] == msg["role"]:
                prev = merged[-1]["content"]
                curr = msg["content"]
                if isinstance(prev, str):
                    prev = [{"type": "text", "text": prev}] if prev else []
                else:
                    prev = list(prev)
                if isinstance(curr, str):
                    curr = [{"type": "text", "text": curr}] if curr else []
                if isinstance(curr, list):
                    prev.extend(curr)
                merged[-1]["content"] = prev or ""
            else:
                merged.append(msg)

        if not merged or merged[0]["role"] != "user":
            merged.insert(0, {"role": "user", "content": "Continue."})

        return "\n\n".join([text for text in system_parts if text]).strip(), merged

    def _parse_anthropic_response(self, completion: Any) -> LLMResponse:
        content_blocks = list(self._get_value(completion, "content", []) or [])
        text_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_calls: List[ToolCallRequest] = []
        for idx, block in enumerate(content_blocks):
            b_type = str(self._get_value(block, "type", "") or "")
            if b_type == "text":
                text = str(self._get_value(block, "text", "") or "")
                if text:
                    text_chunks.append(text)
            elif b_type == "thinking":
                reasoning = str(self._get_value(block, "thinking", "") or "")
                if reasoning:
                    reasoning_chunks.append(reasoning)
            elif b_type == "tool_use":
                tool_calls.append(
                    ToolCallRequest(
                        id=str(self._get_value(block, "id", "") or f"call_{idx}"),
                        name=str(self._get_value(block, "name", "")),
                        arguments=dict(self._get_value(block, "input", {}) or {}),
                    )
                )

        usage_obj = self._get_value(completion, "usage", None)
        usage: Dict[str, int] = {}
        if usage_obj is not None:
            input_tokens = int(self._get_value(usage_obj, "input_tokens", 0) or 0)
            output_tokens = int(self._get_value(usage_obj, "output_tokens", 0) or 0)
            usage = {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            cache_read = int(
                self._get_value(usage_obj, "cache_read_input_tokens", 0) or 0
            )
            if cache_read > 0:
                usage["cached_tokens"] = cache_read
            cache_create = int(
                self._get_value(usage_obj, "cache_creation_input_tokens", 0) or 0
            )
            if cache_create > 0:
                usage["cache_creation_tokens"] = cache_create

        return LLMResponse(
            content="".join(text_chunks),
            tool_calls=tool_calls,
            finish_reason=str(
                self._get_value(completion, "stop_reason", "stop") or "stop"
            ),
            usage=usage,
            reasoning_content="".join(reasoning_chunks) if reasoning_chunks else None,
        )

    async def _chat_openai_compat(
        self,
        *,
        resolved_model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: Optional[float],
        timeout_seconds: Optional[float],
        on_token: Optional[Callable[[str], None]],
    ) -> LLMResponse:
        client = self._ensure_openai_client()
        provider_name = self._resolved_provider_name(resolved_model)
        caps = resolve_model_capabilities(
            provider=provider_name,
            model=resolved_model,
        )
        payload: Dict[str, Any] = {
            "model": resolved_model,
            "messages": self._to_openai_messages(list(messages)),
            "max_tokens": int(max_tokens),
        }
        if temperature is not None and caps.supports_temperature:
            payload["temperature"] = float(temperature)
        apply_reasoning_effort(
            payload,
            reasoning_effort=self.reasoning_effort,
            provider_name=provider_name,
            model=resolved_model,
        )
        if timeout_seconds is not None:
            payload["timeout"] = float(timeout_seconds)
        self._apply_model_overrides(resolved_model, payload)
        should_stream = bool(on_token)
        if tools:
            payload["tools"] = sanitize_tool_schemas(list(tools))
            payload["tool_choice"] = "auto"

        if should_stream:
            payload["stream"] = True
            if caps.supports_stream_usage:
                payload["stream_options"] = {"include_usage": True}
            stream = await client.chat.completions.create(**payload)
            return await consume_openai_chat_stream(
                stream,
                on_token=on_token,
                parse_arguments=self._parse_tool_call_arguments,
            )

        completion = await client.chat.completions.create(**payload)
        return self._parse_response(completion)

    @staticmethod
    def _anthropic_thinking_budget(effort: str, max_tokens: int) -> Optional[int]:
        budgets = {
            "minimal": 1024,
            "low": 2048,
            "medium": 4096,
            "high": 8192,
            "xhigh": 16384,
        }
        target = budgets.get(str(effort or "").strip().lower())
        if target is None:
            return None
        if max_tokens <= 1024:
            return None
        return min(target, max(1024, int(max_tokens) - 256))

    async def _chat_anthropic(
        self,
        *,
        resolved_model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: Optional[float],
        timeout_seconds: Optional[float],
        on_token: Optional[Callable[[str], None]],
    ) -> LLMResponse:
        client = self._ensure_anthropic_client()
        system_text, anthropic_messages = self._convert_messages_for_anthropic(messages)
        stripped_model = self._strip_known_model_prefix(resolved_model, "anthropic")
        stripped_model = self._strip_known_model_prefix(stripped_model, "claude")
        caps = resolve_model_capabilities(
            provider="anthropic",
            model=stripped_model,
        )
        thinking_budget = (
            self._anthropic_thinking_budget(self.reasoning_effort, int(max_tokens))
            if caps.reasoning_mode == "anthropic_thinking"
            else None
        )
        payload: Dict[str, Any] = {
            "model": stripped_model,
            "messages": anthropic_messages,
            "max_tokens": int(max_tokens),
        }
        if system_text:
            payload["system"] = system_text
        if thinking_budget is not None:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_budget,
            }
        elif temperature is not None:
            payload["temperature"] = float(temperature)
        if timeout_seconds is not None:
            payload["timeout"] = float(timeout_seconds)
        converted_tools = self._convert_tools_for_anthropic(tools)
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = {"type": "auto"}
        if on_token is not None:
            stream_payload = dict(payload)
            stream_payload["stream"] = True
            try:
                stream_or_completion = await client.messages.create(**stream_payload)
            except TypeError:
                stream_or_completion = await client.messages.create(**payload)
            if hasattr(stream_or_completion, "__aiter__"):
                return await self._consume_anthropic_stream(
                    stream_or_completion,
                    on_token=on_token,
                )
            response = self._parse_anthropic_response(stream_or_completion)
            if response.reasoning_content:
                on_token(f"<think>{response.reasoning_content}</think>")
            if response.content:
                on_token(response.content)
            return response

        completion = await client.messages.create(**payload)
        return self._parse_anthropic_response(completion)

    async def _consume_anthropic_stream(
        self,
        stream: Any,
        *,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        """Consume Anthropic Messages SSE stream events, emitting thinking and text live."""
        text_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_blocks: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        input_tokens = 0
        output_tokens = 0
        cache_read = 0
        cache_create = 0

        async for event in stream:
            ev_type = str(self._get_value(event, "type", "") or "").strip()
            if ev_type == "message_start":
                msg_obj = self._get_value(event, "message", None)
                usage_obj = self._get_value(msg_obj, "usage", None)
                if usage_obj is not None:
                    input_tokens = int(
                        self._get_value(usage_obj, "input_tokens", input_tokens) or 0
                    )
                    output_tokens = int(
                        self._get_value(usage_obj, "output_tokens", output_tokens) or 0
                    )
                    cache_read = int(
                        self._get_value(
                            usage_obj, "cache_read_input_tokens", cache_read
                        )
                        or 0
                    )
                    cache_create = int(
                        self._get_value(
                            usage_obj, "cache_creation_input_tokens", cache_create
                        )
                        or 0
                    )
            elif ev_type == "content_block_start":
                raw_idx = self._get_value(event, "index", len(tool_blocks))
                idx = int(raw_idx) if isinstance(raw_idx, int) else len(tool_blocks)
                block = self._get_value(event, "content_block", None)
                b_type = str(self._get_value(block, "type", "") or "").strip()
                if b_type == "thinking":
                    initial = str(self._get_value(block, "thinking", "") or "")
                    if initial:
                        reasoning_chunks.append(initial)
                        if on_token is not None:
                            on_token(f"<think>{initial}</think>")
                elif b_type == "text":
                    initial = str(self._get_value(block, "text", "") or "")
                    if initial:
                        text_chunks.append(initial)
                        if on_token is not None:
                            on_token(initial)
                elif b_type == "tool_use":
                    initial_input = self._get_value(block, "input", None)
                    tool_blocks[idx] = {
                        "id": str(self._get_value(block, "id", "") or f"call_{idx}"),
                        "name": str(self._get_value(block, "name", "") or ""),
                        "input": dict(initial_input)
                        if isinstance(initial_input, dict)
                        else {},
                        "json_parts": [],
                    }
            elif ev_type == "content_block_delta":
                raw_idx = self._get_value(event, "index", 0)
                idx = int(raw_idx) if isinstance(raw_idx, int) else 0
                delta = self._get_value(event, "delta", None)
                d_type = str(self._get_value(delta, "type", "") or "").strip()
                if d_type == "thinking_delta":
                    thinking_piece = str(self._get_value(delta, "thinking", "") or "")
                    if thinking_piece:
                        reasoning_chunks.append(thinking_piece)
                        if on_token is not None:
                            on_token(f"<think>{thinking_piece}</think>")
                elif d_type == "text_delta":
                    text_piece = str(self._get_value(delta, "text", "") or "")
                    if text_piece:
                        text_chunks.append(text_piece)
                        if on_token is not None:
                            on_token(text_piece)
                elif d_type == "input_json_delta":
                    partial_json = str(self._get_value(delta, "partial_json", "") or "")
                    if partial_json and idx in tool_blocks:
                        tool_blocks[idx]["json_parts"].append(partial_json)
            elif ev_type == "message_delta":
                delta = self._get_value(event, "delta", None)
                stop_reason = self._get_value(delta, "stop_reason", None)
                if stop_reason:
                    finish_reason = str(stop_reason)
                usage_obj = self._get_value(event, "usage", None)
                if usage_obj is not None:
                    out_val = self._get_value(usage_obj, "output_tokens", None)
                    if out_val is not None:
                        output_tokens = int(out_val or 0)

        tool_calls: List[ToolCallRequest] = []
        for pos, idx in enumerate(sorted(tool_blocks)):
            entry = tool_blocks[idx]
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            raw_json = "".join(entry.get("json_parts") or [])
            args = (
                self._parse_tool_call_arguments(raw_json)
                if raw_json.strip()
                else dict(entry.get("input") or {})
            )
            tool_calls.append(
                ToolCallRequest(
                    id=str(entry.get("id") or f"call_{pos}"),
                    name=name,
                    arguments=args,
                )
            )

        usage: Dict[str, int] = {}
        if input_tokens or output_tokens or cache_read or cache_create:
            usage = {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            if cache_read > 0:
                usage["cached_tokens"] = cache_read
            if cache_create > 0:
                usage["cache_creation_tokens"] = cache_create

        return LLMResponse(
            content="".join(text_chunks),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content="".join(reasoning_chunks) if reasoning_chunks else None,
        )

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
        resolved_model = self._resolve_model(model or self.default_model)
        try:
            provider_name = self._resolved_provider_name(resolved_model)
            if provider_name == "anthropic":
                return await self._chat_anthropic(
                    resolved_model=resolved_model,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    on_token=on_token,
                )
            return await self._chat_openai_compat(
                resolved_model=resolved_model,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                on_token=on_token,
            )
        except Exception as exc:
            return error_response_from_exception(
                exc,
                prefix=(
                    "Error calling "
                    f"{self._resolved_provider_name(resolved_model) or 'provider'}:"
                    f"{resolved_model}"
                ),
            )

    @classmethod
    def _configure_runtime_logging(cls, module: Any) -> None:
        """
        Compatibility shim kept for existing tests and legacy call sites.
        """
        module.suppress_debug_info = True
        module.drop_params = True
        if hasattr(module, "set_verbose"):
            try:
                module.set_verbose = False
            except Exception as exc:
                logger.debug(
                    "Failed to disable provider runtime verbosity: %s",
                    sanitize_provider_error(exc),
                )
        if cls._runtime_logging_configured:
            return
        cls._runtime_logging_configured = True

    def _parse_response(self, completion: Any) -> LLMResponse:
        choices = self._get_value(completion, "choices", None)
        if not choices:
            return LLMResponse(
                content="Model provider returned no response choices.",
                finish_reason="error",
                usage={},
                error_kind="empty",
                error_should_retry=True,
            )
        choice = choices[0]
        message = self._get_value(choice, "message", None)
        if message is None:
            return LLMResponse(
                content="Model provider returned a choice without a message.",
                finish_reason="error",
                usage={},
                error_kind="empty",
                error_should_retry=True,
            )

        tool_calls: List[ToolCallRequest] = []
        for idx, tc in enumerate(
            list(self._get_value(message, "tool_calls", None) or [])
        ):
            fn = self._get_value(tc, "function", None)
            raw_args = self._get_value(fn, "arguments", "{}")
            args = self._parse_tool_call_arguments(raw_args)
            tool_calls.append(
                ToolCallRequest(
                    id=str(self._get_value(tc, "id", "") or f"call_{idx}"),
                    name=str(self._get_value(fn, "name", "")),
                    arguments=args,
                )
            )

        usage = extract_openai_usage(self._get_value(completion, "usage", None))

        content = str(self._get_value(message, "content", "") or "")
        finish_reason = str(self._get_value(choice, "finish_reason", "stop") or "stop")
        reasoning_content = extract_reasoning_from_obj(message) or None
        if (
            not content
            and not tool_calls
            and not reasoning_content
            and finish_reason == "stop"
        ):
            return LLMResponse(
                content="Model provider returned an empty response.",
                finish_reason="error",
                usage=usage,
                error_kind="empty",
                error_should_retry=True,
            )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content=reasoning_content,
        )

    async def close(self) -> None:
        """Best-effort shutdown for underlying async clients."""
        clients = [self._openai_client, self._anthropic_client]
        self._openai_client = None
        self._anthropic_client = None
        for client in clients:
            if client is None:
                continue
            close_fn = getattr(client, "aclose", None)
            if callable(close_fn):
                try:
                    result = close_fn()
                    if hasattr(result, "__await__"):
                        await result
                except Exception as exc:
                    logger.debug(
                        "Failed to close OpenAI client cleanly: %s",
                        sanitize_provider_error(exc),
                    )
                    continue
                continue
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    result = close_fn()
                    if hasattr(result, "__await__"):
                        await result
                except Exception as exc:
                    logger.debug(
                        "Failed to close provider client cleanly: %s",
                        sanitize_provider_error(exc),
                    )
                    continue
