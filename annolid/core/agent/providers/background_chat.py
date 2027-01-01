from __future__ import annotations

import asyncio
import base64
import contextlib
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import importlib
import inspect
import mimetypes
import os
import shutil
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from threading import Event as ThreadEvent

from annolid.utils.llm_settings import (
    DEFAULT_GEMINI_OPENAI_BASE_URL,
    LLMConfig,
    normalize_reasoning_effort,
    provider_definitions,
    provider_kind,
)
from annolid.utils.logger import logger

from ..stream_progress import ThinkTagStreamParser, split_thinking_and_answer
from ..tool_call_utils import sanitize_tool_call_requests, tool_names_from_schemas
from .base import LLMProvider, raise_for_error_response
from .call_runtime import sanitize_provider_error
from .ollama_runtime import is_tool_support_error, stream_ollama_chat
from .antigravity_cli_provider import (
    AntigravityCLIProvider,
    _MEDIA_GEN_HINT_RE,
    resolve_antigravity_cli,
    resolve_antigravity_cli_executable,
)
from .codex_cli_provider import CodexCLIProvider, resolve_codex_cli
from .openai_codex_provider import OpenAICodexProvider, resolve_openai_codex
from .openai_compat import OpenAICompatProvider, resolve_openai_compat
from .unified_provider import UnifiedLLMProvider

OLLAMA_PLAIN_MODE_COOLDOWN_TURNS = 2
MAX_INLINE_MODEL_IMAGE_BYTES = 20 * 1024 * 1024
_OLLAMA_TOOL_SUPPORT_CACHE: Dict[str, bool] = {}
_OLLAMA_FORCE_PLAIN_CACHE: Dict[str, int] = {}


async def _await_provider_close(provider: Any) -> None:
    close_fn = getattr(provider, "close", None)
    if not callable(close_fn):
        return
    close_result = close_fn()
    if not hasattr(close_result, "__await__"):
        return
    close_task = asyncio.create_task(close_result)
    try:
        await asyncio.shield(close_task)
    except asyncio.CancelledError:
        # Ensure transport cleanup finishes before propagating cancellation.
        with contextlib.suppress(Exception):
            await close_task
        raise
    except RuntimeError as exc:
        if "event loop is closed" not in str(exc).lower():
            raise
    except Exception as exc:
        logger.debug(
            "Failed to close background model provider cleanly: %s",
            sanitize_provider_error(exc),
        )


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def dependency_error_for_kind(
    kind: str, *, reasoning_effort: Optional[str] = None
) -> Optional[str]:
    if kind == "openai_compat":
        if not _has_module("openai"):
            return (
                "OpenAI-compatible provider requires the `openai` package. "
                "Install it in your Annolid environment, for example: "
                "`.venv/bin/pip install openai`."
            )
    if kind == "openai_codex":
        if not _has_module("oauth_cli_kit"):
            return (
                "OpenAI Codex provider requires `oauth_cli_kit`. "
                "Install it in your Annolid environment, for example: "
                "`.venv/bin/pip install oauth-cli-kit`."
            )
        if not _has_module("httpx"):
            return (
                "OpenAI Codex provider requires `httpx`. "
                "Install it in your Annolid environment, for example: "
                "`.venv/bin/pip install httpx`."
            )
    if kind == "codex_cli":
        if shutil.which("codex") is None:
            return (
                "Codex CLI provider requires the `codex` executable. "
                "Install Codex and ensure `codex` is available on PATH."
            )
    if kind == "antigravity_cli":
        if resolve_antigravity_cli_executable("agy") is None:
            return (
                "Antigravity CLI provider requires the `agy` executable. "
                "Install it with `curl -fsSL https://antigravity.google/cli/install.sh | bash` "
                "and sign in once with `agy`."
            )
    if kind == "anthropic":
        if not _has_module("anthropic"):
            return (
                "Anthropic provider requires the `anthropic` package. "
                "Install it in your Annolid environment, for example: "
                "`.venv/bin/pip install anthropic`."
            )
    if kind == "gemini":
        if normalize_reasoning_effort(reasoning_effort):
            if not _has_module("openai"):
                return (
                    "Gemini provider with reasoning_effort requires the `openai` package "
                    "(OpenAI-compatible endpoint). Install it in your Annolid environment, "
                    "for example: `.venv/bin/pip install openai`."
                )
            return None
        if (
            not _has_module("openai")
            and not _has_module("google.genai")
            and not _has_module("google.generativeai")
        ):
            return (
                "Gemini provider requires `openai` (OpenAI-compatible endpoint) "
                "or `google-genai` / `google-generativeai`. "
                "Install it in your Annolid environment, for example: "
                "`.venv/bin/pip install openai`."
            )
    return None


def _inject_openai_compat_env_defaults(
    *, settings: Dict[str, Any], provider_name: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    out = dict(params or {})
    provider_key = str(provider_name or "").strip().lower()
    p_kind = provider_kind(settings, provider_key)
    if p_kind != "openai_compat":
        return out
    defs = provider_definitions(settings)
    spec = defs.get(provider_key, {})
    raw_env_keys = spec.get("api_key_env") or spec.get("env_keys") or []
    if isinstance(raw_env_keys, str):
        raw_env_keys = [raw_env_keys]
    if not isinstance(raw_env_keys, list):
        raw_env_keys = []

    if not str(out.get("api_key") or "").strip():
        for env_name in raw_env_keys:
            value = str(os.getenv(str(env_name).strip()) or "").strip()
            if value:
                out["api_key"] = value
                break

    # Explicit OpenRouter base_url override on the built-in openai provider.
    if (
        provider_key == "openai"
        and not str(out.get("api_key") or "").strip()
        and "openrouter" in str(out.get("base_url") or "").lower()
    ):
        or_key = str(os.getenv("OPENROUTER_API_KEY") or "").strip()
        if or_key:
            out["api_key"] = or_key

    if not str(out.get("base_url") or "").strip():
        env_base = str(spec.get("base_url_env") or "").strip()
        if env_base:
            value = str(os.getenv(env_base) or "").strip()
            if value:
                out["base_url"] = value
    if not str(out.get("base_url") or "").strip():
        default_base = str(spec.get("base_url_default") or "").strip()
        if default_base:
            out["base_url"] = default_base
    return out


def _read_image_data_url(image_path: str) -> Optional[str]:
    path = str(image_path or "").strip()
    if not path or not os.path.exists(path):
        return None
    mime, _ = mimetypes.guess_type(path)
    mime = str(mime or "").strip().lower()
    if not mime.startswith("image/"):
        return None
    with open(path, "rb") as image_file:
        raw = image_file.read(MAX_INLINE_MODEL_IMAGE_BYTES + 1)
    if len(raw) > MAX_INLINE_MODEL_IMAGE_BYTES:
        limit_mib = MAX_INLINE_MODEL_IMAGE_BYTES // (1024 * 1024)
        raise ValueError(
            f"Image attachment exceeds the {limit_mib} MiB model-call limit."
        )
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _build_provider_messages(
    *,
    prompt: str,
    image_path: str,
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    image_mode: str,
) -> tuple[str, List[Dict[str, Any]]]:
    user_prompt = str(prompt or "")
    messages = [dict(message) for message in load_history_messages()]
    user_content: Any = user_prompt
    path = str(image_path or "").strip()
    if image_mode == "path" and path and os.path.exists(path):
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "input_image", "image_path": path},
        ]
    elif image_mode == "data_url":
        data_url = _read_image_data_url(path)
        if data_url:
            user_content = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                },
            ]
    messages.append({"role": "user", "content": user_content})
    return user_prompt, messages


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _extract_native_gemini_parts(response_obj: Any) -> Tuple[List[str], List[str]]:
    """Split native google-generativeai response parts into (thought_parts, text_parts)."""
    thought_parts: List[str] = []
    answer_parts: List[str] = []
    candidates = getattr(response_obj, "candidates", None)
    if isinstance(candidates, (list, tuple)) and candidates:
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None)
            if not isinstance(parts, (list, tuple)):
                continue
            for part in parts:
                part_text = str(getattr(part, "text", "") or "")
                if not part_text:
                    continue
                if bool(getattr(part, "thought", False)):
                    thought_parts.append(part_text)
                else:
                    answer_parts.append(part_text)
        if thought_parts or answer_parts:
            return thought_parts, answer_parts
    try:
        fallback_text = str(getattr(response_obj, "text", "") or "")
    except Exception:
        fallback_text = ""
    if fallback_text:
        answer_parts.append(fallback_text)
    return thought_parts, answer_parts


async def _run_provider_text_request(
    *,
    provider: LLMProvider,
    provider_name: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    timeout_s: Optional[float],
    temperature: Optional[float],
    extra_chat_kwargs: Optional[Dict[str, Any]] = None,
    timeout_grace_s: float = 0.0,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> str:
    try:
        chat_kwargs: Dict[str, Any] = {
            "messages": messages,
            "model": model,
            "max_tokens": int(max_tokens),
            "temperature": temperature,
            "timeout_seconds": timeout_s,
        }
        chat_kwargs.update(dict(extra_chat_kwargs or {}))
        retry_call = getattr(provider, "chat_with_retry", None)
        target_call = retry_call if callable(retry_call) else provider.chat
        stream_parser: Optional[ThinkTagStreamParser] = None
        streamed_thinking = False
        if (
            (callable(emit_thinking) or callable(emit_chunk))
            and "on_token" not in chat_kwargs
            and _callable_accepts_kwarg(target_call, "on_token")
        ):
            stream_parser = ThinkTagStreamParser()

            def _on_stream_token(raw_token: str) -> None:
                nonlocal streamed_thinking
                assert stream_parser is not None
                thought_delta, output_delta = stream_parser.feed(str(raw_token or ""))
                if thought_delta:
                    streamed_thinking = True
                    if callable(emit_thinking):
                        emit_thinking(thought_delta)
                if output_delta and callable(emit_chunk):
                    emit_chunk(output_delta)

            chat_kwargs["on_token"] = _on_stream_token

        request = target_call(**chat_kwargs)
        if timeout_s is not None and float(timeout_s) > 0:
            response = await asyncio.wait_for(
                request,
                timeout=float(timeout_s) + max(0.0, float(timeout_grace_s)),
            )
        else:
            response = await request
        if stream_parser is not None:
            thought_tail, output_tail = stream_parser.flush()
            if thought_tail:
                streamed_thinking = True
                if callable(emit_thinking):
                    emit_thinking(thought_tail)
            if output_tail and callable(emit_chunk):
                emit_chunk(output_tail)
        raise_for_error_response(
            response,
            provider=provider_name,
            model=model,
        )
        raw_content = str(response.content or "")
        inline_thinking, clean_answer = split_thinking_and_answer(raw_content)
        explicit_reasoning = str(
            getattr(response, "reasoning_content", "") or ""
        ).strip()
        combined_thinking = "\n\n".join(
            part for part in (explicit_reasoning, inline_thinking) if part
        ).strip()
        if combined_thinking and callable(emit_thinking) and not streamed_thinking:
            emit_thinking(combined_thinking)
        return clean_answer or raw_content
    finally:
        await _await_provider_close(provider)


def run_ollama_streaming_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    emit_chunk: Callable[[str], None],
    emit_final: Callable[[str, bool], None],
    persist_turn: Callable[[str, str], None],
    emit_thinking: Optional[Callable[[str], None]] = None,
) -> None:
    ollama_module = importlib.import_module("ollama")

    host = str(settings.get("ollama", {}).get("host") or "").strip()
    ollama_client_cls = getattr(ollama_module, "Client", None)
    use_scoped_client = bool(host) and callable(ollama_client_cls)
    prev_host_present = "OLLAMA_HOST" in os.environ
    prev_host_value = os.environ.get("OLLAMA_HOST")
    try:
        if use_scoped_client:
            target_client = ollama_client_cls(host=host)
        else:
            target_client = ollama_module
            if host:
                os.environ["OLLAMA_HOST"] = host
            else:
                os.environ.pop("OLLAMA_HOST", None)

        messages = load_history_messages()
        user_message: Dict[str, Any] = {"role": "user", "content": prompt}
        if image_path and os.path.exists(image_path):
            user_message["images"] = [image_path]
        messages.append(user_message)

        stream = stream_ollama_chat(
            target_client,
            settings=settings,
            model=model,
            messages=messages,
            logger=logger,
        )
        parser = ThinkTagStreamParser()
        answer_chunks: List[str] = []
        thinking_chunks: List[str] = []
        for part in stream:
            if not isinstance(part, dict):
                continue
            if "error" in part:
                emit_final(f"Stream error: {part['error']}", True)
                return
            msg = part.get("message")
            if not isinstance(msg, dict):
                continue
            native_thinking = msg.get("thinking")
            if isinstance(native_thinking, str) and native_thinking:
                thinking_chunks.append(native_thinking)
                if callable(emit_thinking):
                    emit_thinking(native_thinking)
            raw_chunk = str(msg.get("content") or "")
            if raw_chunk:
                thought_delta, output_delta = parser.feed(raw_chunk)
                if thought_delta:
                    thinking_chunks.append(thought_delta)
                    if callable(emit_thinking):
                        emit_thinking(thought_delta)
                if output_delta:
                    answer_chunks.append(output_delta)
                    emit_chunk(output_delta)

        thought_tail, output_tail = parser.flush()
        if thought_tail:
            thinking_chunks.append(thought_tail)
            if callable(emit_thinking):
                emit_thinking(thought_tail)
        if output_tail:
            answer_chunks.append(output_tail)
            emit_chunk(output_tail)

        full_response = "".join(answer_chunks)
        if not full_response.strip():
            fallback_thinking = "".join(thinking_chunks).strip()
            if fallback_thinking:
                full_response = fallback_thinking
                emit_chunk(full_response)
            else:
                emit_final("No response from Ollama.", True)
                return
        persist_turn(prompt, full_response)
        emit_final("", False)
    finally:
        if not use_scoped_client:
            if prev_host_present and prev_host_value is not None:
                os.environ["OLLAMA_HOST"] = prev_host_value
            else:
                os.environ.pop("OLLAMA_HOST", None)


def run_openai_compat_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "openai").strip().lower()
    provider_block = dict(settings.get(provider_key, {}) or {})
    provider_block = _inject_openai_compat_env_defaults(
        settings=settings,
        provider_name=provider_key,
        params=provider_block,
    )
    cfg = LLMConfig(
        provider=provider_key,
        model=model,
        params=provider_block,
    )
    resolved = resolve_openai_compat(cfg)
    provider = OpenAICompatProvider(resolved=resolved)
    user_prompt, messages = _build_provider_messages(
        prompt=prompt,
        image_path=image_path,
        load_history_messages=load_history_messages,
        image_mode="data_url",
    )

    async def _chat_once() -> str:
        model_lower = (model or "").lower()
        temperature = 0.7 if "gpt-5" not in model_lower else None
        return await _run_provider_text_request(
            provider=provider,
            provider_name=provider_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            temperature=temperature,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )

    try:
        text = asyncio.run(_chat_once())
    except asyncio.TimeoutError as exc:
        limit = float(timeout_s) if timeout_s is not None else 0.0
        raise TimeoutError(
            f"Provider request timed out after {limit:.0f}s for {provider_key}:{model}."
        ) from exc
    return user_prompt, text


def run_openai_codex_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "openai_codex").strip().lower()
    provider_block = dict(settings.get(provider_key, {}) or {})
    cfg = LLMConfig(provider=provider_key, model=model, params=provider_block)
    resolved = resolve_openai_codex(cfg)
    provider = OpenAICodexProvider(resolved=resolved)
    user_prompt, messages = _build_provider_messages(
        prompt=prompt,
        image_path=image_path,
        load_history_messages=load_history_messages,
        image_mode="data_url",
    )

    async def _chat_once() -> str:
        return await _run_provider_text_request(
            provider=provider,
            provider_name=provider_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            temperature=None,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )

    try:
        text = asyncio.run(_chat_once())
    except asyncio.TimeoutError as exc:
        limit = float(timeout_s) if timeout_s is not None else 0.0
        raise TimeoutError(
            f"Provider request timed out after {limit:.0f}s for {provider_key}:{model}."
        ) from exc
    return user_prompt, text


def run_codex_cli_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    session_id: str = "",
    runtime: str = "",
    cancel_event: Optional[ThreadEvent] = None,
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "codex_cli").strip().lower()
    provider_block = dict(settings.get(provider_key, {}) or {})
    if session_id:
        provider_block["session_id"] = session_id
    if runtime:
        provider_block["runtime"] = runtime
    cfg = LLMConfig(provider=provider_key, model=model, params=provider_block)
    resolved = resolve_codex_cli(cfg)
    provider = CodexCLIProvider(resolved=resolved)
    user_prompt, messages = _build_provider_messages(
        prompt=prompt,
        image_path=image_path,
        load_history_messages=load_history_messages,
        image_mode="path",
    )

    async def _chat_once() -> str:
        return await _run_provider_text_request(
            provider=provider,
            provider_name=provider_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            temperature=None,
            extra_chat_kwargs={"cancel_event": cancel_event}
            if cancel_event is not None
            else None,
            timeout_grace_s=5.0,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )

    try:
        text = asyncio.run(_chat_once())
    except asyncio.TimeoutError as exc:
        limit = float(timeout_s) if timeout_s is not None else 0.0
        raise TimeoutError(
            f"Codex CLI request timed out after {limit:.0f}s for {provider_key}:{model}."
        ) from exc
    return user_prompt, text


def run_antigravity_cli_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    session_id: str = "",
    workspace: str = "",
    cancel_event: Optional[ThreadEvent] = None,
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
    emit_progress: Optional[Callable[[str], None]] = None,
    emit_artifact: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "antigravity_cli").strip().lower()
    provider_block = dict(settings.get(provider_key, {}) or {})
    if session_id:
        provider_block["session_id"] = session_id
    if workspace and not str(provider_block.get("workdir") or "").strip():
        provider_block["workdir"] = str(workspace)
    cfg = LLMConfig(provider=provider_key, model=model, params=provider_block)
    resolved = resolve_antigravity_cli(cfg)
    provider = AntigravityCLIProvider(resolved=resolved)
    user_prompt, messages = _build_provider_messages(
        prompt=prompt,
        image_path=image_path,
        load_history_messages=load_history_messages,
        image_mode="path",
    )
    effective_timeout = max(float(timeout_s or 0.0), 300.0)
    if _MEDIA_GEN_HINT_RE.search(str(prompt or "")):
        effective_timeout = max(effective_timeout, 420.0)
    extra_kwargs: Dict[str, Any] = {}
    if cancel_event is not None:
        extra_kwargs["cancel_event"] = cancel_event
    if callable(emit_progress):
        extra_kwargs["on_progress"] = emit_progress
    if callable(emit_artifact):
        extra_kwargs["on_artifact"] = emit_artifact

    async def _chat_once() -> str:
        return await _run_provider_text_request(
            provider=provider,
            provider_name=provider_key,
            model=resolved.model,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=effective_timeout,
            temperature=None,
            extra_chat_kwargs=extra_kwargs or None,
            timeout_grace_s=25.0,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )

    try:
        text = asyncio.run(_chat_once())
    except asyncio.TimeoutError as exc:
        raise TimeoutError(
            f"Antigravity CLI request timed out after {effective_timeout:.0f}s for {provider_key}:{resolved.model}."
        ) from exc
    return user_prompt, text


def run_anthropic_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "anthropic").strip().lower()
    provider_block = dict(settings.get(provider_key, {}) or {})
    defs = provider_definitions(settings)
    spec = defs.get(provider_key, {})
    api_key = str(provider_block.get("api_key") or "").strip()
    if not api_key:
        env_candidates = list(spec.get("api_key_env") or spec.get("env_keys") or [])
        if "ANTHROPIC_API_KEY" not in env_candidates:
            env_candidates.append("ANTHROPIC_API_KEY")
        for env_name in env_candidates:
            val = str(os.getenv(str(env_name).strip()) or "").strip()
            if val:
                api_key = val
                break
    if not api_key:
        raise ValueError(
            "Anthropic API key is missing. Configure it in AI Model Settings."
        )

    base_url = str(
        provider_block.get("base_url")
        or os.getenv(str(spec.get("base_url_env") or "ANTHROPIC_BASE_URL"))
        or ""
    ).strip()
    if base_url.rstrip("/") == "https://api.anthropic.com":
        base_url = ""

    model_name = str(model or "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    reasoning_effort = normalize_reasoning_effort(
        provider_block.get("reasoning_effort")
        or (settings.get("agent") or {}).get("reasoning_effort")
    )
    provider = UnifiedLLMProvider(
        provider_name="anthropic",
        api_key=api_key,
        api_base=base_url or None,
        default_model=model_name,
        reasoning_effort=reasoning_effort or None,
    )
    user_prompt, messages = _build_provider_messages(
        prompt=prompt,
        image_path=image_path,
        load_history_messages=load_history_messages,
        image_mode="data_url",
    )

    async def _chat_once() -> str:
        return await _run_provider_text_request(
            provider=provider,
            provider_name=provider_key,
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            temperature=0.7,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )

    try:
        text = asyncio.run(_chat_once())
    except asyncio.TimeoutError as exc:
        limit = float(timeout_s) if timeout_s is not None else 0.0
        raise TimeoutError(
            f"Provider request timed out after {limit:.0f}s for {provider_key}:{model_name}."
        ) from exc
    return user_prompt, text


def run_gemini_chat(
    *,
    prompt: str,
    image_path: str,
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    max_tokens: int = 4096,
    timeout_s: Optional[float] = None,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    provider_key = str(provider_name or "gemini").strip().lower()
    config = dict(settings.get(provider_key, {}) or {})
    api_key = str(config.get("api_key") or "").strip()
    if not api_key:
        defs = provider_definitions(settings)
        spec = defs.get(provider_key, {})
        env_candidates = list(spec.get("api_key_env") or spec.get("env_keys") or [])
        for fallback_env in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if fallback_env not in env_candidates:
                env_candidates.append(fallback_env)
        for env_name in env_candidates:
            val = str(os.getenv(str(env_name).strip()) or "").strip()
            if val:
                api_key = val
                break
    if not api_key:
        raise ValueError("Gemini API key is missing. Configure it in settings.")

    model_name = model or "gemini-1.5-flash"
    reasoning_effort = normalize_reasoning_effort(
        config.get("reasoning_effort")
        or (settings.get("agent") or {}).get("reasoning_effort")
    )

    genai = None
    if not reasoning_effort:
        try:
            import google.generativeai as _genai  # type: ignore

            genai = _genai
        except ImportError:
            genai = None

    if genai is None:
        base_url = (
            str(config.get("base_url") or "").strip() or DEFAULT_GEMINI_OPENAI_BASE_URL
        )
        compat_params: Dict[str, Any] = {
            **config,
            "api_key": api_key,
            "base_url": base_url,
        }
        if reasoning_effort:
            compat_params["reasoning_effort"] = reasoning_effort
        cfg = LLMConfig(
            provider=provider_key,
            model=model_name,
            params=compat_params,
        )
        resolved = resolve_openai_compat(cfg)
        provider = OpenAICompatProvider(resolved=resolved)
        user_prompt, messages = _build_provider_messages(
            prompt=prompt,
            image_path=image_path,
            load_history_messages=load_history_messages or (lambda: []),
            image_mode="data_url",
        )
        effective_max_tokens = (
            max(int(max_tokens), 4096)
            if reasoning_effort in {"high", "xhigh"}
            else int(max_tokens)
        )

        async def _chat_once() -> str:
            return await _run_provider_text_request(
                provider=provider,
                provider_name=provider_key,
                model=model_name,
                messages=messages,
                max_tokens=effective_max_tokens,
                timeout_s=timeout_s,
                temperature=0.7,
                emit_thinking=emit_thinking,
                emit_chunk=emit_chunk,
            )

        try:
            text = asyncio.run(_chat_once())
        except asyncio.TimeoutError as exc:
            limit = float(timeout_s) if timeout_s is not None else 0.0
            raise TimeoutError(
                f"Provider request timed out after {limit:.0f}s for {provider_key}:{model_name}."
            ) from exc
        return user_prompt, text

    genai.configure(api_key=api_key)

    def _extract_message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts_text: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts_text.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text")
                    if txt:
                        parts_text.append(str(txt))
            return "\n".join(parts_text)
        return str(content or "")

    history_rows = (
        [dict(msg) for msg in load_history_messages()]
        if callable(load_history_messages)
        else []
    )
    system_instructions: List[str] = []
    history_contents: List[Dict[str, Any]] = []
    for row in history_rows:
        role = str(row.get("role") or "").strip().lower()
        msg_text = _extract_message_text(row.get("content")).strip()
        if not msg_text:
            continue
        if role == "system":
            system_instructions.append(msg_text)
        elif role in {"assistant", "model"}:
            history_contents.append({"role": "model", "parts": [msg_text]})
        else:
            history_contents.append({"role": "user", "parts": [msg_text]})

    system_text = "\n\n".join(system_instructions).strip()
    system_applied = False
    if system_text:
        try:
            gm = genai.GenerativeModel(model_name, system_instruction=system_text)
            system_applied = True
        except TypeError:
            gm = genai.GenerativeModel(model_name)
    else:
        gm = genai.GenerativeModel(model_name)

    user_prompt = str(prompt or "")
    effective_prompt = (
        f"System instructions:\n{system_text}\n\n{user_prompt}"
        if (system_text and not system_applied)
        else user_prompt
    )
    user_parts: List[Any] = [effective_prompt]
    path = str(image_path or "").strip()
    if path and os.path.exists(path):
        mime, _ = mimetypes.guess_type(path)
        mime = str(mime or "").strip().lower()
        if mime.startswith("image/"):
            with open(path, "rb") as image_file:
                raw = image_file.read(MAX_INLINE_MODEL_IMAGE_BYTES + 1)
            if len(raw) > MAX_INLINE_MODEL_IMAGE_BYTES:
                limit_mib = MAX_INLINE_MODEL_IMAGE_BYTES // (1024 * 1024)
                raise ValueError(
                    f"Image attachment exceeds the {limit_mib} MiB model-call limit."
                )
            user_parts.append({"mime_type": mime, "data": raw})
        else:
            user_prompt += (
                f"\n\n[Note: Image context available at {path}. "
                "Use this visual context in your response.]"
            )
            effective_prompt = (
                f"System instructions:\n{system_text}\n\n{user_prompt}"
                if (system_text and not system_applied)
                else user_prompt
            )
            user_parts = [effective_prompt]

    if history_contents:
        content_input: Any = [
            *history_contents,
            {"role": "user", "parts": user_parts},
        ]
    elif len(user_parts) == 1:
        content_input = user_parts[0]
    else:
        content_input = user_parts

    generate_kwargs: Dict[str, Any] = {}
    if max_tokens and int(max_tokens) > 0:
        generate_kwargs["generation_config"] = {"max_output_tokens": int(max_tokens)}
    effective_timeout = (
        float(timeout_s) if (timeout_s is not None and float(timeout_s) > 0) else None
    )
    if effective_timeout is not None:
        generate_kwargs["request_options"] = {"timeout": effective_timeout}

    want_stream = callable(emit_thinking) or callable(emit_chunk)
    stream_supported = False
    call_kwargs = dict(generate_kwargs)
    try:
        sig = inspect.signature(gm.generate_content)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        stream_supported = accepts_var_kw or ("stream" in sig.parameters)
        if not accepts_var_kw:
            call_kwargs = {
                k: v for k, v in generate_kwargs.items() if k in sig.parameters
            }
    except (TypeError, ValueError):
        stream_supported = False

    use_stream = bool(want_stream and stream_supported)
    if use_stream:
        call_kwargs["stream"] = True

    def _invoke_native_gemini() -> str:
        result = gm.generate_content(content_input, **call_kwargs)
        if (
            use_stream
            and hasattr(result, "__iter__")
            and not isinstance(result, (str, bytes, dict))
        ):
            parser = ThinkTagStreamParser()
            answer_chunks: List[str] = []
            for chunk in result:
                thought_parts, text_parts = _extract_native_gemini_parts(chunk)
                for thought_piece in thought_parts:
                    if callable(emit_thinking):
                        emit_thinking(thought_piece)
                for text_piece in text_parts:
                    thought_delta, output_delta = parser.feed(text_piece)
                    if thought_delta and callable(emit_thinking):
                        emit_thinking(thought_delta)
                    if output_delta:
                        answer_chunks.append(output_delta)
                        if callable(emit_chunk):
                            emit_chunk(output_delta)
            thought_tail, output_tail = parser.flush()
            if thought_tail and callable(emit_thinking):
                emit_thinking(thought_tail)
            if output_tail:
                answer_chunks.append(output_tail)
                if callable(emit_chunk):
                    emit_chunk(output_tail)
            return "".join(answer_chunks)

        thought_parts, text_parts = _extract_native_gemini_parts(result)
        raw_answer = "".join(text_parts)
        inline_thinking, clean_answer = split_thinking_and_answer(raw_answer)
        explicit_thinking = "".join(thought_parts).strip()
        combined_thinking = "\n\n".join(
            part for part in (explicit_thinking, inline_thinking) if part
        ).strip()
        if combined_thinking and callable(emit_thinking):
            emit_thinking(combined_thinking)
        final_text = clean_answer or raw_answer
        if final_text and callable(emit_chunk):
            emit_chunk(final_text)
        return final_text

    if effective_timeout is not None:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_invoke_native_gemini)
        try:
            text = future.result(timeout=effective_timeout)
        except FutureTimeoutError as exc:
            raise TimeoutError(
                f"Provider request timed out after {effective_timeout:.0f}s for {provider_key}:{model_name}."
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    else:
        text = _invoke_native_gemini()

    return user_prompt, text


def ollama_plain_mode_remaining(model: str) -> int:
    return int(_OLLAMA_FORCE_PLAIN_CACHE.get(str(model or ""), 0) or 0)


def ollama_plain_mode_decrement(model: str) -> int:
    key = str(model or "")
    remaining = max(0, ollama_plain_mode_remaining(key) - 1)
    _OLLAMA_FORCE_PLAIN_CACHE[key] = remaining
    return remaining


def ollama_mark_plain_mode(
    model: str, turns: int = OLLAMA_PLAIN_MODE_COOLDOWN_TURNS
) -> None:
    _OLLAMA_FORCE_PLAIN_CACHE[str(model or "")] = max(0, int(turns))


def ollama_clear_plain_mode(model: str) -> None:
    _OLLAMA_FORCE_PLAIN_CACHE.pop(str(model or ""), None)


def recover_with_plain_ollama_reply(
    *,
    prompt: str,
    image_path: str,
    model: str,
    settings: Dict[str, Any],
    logger: Any,
    import_module: Optional[Callable[[str], Any]] = None,
    first_timeout_s: float = 12.0,
    nudge_timeout_s: float = 8.0,
) -> str:
    host = str(settings.get("ollama", {}).get("host") or "").strip()
    import_fn = import_module or importlib.import_module
    try:
        ollama_module = import_fn("ollama")
    except ImportError:
        return ""

    user_message: Dict[str, Any] = {
        "role": "user",
        "content": str(prompt or ""),
    }
    if image_path and os.path.exists(image_path):
        user_message["images"] = [image_path]

    def _run_stream_once(extra_nudge: bool = False) -> str:
        prev_host_present = "OLLAMA_HOST" in os.environ
        prev_host_value = os.environ.get("OLLAMA_HOST")
        try:
            if host:
                os.environ["OLLAMA_HOST"] = host
            else:
                os.environ.pop("OLLAMA_HOST", None)
            msgs = [user_message]
            if extra_nudge:
                msgs.append(
                    {
                        "role": "user",
                        "content": "Reply with plain text in one short paragraph.",
                    }
                )
            stream_iter = stream_ollama_chat(
                ollama_module,
                settings=settings,
                model=model,
                messages=msgs,
                logger=logger,
            )
            chunks: List[str] = []
            for part in stream_iter:
                if "message" in part and "content" in part["message"]:
                    chunk = str(part["message"]["content"] or "")
                    if chunk:
                        chunks.append(chunk)
            return "".join(chunks).strip()
        finally:
            if prev_host_present and prev_host_value is not None:
                os.environ["OLLAMA_HOST"] = prev_host_value
            else:
                os.environ.pop("OLLAMA_HOST", None)

    def _run_with_timeout(nudge: bool, timeout_s: float) -> str:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_run_stream_once, nudge)
        try:
            return future.result(timeout=timeout_s)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    try:
        first_timeout = max(2.0, float(first_timeout_s))
        nudge_timeout = max(2.0, float(nudge_timeout_s))
        text_stream = _run_with_timeout(False, first_timeout)
        logger.info(
            "annolid-bot plain ollama stream recovery model=%s content_chars=%d",
            model,
            len(text_stream),
        )
        if text_stream:
            return text_stream
        text_stream_nudge = _run_with_timeout(True, nudge_timeout)
        logger.info(
            "annolid-bot plain ollama stream-nudge recovery model=%s content_chars=%d",
            model,
            len(text_stream_nudge),
        )
        return text_stream_nudge
    except FutureTimeoutError:
        logger.warning(
            "annolid-bot plain ollama recovery timed out model=%s",
            model,
        )
        return ""
    except Exception as exc:
        logger.warning(
            "annolid-bot plain ollama recovery failed model=%s error=%s",
            model,
            exc,
        )
        return ""


def build_ollama_llm_callable(
    *,
    prompt: str,
    settings: Dict[str, Any],
    parse_tool_calls: Callable[[Any], List[Dict[str, Any]]],
    normalize_messages: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    extract_text: Callable[[Dict[str, Any]], str],
    prompt_may_need_tools: Callable[[str], bool],
    logger: Any,
    import_module: Optional[Callable[[str], Any]] = None,
    tool_request_timeout_s: float = 45.0,
    plain_request_timeout_s: float = 25.0,
) -> Callable[
    [
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        str,
        Optional[Callable[[str], None]],
    ],
    Awaitable[Dict[str, Any]],
]:
    host = str(settings.get("ollama", {}).get("host") or "").strip()
    import_fn = import_module or importlib.import_module
    try:
        ollama_module = import_fn("ollama")
    except ImportError as exc:
        raise ImportError(
            "The python 'ollama' package is required for Ollama agent mode."
        ) from exc

    def _coerce_tool_calls(
        tool_calls_payload: Any,
        *,
        allowed_tool_names: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not isinstance(tool_calls_payload, list):
            return []
        if tool_calls_payload and all(
            isinstance(item, dict) and "name" in item for item in tool_calls_payload
        ):
            raw_calls = [
                dict(item) for item in tool_calls_payload if isinstance(item, dict)
            ]
        else:
            raw_calls = parse_tool_calls(tool_calls_payload)
        return sanitize_tool_call_requests(
            raw_calls,
            allowed_tool_names=allowed_tool_names,
        )

    async def _call(
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        model_id: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        runtime_loop = asyncio.get_running_loop()

        def _deliver_token(content: str) -> None:
            if callable(on_token):
                try:
                    on_token(content)
                except Exception as exc:
                    logger.debug(
                        "Background model token callback failed: %s",
                        sanitize_provider_error(exc),
                    )

        tool_timeout = max(5.0, float(tool_request_timeout_s))
        plain_timeout = max(5.0, float(plain_request_timeout_s))
        prepared = normalize_messages(messages)
        supports_tools = _OLLAMA_TOOL_SUPPORT_CACHE.get(model_id, True)
        if tools and not supports_tools and prompt_may_need_tools(prompt):
            supports_tools = True
            logger.info(
                "annolid-bot forcing tool reprobe for tool-intent prompt model=%s",
                model_id,
            )
        effective_tools = (
            [dict(t) for t in tools] if (tools and supports_tools) else None
        )
        allowed_tool_names = tool_names_from_schemas(effective_tools or []) or None
        logger.info(
            "annolid-bot ollama request model=%s effective_tools_sent=%d supports_tools=%s",
            model_id,
            len(effective_tools or []),
            supports_tools,
        )

        def _invoke_chat_stream(
            tools_payload: Optional[List[Dict[str, Any]]],
        ) -> Dict[str, Any]:
            from .ollama_utils import merge_streamed_ollama_tool_calls

            ollama_client_cls = getattr(ollama_module, "Client", None)
            use_scoped_client = bool(host) and callable(ollama_client_cls)
            prev_host_present = "OLLAMA_HOST" in os.environ
            prev_host_value = os.environ.get("OLLAMA_HOST")
            try:
                if use_scoped_client:
                    target_client = ollama_client_cls(host=host)
                else:
                    target_client = ollama_module
                    if host:
                        os.environ["OLLAMA_HOST"] = host
                    else:
                        os.environ.pop("OLLAMA_HOST", None)
                stream_iter = stream_ollama_chat(
                    target_client,
                    settings=settings,
                    model=model_id,
                    messages=prepared,
                    tools=tools_payload,
                    logger=logger,
                )
                chunks: List[str] = []
                thinking_chunks: List[str] = []
                tool_calls_by_id: Dict[str, Dict[str, Any]] = {}
                seen_signatures: set[str] = set()
                done_reason = "stop"
                for part in stream_iter:
                    if not isinstance(part, dict):
                        continue
                    done_reason = str(part.get("done_reason") or done_reason)
                    msg = part.get("message")
                    if isinstance(msg, dict):
                        thinking = msg.get("thinking")
                        if isinstance(thinking, str) and thinking:
                            thinking_chunks.append(thinking)
                            if callable(on_token):
                                runtime_loop.call_soon_threadsafe(
                                    _deliver_token, f"<think>{thinking}</think>"
                                )
                        content = msg.get("content")
                        if isinstance(content, str) and content:
                            chunks.append(content)
                            if callable(on_token):
                                runtime_loop.call_soon_threadsafe(
                                    _deliver_token, content
                                )
                        raw_tool_calls = msg.get("tool_calls")
                        if raw_tool_calls:
                            sanitized = sanitize_tool_call_requests(
                                parse_tool_calls(raw_tool_calls),
                                allowed_tool_names=allowed_tool_names,
                            )
                            merge_streamed_ollama_tool_calls(
                                tool_calls_by_id,
                                sanitized,
                                seen_signatures=seen_signatures,
                            )
                content = "".join(chunks).strip()
                reasoning_text = "".join(thinking_chunks).strip() or None
                tool_calls = list(tool_calls_by_id.values())
                return {
                    "done_reason": done_reason,
                    "message": {
                        "content": content,
                        "thinking": reasoning_text,
                        "tool_calls": tool_calls,
                    },
                }
            finally:
                if not use_scoped_client:
                    if prev_host_present and prev_host_value is not None:
                        os.environ["OLLAMA_HOST"] = prev_host_value
                    else:
                        os.environ.pop("OLLAMA_HOST", None)

        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(_invoke_chat_stream, effective_tools),
                tool_timeout if effective_tools is not None else plain_timeout,
            )
        except Exception as exc:
            if is_tool_support_error(exc) and effective_tools:
                logger.warning(
                    "annolid-bot ollama tool-call request rejected; retrying without tools model=%s error=%s",
                    model_id,
                    exc,
                )
                _OLLAMA_TOOL_SUPPORT_CACHE[model_id] = False
                response = await asyncio.wait_for(
                    asyncio.to_thread(_invoke_chat_stream, None), plain_timeout
                )
            else:
                raise
        msg = dict(response.get("message") or {})
        tool_calls = _coerce_tool_calls(
            msg.get("tool_calls"),
            allowed_tool_names=allowed_tool_names,
        )
        # Keep thinking separate from visible content on tool-calling turns so
        # reasoning isn't duplicated into both `content` and `reasoning_content`.
        if tool_calls and not str(msg.get("content") or "").strip():
            content = ""
        else:
            content = extract_text(response)
        logger.info(
            "annolid-bot ollama raw response model=%s done_reason=%s content_chars=%d tool_calls=%d",
            model_id,
            str(response.get("done_reason") or ""),
            len(content),
            len(tool_calls),
        )
        if tool_calls:
            _OLLAMA_TOOL_SUPPORT_CACHE[model_id] = True
            ollama_clear_plain_mode(model_id)
        if not content.strip() and not tool_calls:
            if effective_tools is not None:
                logger.warning(
                    "annolid-bot ollama returned empty content with tools; retrying once without tools model=%s",
                    model_id,
                )
                _OLLAMA_TOOL_SUPPORT_CACHE[model_id] = False
                response2 = await asyncio.wait_for(
                    asyncio.to_thread(_invoke_chat_stream, None), plain_timeout
                )
                msg2 = dict(response2.get("message") or {})
                tool_calls2 = _coerce_tool_calls(
                    msg2.get("tool_calls"),
                    allowed_tool_names=allowed_tool_names,
                )
                content2 = extract_text(response2)
                logger.info(
                    "annolid-bot ollama no-tools retry model=%s done_reason=%s content_chars=%d tool_calls=%d",
                    model_id,
                    str(response2.get("done_reason") or ""),
                    len(content2),
                    len(tool_calls2),
                )
                if content2.strip() or tool_calls2:
                    response = response2
                    tool_calls = tool_calls2
                    content = content2
            if not content.strip() and not tool_calls:
                logger.warning(
                    "annolid-bot ollama returned empty content (tools=%s) model=%s",
                    bool(effective_tools),
                    model_id,
                )
                if effective_tools is None:
                    ollama_mark_plain_mode(model_id)
        msg_final = dict(response.get("message") or {})
        reasoning_content = str(msg_final.get("thinking") or "").strip() or None
        return {
            "content": content,
            "tool_calls": tool_calls,
            "finish_reason": str(response.get("done_reason") or "stop"),
            "usage": {},
            "reasoning_content": reasoning_content,
        }

    return _call
