from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from annolid.core.agent.providers import (
    run_anthropic_chat,
    run_antigravity_cli_chat,
    run_codex_cli_chat,
    run_gemini_chat,
    run_openai_codex_chat,
    run_ollama_streaming_chat,
    run_openai_compat_chat,
)
from annolid.utils.llm_settings import provider_kind


def has_image_context(image_path: Optional[str]) -> bool:
    path = str(image_path or "").strip()
    return bool(path and os.path.exists(path))


def run_fast_mode(
    *,
    chat_mode: str,
    run_fast_provider_chat: Callable[[bool, bool], None],
) -> None:
    if chat_mode == "vision_describe":
        run_fast_provider_chat(True, False)
        return
    raise ValueError(f"Unsupported fast mode '{chat_mode}'.")


def run_fast_provider_chat(
    *,
    prompt: str,
    image_path: Optional[str],
    model: str,
    provider: str,
    settings: Dict[str, Any],
    session_id: str,
    include_image: bool,
    include_history: bool,
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    fast_mode_timeout_seconds: Callable[[], float],
    emit_progress: Callable[[str], None],
    emit_chunk: Callable[[str], None],
    emit_final: Callable[[str, bool], None],
    persist_turn: Callable[[str, str], None],
    emit_thinking: Optional[Callable[[str], None]] = None,
) -> None:
    image = image_path if include_image else ""
    load_history = load_history_messages if include_history else (lambda: [])
    timeout_s = fast_mode_timeout_seconds()
    kind = provider_kind(settings, provider)
    emit_progress(f"Fast mode provider call ({kind})")
    if kind == "ollama":
        run_ollama_streaming_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            settings=settings,
            load_history_messages=load_history,
            emit_chunk=emit_chunk,
            emit_final=lambda message, is_error: emit_final(message, bool(is_error)),
            persist_turn=lambda user_text, assistant_text: persist_turn(
                user_text, assistant_text
            ),
            emit_thinking=emit_thinking,
        )
        return
    if kind == "openai_compat":
        user_prompt, text = run_openai_compat_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=load_history,
            max_tokens=320 if include_image else 640,
            timeout_s=timeout_s,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    if kind == "openai_codex":
        user_prompt, text = run_openai_codex_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=load_history,
            max_tokens=320 if include_image else 640,
            timeout_s=timeout_s,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    if kind == "codex_cli":
        user_prompt, text = run_codex_cli_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=load_history,
            session_id=session_id,
            max_tokens=320 if include_image else 640,
            timeout_s=timeout_s,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    if kind == "antigravity_cli":
        user_prompt, text = run_antigravity_cli_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=load_history,
            session_id=session_id,
            max_tokens=320 if include_image else 640,
            timeout_s=max(float(timeout_s or 0.0), 300.0),
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
            emit_progress=emit_progress,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    if kind == "anthropic":
        user_prompt, text = run_anthropic_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=load_history,
            max_tokens=320 if include_image else 640,
            timeout_s=timeout_s,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    if kind == "gemini":
        user_prompt, text = run_gemini_chat(
            prompt=prompt,
            image_path=image,
            model=model,
            provider_name=provider,
            settings=settings,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
        persist_turn(user_prompt, text)
        emit_final(text, False)
        return
    raise ValueError(f"Unsupported provider '{provider}' in fast mode.")


def run_ollama_chat(
    *,
    prompt: str,
    image_path: Optional[str],
    model: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    emit_chunk: Callable[[str], None],
    emit_final: Callable[[str, bool], None],
    persist_turn: Callable[[str, str], None],
    emit_thinking: Optional[Callable[[str], None]] = None,
) -> None:
    run_ollama_streaming_chat(
        prompt=prompt,
        image_path=image_path,
        model=model,
        settings=settings,
        load_history_messages=load_history_messages,
        emit_chunk=emit_chunk,
        emit_final=lambda message, is_error: emit_final(message, bool(is_error)),
        persist_turn=lambda user_text, assistant_text: persist_turn(
            user_text, assistant_text
        ),
        emit_thinking=emit_thinking,
    )


def run_openai_chat(
    *,
    prompt: str,
    image_path: Optional[str],
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    load_history_messages: Callable[[], List[Dict[str, Any]]],
    session_id: str = "",
    workspace: str = "",
    cancel_event: Optional[Any] = None,
    timeout_s: Optional[float] = None,
    max_tokens: int = 4096,
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
    emit_progress: Optional[Callable[[str], None]] = None,
    emit_artifact: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    kind = provider_kind(settings, provider_name)
    if kind == "codex_cli":
        return run_codex_cli_chat(
            prompt=prompt,
            image_path=str(image_path or ""),
            model=model,
            provider_name=provider_name,
            settings=settings,
            load_history_messages=load_history_messages,
            session_id=session_id,
            cancel_event=cancel_event,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
    if kind == "antigravity_cli":
        return run_antigravity_cli_chat(
            prompt=prompt,
            image_path=str(image_path or ""),
            model=model,
            provider_name=provider_name,
            settings=settings,
            load_history_messages=load_history_messages,
            session_id=session_id,
            workspace=workspace,
            cancel_event=cancel_event,
            timeout_s=max(float(timeout_s or 0.0), 300.0),
            max_tokens=max_tokens,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
            emit_progress=emit_progress,
            emit_artifact=emit_artifact,
        )
    if kind == "openai_codex":
        return run_openai_codex_chat(
            prompt=prompt,
            image_path=str(image_path or ""),
            model=model,
            provider_name=provider_name,
            settings=settings,
            load_history_messages=load_history_messages,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
    if kind == "anthropic":
        return run_anthropic_chat(
            prompt=prompt,
            image_path=str(image_path or ""),
            model=model,
            provider_name=provider_name,
            settings=settings,
            load_history_messages=load_history_messages,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            emit_thinking=emit_thinking,
            emit_chunk=emit_chunk,
        )
    return run_openai_compat_chat(
        prompt=prompt,
        image_path=image_path,
        model=model,
        provider_name=provider_name,
        settings=settings,
        load_history_messages=load_history_messages,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        emit_thinking=emit_thinking,
        emit_chunk=emit_chunk,
    )


def run_gemini_provider_chat(
    *,
    prompt: str,
    image_path: Optional[str],
    model: str,
    provider_name: str,
    settings: Dict[str, Any],
    emit_thinking: Optional[Callable[[str], None]] = None,
    emit_chunk: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    return run_gemini_chat(
        prompt=prompt,
        image_path=image_path,
        model=model,
        provider_name=provider_name,
        settings=settings,
        emit_thinking=emit_thinking,
        emit_chunk=emit_chunk,
    )
