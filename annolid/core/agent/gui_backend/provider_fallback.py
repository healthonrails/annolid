from __future__ import annotations

import inspect
from typing import Any, Callable

from annolid.core.agent.providers.antigravity_cli_provider import (
    step_down_antigravity_model,
)
from annolid.core.agent.providers.call_runtime import sanitize_provider_error
from annolid.utils.llm_settings import provider_kind


def is_provider_config_error(exc: Exception | str) -> bool:
    if str(getattr(exc, "error_kind", "") or "").lower() in {
        "authentication",
        "configuration",
    }:
        return True
    text = str(exc or "").strip().lower()
    if not text:
        return False
    return any(
        marker in text
        for marker in (
            "requires api key",
            "api key is missing",
            "missing api key",
            "invalid api key",
            "unsupported provider/model for agent loop",
        )
    )


def format_provider_config_error(raw_error: str, *, provider: str) -> str:
    message = str(raw_error or "").strip()
    if is_provider_config_error(message):
        return (
            f"Provider configuration error for '{provider}'. {message} "
            "Open AI Model Settings and configure the provider API key/base URL."
        )
    return message or "Provider configuration is invalid."


def is_provider_timeout_error(exc: Exception | str) -> bool:
    if str(getattr(exc, "error_kind", "") or "").lower() == "timeout":
        return True
    text = str(exc or "").strip().lower()
    if not text:
        return False
    return (
        "timed out" in text
        or "timeout" in text
        or "gateway timeout" in text
        or "504" in text
    )


def run_provider_fallback(
    *,
    original_error: Exception,
    settings: dict[str, Any],
    provider: str,
    model: str,
    session_id: str,
    fallback_timeout_retry_seconds: Callable[[], float],
    fallback_retry_timeout_seconds: Callable[[], float],
    run_ollama: Callable[[], None],
    run_openai: Callable[[str, float, int], None],
    run_gemini: Callable[[], None],
    emit_progress: Callable[[str], None],
    emit_final: Callable[[str, bool], None],
    format_dependency_error: Callable[[str], str],
    logger: Any,
) -> None:
    """Run legacy provider fallback when agent loop setup/execution fails."""
    if getattr(original_error, "retryable", None) is False:
        message = (
            sanitize_provider_error(original_error) or "Model provider request failed."
        )
        logger.warning(
            "annolid-bot skipping fallback for non-retryable provider error "
            "session=%s provider=%s model=%s kind=%s",
            session_id,
            provider,
            model,
            str(getattr(original_error, "error_kind", "") or "unknown"),
        )
        emit_final(message, True)
        return
    try:
        # Keep backward-compatible fallback behavior if agent loop setup fails.
        emit_progress("Agent loop failed, trying provider fallback")
        kind = provider_kind(settings, provider)
        if kind in {
            "openai_compat",
            "openai_codex",
            "codex_cli",
            "antigravity_cli",
            "anthropic",
        } and is_provider_timeout_error(original_error):
            retry_timeout_s = fallback_timeout_retry_seconds()
            stepped_model = ""
            if kind == "antigravity_cli" and model:
                candidate_model = step_down_antigravity_model(model)
                if candidate_model and candidate_model != model:
                    stepped_model = candidate_model
            if stepped_model:
                emit_progress(
                    f"Provider timeout detected; running one bounded retry ({stepped_model})"
                )
            else:
                emit_progress("Provider timeout detected; running one bounded retry")
            if stepped_model:
                try:
                    sig = inspect.signature(run_openai)
                    accepts_override = "model_override" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_override = False
                if accepts_override:
                    run_openai(
                        provider,
                        retry_timeout_s,
                        512,
                        model_override=stepped_model,
                    )
                else:
                    run_openai(provider, retry_timeout_s, 512)
            else:
                run_openai(provider, retry_timeout_s, 512)
            logger.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=fallback_timeout_retry_ok",
                session_id,
                provider,
                stepped_model or model,
            )
            return
        if kind == "ollama":
            run_ollama()
        elif kind in {
            "openai_compat",
            "openai_codex",
            "codex_cli",
            "antigravity_cli",
            "anthropic",
        }:
            run_openai(provider, fallback_retry_timeout_seconds(), 512)
        elif kind == "gemini":
            run_gemini()
        else:
            raise ValueError(f"Unsupported provider '{provider}'.")
        logger.info(
            "annolid-bot turn stop session=%s provider=%s model=%s status=fallback_ok",
            session_id,
            provider,
            model,
        )
    except Exception as fallback_exc:
        safe_fallback_error = sanitize_provider_error(fallback_exc)
        if is_provider_config_error(fallback_exc):
            message = format_provider_config_error(
                safe_fallback_error,
                provider=provider,
            )
            logger.warning(
                "annolid-bot fallback provider config error session=%s provider=%s model=%s error=%s",
                session_id,
                provider,
                model,
                safe_fallback_error,
            )
            emit_final(message, True)
            logger.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=config_error",
                session_id,
                provider,
                model,
            )
            return
        if isinstance(fallback_exc, ImportError):
            message = format_dependency_error(str(fallback_exc))
            logger.warning(
                "annolid-bot fallback dependency missing session=%s provider=%s model=%s error=%s",
                session_id,
                provider,
                model,
                safe_fallback_error,
            )
            emit_final(message, True)
            logger.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=dependency_missing",
                session_id,
                provider,
                model,
            )
            return
        if is_provider_timeout_error(fallback_exc):
            message = (
                f"Provider request timed out for '{provider}:{model}'. "
                "Try again, use a smaller prompt, reduce tool usage, or increase "
                "timeouts in Settings → Agent Runtime."
            )
            logger.warning(
                "annolid-bot fallback timed out session=%s provider=%s model=%s error=%s",
                session_id,
                provider,
                model,
                safe_fallback_error,
            )
            emit_final(message, True)
            logger.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=timeout",
                session_id,
                provider,
                model,
            )
            return
        logger.exception(
            "annolid-bot fallback failed session=%s provider=%s model=%s",
            session_id,
            provider,
            model,
        )
        emit_final(
            "Error in chat interaction: "
            f"{sanitize_provider_error(original_error)}; "
            f"fallback failed: {safe_fallback_error}",
            True,
        )
