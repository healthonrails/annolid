from __future__ import annotations

import math
from typing import Any, Dict, Optional


def _clamped_float(
    settings: Dict[str, Any],
    key: str,
    *,
    default: float,
    minimum: float,
    maximum: float,
    fallback_key: Optional[str] = None,
) -> float:
    agent_cfg = settings.get("agent", {})
    raw: Any = default
    if isinstance(agent_cfg, dict):
        if key in agent_cfg and agent_cfg[key] is not None:
            raw = agent_cfg[key]
        elif (
            fallback_key
            and fallback_key in agent_cfg
            and agent_cfg[fallback_key] is not None
        ):
            raw = agent_cfg[fallback_key]
    if isinstance(raw, bool):
        value = default
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = default
        if not math.isfinite(value):
            value = default
    return max(minimum, min(maximum, value))


def fast_mode_timeout_seconds(settings: Dict[str, Any]) -> float:
    return _clamped_float(
        settings,
        "fast_mode_timeout_seconds",
        default=60.0,
        minimum=10.0,
        maximum=600.0,
    )


def agent_loop_llm_timeout_seconds(
    settings: Dict[str, Any], *, prompt_needs_tools: bool
) -> float:
    key = (
        "loop_llm_timeout_seconds"
        if prompt_needs_tools
        else "loop_llm_timeout_seconds_no_tools"
    )
    default = 600.0 if prompt_needs_tools else 180.0
    return _clamped_float(
        settings,
        key,
        default=default,
        minimum=5.0,
        maximum=1800.0,
        fallback_key="loop_llm_timeout_seconds",
    )


def ollama_agent_tool_timeout_seconds(settings: Dict[str, Any]) -> float:
    return _clamped_float(
        settings,
        "ollama_tool_timeout_seconds",
        default=360.0,
        minimum=5.0,
        maximum=600.0,
    )


def agent_loop_tool_timeout_seconds(
    settings: Dict[str, Any], *, provider: str
) -> float:
    if provider == "ollama":
        return ollama_agent_tool_timeout_seconds(settings)
    return _clamped_float(
        settings,
        "loop_tool_timeout_seconds",
        default=900.0,
        minimum=3.0,
        maximum=1800.0,
    )


def browser_first_for_web(settings: Dict[str, Any]) -> bool:
    agent_cfg = settings.get("agent", {})
    if not isinstance(agent_cfg, dict):
        return True
    raw = agent_cfg.get("browser_first_for_web", True)
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in {"0", "false", "no", "off", ""}:
            return False
        if token in {"1", "true", "yes", "on"}:
            return True
    return bool(raw)


def ollama_agent_plain_timeout_seconds(settings: Dict[str, Any]) -> float:
    return _clamped_float(
        settings,
        "ollama_plain_timeout_seconds",
        default=90.0,
        minimum=5.0,
        maximum=600.0,
    )


def ollama_plain_recovery_timeout_seconds(settings: Dict[str, Any]) -> float:
    return _clamped_float(
        settings,
        "ollama_plain_recovery_timeout_seconds",
        default=45.0,
        minimum=3.0,
        maximum=90.0,
    )


def ollama_plain_recovery_nudge_timeout_seconds(settings: Dict[str, Any]) -> float:
    return _clamped_float(
        settings,
        "ollama_plain_recovery_nudge_timeout_seconds",
        default=20.0,
        minimum=2.0,
        maximum=90.0,
    )


def fallback_retry_timeout_seconds(settings: Dict[str, Any]) -> float:
    # Keep retry short so total wall time doesn't balloon after a timeout.
    return _clamped_float(
        settings,
        "fallback_retry_timeout_seconds",
        default=60.0,
        minimum=5.0,
        maximum=300.0,
    )


def fallback_timeout_retry_seconds(
    settings: Dict[str, Any], *, prompt_needs_tools: bool
) -> float:
    """Retry timeout after loop timeout; never shorter than current loop limit."""
    base = agent_loop_llm_timeout_seconds(
        settings,
        prompt_needs_tools=prompt_needs_tools,
    )
    retry = fallback_retry_timeout_seconds(settings)
    return max(retry, base)
