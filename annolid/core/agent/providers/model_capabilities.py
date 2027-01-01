"""Declarative model capability resolver for Annolid Bot LLM providers.

Pure stdlib module so lean installations and provider runtimes can make
consistent, model-aware decisions about multimodal input, reasoning effort,
temperature compatibility, parallel tool calls, and streaming usage telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass

_KNOWN_TEXT_ONLY_MODEL_MARKERS = (
    "nemotron-3-super",
    "nemotron-3-ultra",
)
_PROVIDER_TEXT_ONLY_MODEL_MARKERS = {
    # These gateway variants have returned explicit "not a multimodal model"
    # responses even when similarly named models may support images elsewhere.
    "nvidia": ("glm-5", "kimi-k2"),
}

_OPENAI_NO_TEMP_MARKERS = (
    "o1",
    "o3",
    "o4-mini",
    "gpt-5",
)
_OPENAI_REASONING_EFFORT_MARKERS = (
    "o1",
    "o3",
    "o4-mini",
    "gpt-5",
)
_XAI_EFFORT_LOW_HIGH_MODELS = ("grok-3-mini",)
_XAI_ALWAYS_ON_REASONING_MODELS = (
    "grok-4",
    "grok-code-fast",
)
_XAI_NON_REASONING_MARKERS = ("non-reasoning",)
_ANTHROPIC_THINKING_MARKERS = (
    "claude-3-7",
    "claude-3.7",
    "claude-4",
    "claude-sonnet-4",
    "claude-opus-4",
    "claude-haiku-4",
)
_GEMINI_REASONING_MARKERS = (
    "gemini-2.5",
    "gemini-3",
    "gemini-4",
)
_OLLAMA_THINK_MARKERS = (
    "qwen3",
    "deepseek-r1",
    "qwq",
    "gpt-oss",
)


@dataclass(frozen=True)
class ModelCapabilities:
    """Normalized capability flags for a (provider, model) pair."""

    supports_vision: bool = True
    supports_tools: bool = True
    supports_parallel_tool_calls: bool = True
    supports_temperature: bool = True
    supports_stream_usage: bool = True
    # "none" | "effort_openai" | "effort_xai_low_high" | "always_on"
    # | "anthropic_thinking" | "ollama_think"
    reasoning_mode: str = "none"
    supports_grok_conv_cache: bool = False


def is_known_text_only_model(*, provider: str = "", model: str = "") -> bool:
    """Return whether a model family is documented or observed as text-only."""
    provider_text = str(provider or "").strip().lower()
    model_text = str(model or "").strip().lower()
    if not model_text:
        return False
    if any(marker in model_text for marker in _KNOWN_TEXT_ONLY_MODEL_MARKERS):
        return True
    provider_markers = _PROVIDER_TEXT_ONLY_MODEL_MARKERS.get(provider_text, ())
    return any(marker in model_text for marker in provider_markers)


def _matches_model_prefix_or_segment(model_lower: str, marker: str) -> bool:
    base = model_lower.rsplit("/", 1)[-1]
    return (
        base == marker
        or base.startswith(f"{marker}-")
        or base.startswith(f"{marker}.")
        or base.startswith(f"{marker}:")
    )


def resolve_model_capabilities(
    *,
    provider: str = "",
    model: str = "",
) -> ModelCapabilities:
    """Resolve model-specific request capabilities for *provider* and *model*."""
    provider_lc = str(provider or "").strip().lower().replace("-", "_")
    model_lc = str(model or "").strip().lower()
    base_model = model_lc.rsplit("/", 1)[-1]

    supports_vision = not is_known_text_only_model(
        provider=provider_lc,
        model=model_lc,
    )
    supports_temperature = True
    supports_stream_usage = provider_lc not in {"ollama", "vllm", "lmstudio"}
    supports_grok_conv_cache = provider_lc == "xai" or "grok" in base_model
    reasoning_mode = "none"

    if provider_lc in {"ollama", "vllm", "lmstudio"}:
        if any(marker in base_model for marker in _OLLAMA_THINK_MARKERS):
            reasoning_mode = "ollama_think"
        return ModelCapabilities(
            supports_vision=supports_vision,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_temperature=True,
            supports_stream_usage=False,
            reasoning_mode=reasoning_mode,
            supports_grok_conv_cache=False,
        )

    if provider_lc == "xai" or base_model.startswith("grok-"):
        if any(marker in base_model for marker in _XAI_NON_REASONING_MARKERS):
            reasoning_mode = "none"
        elif any(
            _matches_model_prefix_or_segment(base_model, m)
            for m in _XAI_EFFORT_LOW_HIGH_MODELS
        ):
            reasoning_mode = "effort_xai_low_high"
        elif any(
            _matches_model_prefix_or_segment(base_model, m)
            for m in _XAI_ALWAYS_ON_REASONING_MODELS
        ):
            # Grok 4 / Grok 4 Fast Reasoning / Grok Code Fast reason natively
            # and reject OpenAI-style `reasoning_effort` parameters with HTTP 400.
            reasoning_mode = "always_on"
        else:
            reasoning_mode = "none"
        return ModelCapabilities(
            supports_vision=supports_vision and "grok-code-fast" not in base_model,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_temperature=True,
            supports_stream_usage=True,
            reasoning_mode=reasoning_mode,
            supports_grok_conv_cache=True,
        )

    if provider_lc == "anthropic" or "claude" in base_model:
        if any(marker in base_model for marker in _ANTHROPIC_THINKING_MARKERS):
            reasoning_mode = "anthropic_thinking"
        return ModelCapabilities(
            supports_vision=supports_vision,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_temperature=True,
            supports_stream_usage=True,
            reasoning_mode=reasoning_mode,
            supports_grok_conv_cache=False,
        )

    if provider_lc == "gemini" or "gemini" in base_model:
        if any(marker in base_model for marker in _GEMINI_REASONING_MARKERS):
            reasoning_mode = "effort_openai"
        return ModelCapabilities(
            supports_vision=supports_vision,
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_temperature=True,
            supports_stream_usage=True,
            reasoning_mode=reasoning_mode,
            supports_grok_conv_cache=False,
        )

    if any(
        _matches_model_prefix_or_segment(base_model, marker)
        for marker in _OPENAI_NO_TEMP_MARKERS
    ):
        supports_temperature = False

    if any(
        _matches_model_prefix_or_segment(base_model, marker)
        for marker in _OPENAI_REASONING_EFFORT_MARKERS
    ):
        reasoning_mode = "effort_openai"
    elif provider_lc in {"openrouter", "openai_codex"}:
        # Gateways/Codex support passing reasoning effort through for capable models.
        reasoning_mode = "effort_openai"
    elif "deepseek-r1" in base_model or "deepseek-reasoner" in base_model:
        reasoning_mode = "always_on"
    elif not base_model:
        # Preserve backward compatibility when caller omits model name.
        reasoning_mode = "effort_openai"

    return ModelCapabilities(
        supports_vision=supports_vision,
        supports_tools=True,
        supports_parallel_tool_calls=True,
        supports_temperature=supports_temperature,
        supports_stream_usage=supports_stream_usage,
        reasoning_mode=reasoning_mode,
        supports_grok_conv_cache=supports_grok_conv_cache,
    )


__all__ = [
    "ModelCapabilities",
    "is_known_text_only_model",
    "resolve_model_capabilities",
]
