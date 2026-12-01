"""Agent provider abstraction layer."""

from .base import (
    LLMProvider,
    LLMResponse,
    ProviderCallError,
    ToolCallRequest,
    raise_for_error_response,
)
from .background_chat import (
    build_ollama_llm_callable,
    run_antigravity_cli_chat,
    run_codex_cli_chat,
    dependency_error_for_kind,
    ollama_clear_plain_mode,
    ollama_mark_plain_mode,
    ollama_plain_mode_decrement,
    ollama_plain_mode_remaining,
    recover_with_plain_ollama_reply,
    run_anthropic_chat,
    run_gemini_chat,
    run_openai_codex_chat,
    run_ollama_streaming_chat,
    run_openai_compat_chat,
)
from .unified_provider import UnifiedLLMProvider
from .antigravity_cli_provider import (
    AntigravityCLIProvider,
    AntigravityCLIResolved,
    resolve_antigravity_cli,
    resolve_antigravity_cli_executable,
)
from .codex_cli_provider import CodexCLIProvider, CodexCLIResolved, resolve_codex_cli
from .openai_codex_provider import OpenAICodexProvider, resolve_openai_codex
from .openai_compat import (
    OpenAICompatProvider,
    OpenAICompatResolved,
    resolve_openai_compat,
)
from .transcription import OpenAICompatTranscriptionProvider

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "ProviderCallError",
    "ToolCallRequest",
    "raise_for_error_response",
    "dependency_error_for_kind",
    "build_ollama_llm_callable",
    "run_antigravity_cli_chat",
    "run_codex_cli_chat",
    "recover_with_plain_ollama_reply",
    "ollama_plain_mode_remaining",
    "ollama_plain_mode_decrement",
    "ollama_mark_plain_mode",
    "ollama_clear_plain_mode",
    "run_ollama_streaming_chat",
    "run_openai_compat_chat",
    "run_anthropic_chat",
    "run_openai_codex_chat",
    "run_gemini_chat",
    "UnifiedLLMProvider",
    "AntigravityCLIProvider",
    "AntigravityCLIResolved",
    "resolve_antigravity_cli",
    "resolve_antigravity_cli_executable",
    "CodexCLIProvider",
    "CodexCLIResolved",
    "resolve_codex_cli",
    "OpenAICodexProvider",
    "resolve_openai_codex",
    "OpenAICompatProvider",
    "OpenAICompatResolved",
    "resolve_openai_compat",
    "OpenAICompatTranscriptionProvider",
]
