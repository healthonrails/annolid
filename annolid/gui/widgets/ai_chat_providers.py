"""Provider orchestration, lifecycle, streaming/fallback, and recovery mixin for GUI AI chat."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime
import importlib
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.gui.widgets.ai_chat_prompts import (
    _AgentExecutionContext,
    _append_selected_capabilities_prompt,
    _list_workspace_skill_names_cached,
    _read_text_limited_cached,
    build_llm_pdf_summary_text,
    build_turn_id as build_chat_turn_id,
    enforce_cron_schedule_confirmation,
    extract_confirmed_cron_add_job_ids,
    extract_reported_job_ids,
    is_schedule_email_intent,
    run_sync_call_loop_safe,
    should_force_web_fallback,
    summarize_context_profile_timings,
)
from annolid.infrastructure.agent_config import load_agent_config as load_config
from annolid.services.chat_agent_core import (
    BusInboundMessage,
    FunctionToolRegistry,
    ollama_mark_plain_mode,
    ollama_plain_mode_decrement,
    ollama_plain_mode_remaining,
    recover_with_plain_ollama_reply,
    resolve_allowed_tools,
)
from annolid.services.chat_backend_support import (
    ERROR_TYPE_CANCELLED,
    ERROR_TYPE_POLICY,
    ERROR_TYPE_USER,
    PromptBuildInputs,
    TURN_STATUS_CANCELLED,
    TURN_STATUS_CANCELLING,
    TURN_STATUS_COMPLETED,
    TURN_STATUS_FAILED,
    TURN_STATUS_RUNNING,
    WebFallbackResult,
    build_extractive_summary,
    build_gui_compact_system_prompt,
    build_gui_ollama_llm_callable,
    build_live_pdf_context_prompt_block,
    build_live_web_context_prompt_block,
    build_llm_summary_source_candidates,
    candidate_web_urls_for_prompt,
    collect_gui_ollama_stream,
    contains_hint,
    contextualize_live_web_prompt,
    emit_agent_loop_result,
    extract_gui_ollama_text,
    extract_page_text_from_web_steps,
    extract_web_urls,
    format_gui_tool_trace,
    gui_apply_direct_gui_fallback,
    gui_apply_empty_ollama_recovery,
    gui_apply_pdf_response_fallback,
    gui_apply_web_response_fallbacks,
    gui_ensure_non_empty_final_text,
    gui_log_agent_result,
    gui_looks_like_raw_pdf_extract_response,
    gui_replace_unresolved_pdf_action_promise,
    gui_sanitize_final_response_text,
    gui_should_apply_web_refusal_fallback,
    gui_summarize_active_pdf_with_cache,
    looks_like_knowledge_gap_response,
    looks_like_local_access_refusal,
    looks_like_local_search_promise,
    looks_like_open_pdf_suggestion,
    looks_like_open_url_suggestion,
    looks_like_pdf_phrase_miss_response,
    looks_like_pdf_read_promise,
    looks_like_pdf_summary_request,
    looks_like_url_request,
    looks_like_web_access_refusal,
    looks_like_web_lookup_promise,
    maybe_handle_ollama_plain_mode,
    normalize_gui_messages_for_ollama,
    parse_gui_ollama_tool_calls,
    prompt_may_need_mcp,
    prompt_may_need_tools,
    run_tool_first_live_web_response,
    should_attach_live_pdf_context,
    should_attach_live_web_context,
    should_attach_tracking_stats_context,
    suggest_relevant_skills_for_prompt,
    tool_first_live_web_error_message,
    topic_tokens,
    try_browser_search_fallback_result,
    try_local_search_fallback,
    try_open_page_content_fallback,
    try_web_fetch_fallback_result,
    try_web_search_fallback_result,
)
from annolid.services.chat_provider_runtime import (
    chat_fallback_retry_timeout_seconds,
    chat_fallback_timeout_retry_seconds,
    chat_ollama_agent_plain_timeout_seconds,
    chat_ollama_agent_tool_timeout_seconds,
    chat_ollama_plain_recovery_nudge_timeout_seconds,
    chat_ollama_plain_recovery_timeout_seconds,
    is_chat_provider_timeout_error,
    resolve_chat_provider_kind,
    run_chat_gemini,
    run_chat_openai,
)
from annolid.services.chat_runtime import read_chat_memory_text
from annolid.services.chat_session import emit_chat_final
from annolid.utils.logger import logger


class _TaskCancelledError(RuntimeError):
    """Raised when a streaming chat task is cancelled by the user."""


def normalize_turn_status(status: str) -> str:
    """Normalize a turn status string to lowercase trimmed form."""
    return str(status or "").strip().lower()


def is_cancelled_message_allowed(cancel_requested: bool, message: str) -> bool:
    """Return True if a final message may be emitted given cancellation state."""
    if not cancel_requested:
        return True
    return str(message or "").strip() == "Stopped by user."


def resolve_cli_runtime_label(provider_kind_name: str) -> str:
    """Map CLI provider kind identifiers to user-facing runtime progress labels."""
    if str(provider_kind_name or "").strip().lower() == "antigravity_cli":
        return "Antigravity CLI runtime"
    return "Codex CLI runtime"


def resolve_configured_mcp_servers(
    *,
    load_config_fn: Callable[[], Any],
    settings: Mapping[str, Any],
    logger_obj: Any = logger,
) -> Dict[str, Any]:
    """Merge configured MCP server mappings from agent config and runtime settings."""
    configured: Dict[str, Any] = {}
    try:
        agent_cfg = load_config_fn()
        cfg_servers = getattr(getattr(agent_cfg, "tools", None), "mcp_servers", {})
        if isinstance(cfg_servers, dict):
            configured.update(cfg_servers)
    except Exception as exc:
        logger_obj.debug("Failed to load MCP servers from agent config: %s", exc)
    settings_tools = (settings or {}).get("tools", {})
    settings_servers = (
        settings_tools.get("mcp_servers", {})
        if isinstance(settings_tools, Mapping)
        else {}
    )
    if isinstance(settings_servers, dict):
        configured.update(settings_servers)
    return configured


def should_skip_direct_gui_fallback_for_pdf(
    prompt: str,
    text: str,
    *,
    looks_like_local_access_refusal_fn: Callable[[str], bool],
    looks_like_pdf_summary_request_fn: Callable[[str], bool],
) -> bool:
    """Return True when PDF fallback should handle a local-access refusal instead."""
    prompt_lower = str(prompt or "").lower()
    return bool(
        looks_like_local_access_refusal_fn(text)
        and (
            looks_like_pdf_summary_request_fn(prompt)
            or ("source:" in prompt_lower and ".pdf" in prompt_lower)
        )
    )


def should_return_live_web_failure(
    text: str,
    *,
    tool_first_missed: bool,
    failed_lookup: bool,
    tool_run_count: int,
    is_web_refusal_fn: Callable[[str], bool],
) -> bool:
    """Decide whether final output should be replaced with live-web failure diagnostics."""
    if not (tool_first_missed or failed_lookup):
        return False
    if not str(text or "").strip() or is_web_refusal_fn(text):
        return True
    return tool_run_count <= 0


def format_final_text_with_tool_trace(
    text: str,
    *,
    show_tool_trace: bool,
    tool_runs: Sequence[Any],
    format_tool_trace_fn: Callable[[Any], str],
) -> str:
    """Append formatted tool-execution trace to final response text when enabled."""
    if not show_tool_trace:
        return text
    trace = format_tool_trace_fn(tool_runs)
    return f"{text}\n\n{trace}".strip()


class StreamingChatProvidersMixin:
    """Mixin encapsulating chat lifecycle, provider routing, context build, and fallbacks."""

    def _resolve_backend_attr(self, name: str, default: Any) -> Any:
        return default

    def _build_turn_id(self, *, inbound: Optional[Any] = None) -> str:
        return build_chat_turn_id(
            self.session_id,
            inbound=inbound,
            bus_message_cls=self._resolve_backend_attr(
                "BusInboundMessage", BusInboundMessage
            ),
        )

    def _set_turn_status(self, status: str) -> None:
        value = normalize_turn_status(status)
        if value:
            self._turn_status = value

    def request_cancel(self) -> None:
        self._set_turn_status(TURN_STATUS_CANCELLING)
        self._cancel_event.set()

    def _is_cancel_requested(self) -> bool:
        return bool(self._cancel_event.is_set())

    def _raise_if_cancelled(self) -> None:
        if self._is_cancel_requested():
            raise _TaskCancelledError("Cancelled by user.")

    def _emit_cancelled_notice(self) -> None:
        if self._cancelled_notice_emitted:
            return
        self._cancelled_notice_emitted = True
        self._set_turn_status(TURN_STATUS_CANCELLED)
        self._resolve_backend_attr("emit_chat_final", emit_chat_final)(
            widget=self.widget,
            message="Stopped by user.",
            is_error=False,
            emit_progress_cb=lambda _update: None,
            turn_id=self.turn_id,
            turn_status=self._turn_status,
            error_type=ERROR_TYPE_CANCELLED,
        )

    def _prepare_emit_final(
        self, message: str, *, is_error: bool, error_type: str = ""
    ) -> Optional[Dict[str, Any]]:
        if not is_cancelled_message_allowed(self._is_cancel_requested(), message):
            return None
        if self._turn_status not in {
            TURN_STATUS_COMPLETED,
            TURN_STATUS_FAILED,
            TURN_STATUS_CANCELLED,
        }:
            self._set_turn_status(
                TURN_STATUS_FAILED if is_error else TURN_STATUS_COMPLETED
            )
        return {
            "widget": self.widget,
            "message": message,
            "is_error": is_error,
            "emit_progress_cb": self._emit_progress,
            "turn_id": self.turn_id,
            "turn_status": self._turn_status,
            "error_type": str(error_type or "").strip().lower(),
        }

    def run(self) -> None:
        """Execute the chat task flow."""
        log = self._resolve_backend_attr("logger", logger)
        log.info(
            "annolid-bot turn start session=%s provider=%s model=%s prompt_chars=%d",
            self.session_id,
            self.provider,
            self.model,
            len(str(self.prompt or "")),
        )
        self._set_turn_status(TURN_STATUS_RUNNING)
        try:
            self._raise_if_cancelled()
        except _TaskCancelledError:
            self._emit_cancelled_notice()
            log.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=cancelled",
                self.session_id,
                self.provider,
                self.model,
            )
            return
        dep_error = self._provider_dependency_error()
        if dep_error:
            self._emit_progress("Provider dependency check failed")
            log.warning(
                "annolid-bot dependency check failed session=%s provider=%s model=%s error=%s",
                self.session_id,
                self.provider,
                self.model,
                dep_error,
            )
            self._set_turn_status(TURN_STATUS_FAILED)
            self._emit_final(dep_error, is_error=True, error_type=ERROR_TYPE_USER)
            log.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=dependency_missing",
                self.session_id,
                self.provider,
                self.model,
            )
            return
        try:
            self._raise_if_cancelled()
            if self._should_run_fast_mode():
                self._emit_progress(f"Starting fast mode ({self.chat_mode})")
                try:
                    self._run_fast_mode()
                    self._raise_if_cancelled()
                except Exception as fast_exc:
                    if self._is_provider_config_error(fast_exc):
                        log.warning(
                            "annolid-bot fast mode unavailable due provider config; falling back to agent loop session=%s provider=%s model=%s error=%s",
                            self.session_id,
                            self.provider,
                            self.model,
                            fast_exc,
                        )
                        self._emit_progress(
                            "Fast mode unavailable, using standard path"
                        )
                        self._run_agent_loop()
                        self._raise_if_cancelled()
                        log.info(
                            "annolid-bot turn stop session=%s provider=%s model=%s status=ok_fast_fallback",
                            self.session_id,
                            self.provider,
                            self.model,
                        )
                        return
                    raise
                log.info(
                    "annolid-bot turn stop session=%s provider=%s model=%s status=ok_fast_mode",
                    self.session_id,
                    self.provider,
                    self.model,
                )
                return
            self._emit_progress("Starting agent loop")
            self._run_agent_loop()
            self._raise_if_cancelled()
            self._set_turn_status(TURN_STATUS_COMPLETED)
            log.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=ok",
                self.session_id,
                self.provider,
                self.model,
            )
        except _TaskCancelledError:
            self._emit_cancelled_notice()
            log.info(
                "annolid-bot turn stop session=%s provider=%s model=%s status=cancelled",
                self.session_id,
                self.provider,
                self.model,
            )
            return
        except Exception as exc:
            if self._is_provider_config_error(exc):
                message = self._format_provider_config_error(str(exc))
                log.warning(
                    "annolid-bot provider config error session=%s provider=%s model=%s error=%s",
                    self.session_id,
                    self.provider,
                    self.model,
                    exc,
                )
                self._set_turn_status(TURN_STATUS_FAILED)
                self._emit_final(message, is_error=True, error_type=ERROR_TYPE_POLICY)
                log.info(
                    "annolid-bot turn stop session=%s provider=%s model=%s status=config_error",
                    self.session_id,
                    self.provider,
                    self.model,
                )
                return
            if isinstance(exc, ImportError):
                message = self._format_dependency_error(str(exc))
                log.warning(
                    "annolid-bot agent dependency missing session=%s provider=%s model=%s error=%s",
                    self.session_id,
                    self.provider,
                    self.model,
                    exc,
                )
                self._set_turn_status(TURN_STATUS_FAILED)
                self._emit_final(message, is_error=True, error_type=ERROR_TYPE_USER)
                log.info(
                    "annolid-bot turn stop session=%s provider=%s model=%s status=dependency_missing",
                    self.session_id,
                    self.provider,
                    self.model,
                )
                return
            log.warning(
                "annolid-bot agent loop failed; trying provider fallback session=%s provider=%s model=%s error=%s",
                self.session_id,
                self.provider,
                self.model,
                exc,
            )
            self._run_provider_fallback(exc)

    def _build_provider_fallback_kwargs(
        self, original_error: Exception
    ) -> Dict[str, Any]:
        return {
            "original_error": original_error,
            "settings": self.settings,
            "provider": self.provider,
            "model": self.model,
            "session_id": self.session_id,
            "fallback_timeout_retry_seconds": self._fallback_timeout_retry_seconds,
            "fallback_retry_timeout_seconds": self._fallback_retry_timeout_seconds,
            "run_ollama": self._run_ollama,
            "run_openai": lambda provider_name,
            timeout_s,
            max_tokens,
            model_override="": self._run_openai(
                provider_name=provider_name,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
                model_override=model_override,
            ),
            "run_gemini": self._run_gemini,
            "emit_progress": self._emit_progress,
            "emit_final": lambda message, is_error: self._emit_final(
                message, is_error=is_error
            ),
            "format_dependency_error": self._format_dependency_error,
            "logger": self._resolve_backend_attr("logger", logger),
        }

    def _build_fast_provider_chat_kwargs(
        self, *, include_image: bool, include_history: bool
    ) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "image_path": self.image_path,
            "model": self.model,
            "provider": self.provider,
            "settings": self.settings,
            "session_id": self.session_id,
            "include_image": include_image,
            "include_history": include_history,
            "load_history_messages": self._load_history_messages,
            "fast_mode_timeout_seconds": self._fast_mode_timeout_seconds,
            "emit_progress": self._emit_progress,
            "emit_chunk": self._emit_chunk,
            "emit_thinking": self._emit_thinking,
            "emit_final": lambda message, is_error: self._emit_final(
                message, is_error=is_error
            ),
            "persist_turn": lambda user_text,
            assistant_text: self._persist_direct_reply_with_media(
                user_text, assistant_text
            ),
        }

    @staticmethod
    def _is_provider_timeout_error(exc: Exception | str) -> bool:
        return is_chat_provider_timeout_error(exc)

    def _should_run_fast_mode(self) -> bool:
        if self.chat_mode == "vision_describe":
            return self._has_image_context()
        return False

    def _ollama_agent_tool_timeout_seconds(self) -> float:
        return chat_ollama_agent_tool_timeout_seconds(self.settings)

    def _ollama_agent_plain_timeout_seconds(self) -> float:
        return chat_ollama_agent_plain_timeout_seconds(self.settings)

    def _ollama_plain_recovery_timeout_seconds(self) -> float:
        return chat_ollama_plain_recovery_timeout_seconds(self.settings)

    def _ollama_plain_recovery_nudge_timeout_seconds(self) -> float:
        return chat_ollama_plain_recovery_nudge_timeout_seconds(self.settings)

    def _fallback_retry_timeout_seconds(self) -> float:
        return chat_fallback_retry_timeout_seconds(
            settings=self.settings, provider=self.provider
        )

    def _should_include_agent_tools(self) -> bool:
        return bool(
            self._prompt_may_need_tools(self.prompt)
            or self.selected_skill_names
            or self.selected_tool_names
        )

    def _fallback_timeout_retry_seconds(self) -> float:
        return chat_fallback_timeout_retry_seconds(
            settings=self.settings,
            prompt_needs_tools=self._should_include_agent_tools(),
        )

    def _run_agent_loop(self) -> None:
        asyncio.run(self._run_agent_loop_async())

    async def _run_agent_loop_with_provider_kind(self, provider_kind_name: str) -> bool:
        log = self._resolve_backend_attr("logger", logger)
        emit_result_fn = self._resolve_backend_attr(
            "emit_agent_loop_result", emit_agent_loop_result
        )
        if provider_kind_name in {"codex_cli", "antigravity_cli"}:
            self._emit_progress(
                f"Using {resolve_cli_runtime_label(provider_kind_name)}"
            )
            cli_needs_tools = self._should_include_agent_tools()
            await asyncio.to_thread(
                self._run_openai,
                provider_name=self.provider,
                timeout_s=self._agent_loop_llm_timeout_seconds(
                    prompt_needs_tools=cli_needs_tools
                ),
                max_tokens=2400,
            )
            return True

        prompt_needs_tools = self._should_include_agent_tools()
        context = await self._build_agent_execution_context(
            include_tools=prompt_needs_tools,
            selected_skill_names=self.selected_skill_names,
            selected_tool_names=self.selected_tool_names,
        )
        self._raise_if_cancelled()

        if maybe_handle_ollama_plain_mode(
            provider=self.provider,
            model=self.model,
            prompt=self.prompt,
            show_tool_trace=self.show_tool_trace,
            prompt_may_need_tools=self._prompt_may_need_tools,
            plain_mode_remaining=self._resolve_backend_attr(
                "ollama_plain_mode_remaining", ollama_plain_mode_remaining
            ),
            plain_mode_decrement=self._resolve_backend_attr(
                "ollama_plain_mode_decrement", ollama_plain_mode_decrement
            ),
            recover_with_plain_reply=self._recover_with_plain_ollama_reply,
            persist_turn=lambda user, assistant: self._persist_turn(user, assistant),
            emit_final=lambda message, is_error: self._emit_final(
                message, is_error=is_error
            ),
            logger=log,
        ):
            return True

        tool_first_text = await self._try_tool_first_live_web_response(context.tools)
        if tool_first_text:
            emit_result_fn(
                prompt=self.prompt,
                text=tool_first_text,
                persist_turn=lambda user, assistant: self._persist_turn(
                    user, assistant, persist_session_history=True
                ),
                emit_final=lambda message, is_error: self._emit_final(
                    message, is_error=is_error
                ),
            )
            return False

        mcp_servers = self._resolve_mcp_servers(
            context=context, prompt_needs_tools=prompt_needs_tools
        )
        self._log_runtime_timeouts(prompt_needs_tools=prompt_needs_tools)
        loop = self._build_agent_loop_instance(
            context=context,
            prompt_needs_tools=prompt_needs_tools,
            mcp_servers=mcp_servers,
        )
        media = self._build_media_payload()

        try:
            loop_run_kwargs: Dict[str, Any] = {
                "session_id": self.session_id,
                "channel": "gui",
                "chat_id": "annolid_bot",
                "media": media,
                "system_prompt": context.system_prompt,
                "skill_names": list(self.selected_skill_names or []),
                "on_progress": self._emit_progress,
            }
            active_recorder = getattr(self.widget, "_active_routine_recorder", None)
            try:
                import inspect as _inspect

                sig = _inspect.signature(loop.run)
                if "on_chunk" in sig.parameters:
                    loop_run_kwargs["on_chunk"] = self._emit_chunk
                if "on_event" in sig.parameters:
                    loop_run_kwargs["on_event"] = self._handle_agent_loop_event
                if "cancel_event" in sig.parameters:
                    loop_run_kwargs["cancel_event"] = self._cancel_event
                if "routine_recorder" in sig.parameters and active_recorder is not None:
                    loop_run_kwargs["routine_recorder"] = active_recorder
            except (TypeError, ValueError):
                pass
            result = await loop.run(self.prompt, **loop_run_kwargs)
        finally:
            close_fn = getattr(loop, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    maybe_coro = close_fn()
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
        self._raise_if_cancelled()
        result_thinking = str(getattr(result, "thinking", "") or "").strip()
        if result_thinking and not getattr(self, "_captured_thinking_chunks", None):
            self._emit_thinking(result_thinking)
        self._emit_progress("Received model response")
        (
            text,
            used_recovery,
            used_direct_gui_fallback,
        ) = await self._finalize_agent_text_async(result, tools=context.tools)
        self._raise_if_cancelled()
        self._log_agent_result(result, used_recovery, used_direct_gui_fallback)
        if (
            hasattr(self, "_surface_generated_media")
            and not self._is_cancel_requested()
        ):
            self._surface_generated_media(
                tool_runs=getattr(result, "tool_runs", ()),
                final_text=text,
                persist_on_last_assistant=True,
            )
        emit_result_fn(
            prompt=self.prompt,
            text=text,
            persist_turn=lambda user, assistant: self._persist_turn(
                user, assistant, persist_session_history=False
            ),
            emit_final=lambda message, is_error: self._emit_final(
                message, is_error=is_error
            ),
        )
        return False

    def _resolve_mcp_servers(
        self,
        *,
        context: _AgentExecutionContext,
        prompt_needs_tools: bool,
    ) -> Dict[str, Any]:
        log = self._resolve_backend_attr("logger", logger)
        configured_mcp_servers = resolve_configured_mcp_servers(
            load_config_fn=self._resolve_backend_attr("load_config", load_config),
            settings=self.settings,
            logger_obj=log,
        )
        mcp_needed = prompt_needs_tools and self._prompt_may_need_mcp(self.prompt)
        if mcp_needed and len(context.tools) > 0:
            return configured_mcp_servers
        if configured_mcp_servers:
            log.info(
                "annolid-bot skipping mcp connect for no-mcp-intent prompt session=%s model=%s",
                self.session_id,
                self.model,
            )
        return {}

    def _build_agent_loop_kwargs(
        self,
        *,
        context: _AgentExecutionContext,
        prompt_needs_tools: bool,
        mcp_servers: Dict[str, Any],
    ) -> Dict[str, Any]:
        approval_cb = (
            self._request_destructive_tool_approval
            if self._should_prompt_destructive_tool_approval()
            else None
        )
        return {
            "tools": context.tools,
            "llm_callable": self._resolve_loop_llm_callable(),
            "provider": self.provider,
            "model": self.model,
            "memory_store": self.session_store,
            "workspace": str(context.workspace),
            "allowed_read_roots": context.allowed_read_roots,
            "mcp_servers": mcp_servers,
            "llm_timeout_seconds": self._agent_loop_llm_timeout_seconds(
                prompt_needs_tools=prompt_needs_tools
            ),
            "tool_timeout_seconds": self._agent_loop_tool_timeout_seconds(),
            "browser_first_for_web": self._browser_first_for_web(),
            "strict_runtime_tool_guard": context.strict_runtime_tool_guard,
            "tool_permission_context": getattr(
                context, "tool_permission_context", None
            ),
            "tool_approval_callback": approval_cb,
        }

    def _build_prepare_context_tools_kwargs(
        self,
        *,
        include_tools: bool,
        workspace: Path,
        allowed_read_roots: List[str],
        agent_cfg: Any,
        always_disabled_tools: set[str],
        web_tools: set[str],
    ) -> Dict[str, Any]:
        return {
            "include_tools": include_tools,
            "workspace": workspace,
            "allowed_read_roots": allowed_read_roots,
            "agent_cfg": agent_cfg,
            "register_gui_tools": self._register_gui_tools,
            "provider": self.provider,
            "model": self.model,
            "enable_web_tools": self.enable_web_tools,
            "always_disabled_tools": always_disabled_tools,
            "web_tools": web_tools,
            "resolve_policy": self._resolve_backend_attr(
                "resolve_allowed_tools", resolve_allowed_tools
            ),
            "default_videos_provider": self._resolve_active_gui_videos,
        }

    async def _build_agent_execution_context(
        self,
        *,
        include_tools: bool = True,
        selected_skill_names: Optional[List[str]] = None,
        selected_tool_names: Optional[List[str]] = None,
    ) -> _AgentExecutionContext:
        log = self._resolve_backend_attr("logger", logger)
        self._emit_progress("Loading tools and context")
        profile_t0 = time.perf_counter()
        workspace, agent_cfg, allowed_read_roots, t_after_workspace, t_after_config = (
            self._load_execution_prerequisites(profile_t0)
        )
        (
            tools,
            policy_profile,
            policy_source,
            t_after_register,
            t_after_policy,
            t_before_register,
            t_before_policy,
        ) = await self._prepare_context_tools(
            include_tools=include_tools,
            workspace=workspace,
            allowed_read_roots=allowed_read_roots,
            agent_cfg=agent_cfg,
        )
        system_prompt = self._build_compact_system_prompt(
            workspace,
            allowed_read_roots=allowed_read_roots,
            allow_web_tools=bool(include_tools and self.enable_web_tools),
            available_tool_names=list(tools.tool_names),
            selected_skill_names=selected_skill_names,
            selected_tool_names=selected_tool_names,
            tool_policy_profile=policy_profile,
            tool_policy_source=policy_source,
            include_workspace_docs=bool(include_tools),
        )
        t_after_prompt = time.perf_counter()
        self._emit_progress("Prepared system prompt")
        log.info(
            "annolid-bot agent config session=%s model=%s tools=%d read_roots=%d profile=%s policy_source=%s prompt_chars=%d",
            self.session_id,
            self.model,
            len(tools),
            len(allowed_read_roots),
            policy_profile,
            policy_source,
            len(system_prompt),
        )
        timings = summarize_context_profile_timings(
            t0=profile_t0,
            t_after_workspace=t_after_workspace,
            t_after_config=t_after_config,
            t_before_register=t_before_register,
            t_after_register=t_after_register,
            t_before_policy=t_before_policy,
            t_after_policy=t_after_policy,
            t_after_prompt=t_after_prompt,
        )
        log.info(
            "annolid-bot profile context session=%s model=%s workspace_ms=%.1f config_ms=%.1f register_tools_ms=%.1f policy_ms=%.1f prompt_ms=%.1f total_ms=%.1f",
            self.session_id,
            self.model,
            timings["workspace_ms"],
            timings["config_ms"],
            timings["register_tools_ms"],
            timings["policy_ms"],
            timings["prompt_ms"],
            timings["total_ms"],
        )
        log.info(
            "annolid-bot profile context-bottleneck session=%s model=%s bottleneck=%s bottleneck_ms=%.1f",
            self.session_id,
            self.model,
            timings["bottleneck_name"],
            timings["bottleneck_ms"],
        )
        return _AgentExecutionContext(
            workspace=workspace,
            allowed_read_roots=allowed_read_roots,
            tools=tools,
            system_prompt=system_prompt,
            strict_runtime_tool_guard=bool(
                getattr(agent_cfg.agents.defaults, "strict_runtime_tool_guard", True)
            ),
            tool_permission_context=self._last_tool_permission_context,
        )

    def _resolve_active_gui_videos(self) -> List[str]:
        host = getattr(self.widget, "host_window_widget", None) if self.widget else None
        if host is None:
            return []
        raw = str(getattr(host, "video_file", "") or "").strip()
        if not raw:
            return []
        cand = Path(raw).expanduser()
        if cand.exists():
            return [str(cand.resolve())]
        return []

    def _resolve_loop_llm_callable(self) -> Optional[Callable[..., Any]]:
        if self.provider == "ollama":
            return self._build_ollama_llm_callable()
        return None

    def _finalize_agent_text(
        self,
        result: Any,
        *,
        tools: Optional[FunctionToolRegistry] = None,
    ) -> Tuple[str, bool, bool]:
        return self._run_async(self._finalize_agent_text_async(result, tools=tools))

    async def _finalize_agent_text_async(
        self,
        result: Any,
        *,
        tools: Optional[FunctionToolRegistry] = None,
    ) -> Tuple[str, bool, bool]:
        self._model_was_called = True
        text = str(getattr(result, "content", "") or "").strip()
        text = gui_sanitize_final_response_text(text)
        tool_runs = tuple(getattr(result, "tool_runs", ()) or ())
        tool_run_count = len(tool_runs)
        (
            text,
            used_direct_gui_fallback,
            direct_gui_text,
        ) = await self._apply_direct_gui_fallback(text, tool_run_count=tool_run_count)
        text = await self._apply_web_response_fallbacks(
            text, tools=tools, tool_run_count=tool_run_count
        )
        text = await self._apply_local_search_response_fallback(
            text, tools=tools, tool_run_count=tool_run_count
        )
        text = self._apply_pdf_response_fallback(text, tool_run_count=tool_run_count)
        text = self._replace_unresolved_action_promise(text)
        text = self._upgrade_pdf_summary_response(text)
        text, used_recovery = self._apply_empty_ollama_recovery(
            text,
            used_direct_gui_fallback=used_direct_gui_fallback,
            direct_gui_text=direct_gui_text,
        )
        text = self._enforce_cron_schedule_confirmation(
            text=text, prompt=self.prompt, tool_runs=tool_runs
        )
        text = gui_sanitize_final_response_text(text)
        text = self._finalize_live_web_text(text, tool_run_count=tool_run_count)
        text = self._ensure_non_empty_final_text(text)
        text = format_final_text_with_tool_trace(
            text,
            show_tool_trace=self.show_tool_trace,
            tool_runs=tool_runs,
            format_tool_trace_fn=self._format_tool_trace,
        )
        self._emit_progress("Finalizing response")
        return text, used_recovery, used_direct_gui_fallback

    @staticmethod
    def _is_schedule_email_intent(prompt: str) -> bool:
        return is_schedule_email_intent(prompt)

    @staticmethod
    def _extract_reported_job_ids(text: str) -> List[str]:
        return extract_reported_job_ids(text)

    @staticmethod
    def _extract_confirmed_cron_add_job_ids(tool_runs: Sequence[Any]) -> List[str]:
        return extract_confirmed_cron_add_job_ids(tool_runs)

    def _enforce_cron_schedule_confirmation(
        self, *, text: str, prompt: str, tool_runs: Sequence[Any]
    ) -> str:
        return enforce_cron_schedule_confirmation(
            text=text, prompt=prompt, tool_runs=tool_runs
        )

    async def _apply_direct_gui_fallback(
        self, text: str, *, tool_run_count: int
    ) -> Tuple[str, bool, str]:
        if should_skip_direct_gui_fallback_for_pdf(
            self.prompt,
            text,
            looks_like_local_access_refusal_fn=self._looks_like_local_access_refusal,
            looks_like_pdf_summary_request_fn=self._looks_like_pdf_summary_request,
        ):
            return text, False, ""
        return await gui_apply_direct_gui_fallback(
            text=text,
            provider=self.provider,
            tool_run_count=tool_run_count,
            prompt=self.prompt,
            execute_direct_gui_command=self._execute_direct_gui_command,
            looks_like_local_access_refusal=self._looks_like_local_access_refusal,
            logger=self._resolve_backend_attr("logger", logger),
            session_id=self.session_id,
            model=self.model,
        )

    async def _apply_web_response_fallbacks(
        self,
        text: str,
        *,
        tools: Optional[FunctionToolRegistry],
        tool_run_count: int,
    ) -> str:
        if self._tool_first_live_web_missed:
            self._log_web_fallback_event(
                "tool_first", "fallback_plan", "skip_already_exhausted"
            )
            return text
        return await gui_apply_web_response_fallbacks(
            text=text,
            prompt=self.prompt,
            tools=tools,
            tool_run_count=tool_run_count,
            enable_web_tools=self.enable_web_tools,
            looks_like_open_url_suggestion=self._looks_like_open_url_suggestion,
            should_apply_web_refusal_fallback_cb=self._should_apply_web_refusal_fallback,
            should_force_web_fallback_cb=self._should_force_web_fallback,
            try_open_page_content_fallback=self._try_open_page_content_fallback,
            try_browser_search_fallback=self._try_browser_search_fallback,
            try_web_search_fallback=self._try_web_search_fallback,
            try_web_fetch_fallback=self._try_web_fetch_fallback,
            log_web_fallback_event=self._log_web_fallback_event,
        )

    async def _apply_local_search_response_fallback(
        self,
        text: str,
        *,
        tools: Optional[FunctionToolRegistry],
        tool_run_count: int,
    ) -> str:
        if tool_run_count > 0:
            return text
        if not looks_like_local_search_promise(text):
            return text
        fallback = await try_local_search_fallback(
            prompt=self.prompt,
            fallback_text=text,
            tools=tools,
            emit_progress=self._emit_progress,
        )
        return fallback or text

    async def _try_tool_first_live_web_response(
        self, tools: Optional[FunctionToolRegistry]
    ) -> str:
        log = self._resolve_backend_attr("logger", logger)
        self._web_fallback_results.clear()
        self._live_web_fallback_attempted = False
        self._tool_first_live_web_missed = False
        contextual = contextualize_live_web_prompt(
            self.prompt,
            history_messages=self._load_history_messages(),
            memory_text=self._resolve_backend_attr(
                "read_chat_memory_text", read_chat_memory_text
            )("MEMORY.md"),
        )
        if contextual.source:
            log.info(
                "annolid-bot contextualized live web prompt session=%s model=%s source=%s prompt=%r",
                self.session_id,
                self.model,
                contextual.source,
                contextual.prompt,
            )
        result = await run_tool_first_live_web_response(
            prompt=contextual.prompt,
            tools=tools,
            enable_web_tools=self.enable_web_tools,
            apply_web_response_fallbacks=self._apply_web_response_fallbacks_for_router,
            try_browser_search_fallback=self._try_browser_search_fallback,
            try_web_search_fallback=self._try_web_search_fallback,
            try_web_fetch_fallback=self._try_web_fetch_fallback,
            sanitize_text=gui_sanitize_final_response_text,
            log_web_fallback_event=self._log_web_fallback_event,
            emit_progress=self._emit_progress,
            logger=log,
            session_id=self.session_id,
            model=self.model,
        )
        self._tool_first_live_web_missed = bool(result.attempted and not result.text)
        if self._tool_first_live_web_missed:
            self._emit_progress(
                "Web tools returned no usable result; asking the configured model"
            )
        return result.text

    async def _apply_web_response_fallbacks_for_router(
        self,
        text: str,
        tools: Optional[FunctionToolRegistry],
        tool_run_count: int,
    ) -> str:
        return await self._apply_web_response_fallbacks(
            text, tools=tools, tool_run_count=tool_run_count
        )

    def _log_web_fallback_event(self, stage: str, step: str, outcome: str) -> None:
        log = self._resolve_backend_attr("logger", logger)
        log_fn = log.debug if outcome == "miss" else log.info
        log_fn(
            "annolid-bot web fallback session=%s model=%s stage=%s step=%s outcome=%s",
            self.session_id,
            self.model,
            stage,
            step,
            outcome,
        )

    def _should_apply_web_refusal_fallback(self, text: str) -> bool:
        return gui_should_apply_web_refusal_fallback(
            text,
            looks_like_web_access_refusal=self._looks_like_web_access_refusal,
            looks_like_knowledge_gap_response=self._looks_like_knowledge_gap_response,
        )

    def _should_force_web_fallback(self, prompt: str, text: str) -> bool:
        return should_force_web_fallback(
            prompt,
            text,
            looks_like_web_lookup_promise_fn=looks_like_web_lookup_promise,
            should_attach_live_web_context_fn=should_attach_live_web_context,
        )

    def _apply_pdf_response_fallback(self, text: str, *, tool_run_count: int) -> str:
        return gui_apply_pdf_response_fallback(
            text,
            prompt=self.prompt,
            tool_run_count=tool_run_count,
            looks_like_local_access_refusal=self._looks_like_local_access_refusal,
            looks_like_open_pdf_suggestion=self._looks_like_open_pdf_suggestion,
            looks_like_pdf_read_promise=self._looks_like_pdf_read_promise,
            looks_like_pdf_phrase_miss_response=self._looks_like_pdf_phrase_miss_response,
            looks_like_pdf_summary_request=self._looks_like_pdf_summary_request,
            try_open_pdf_content_fallback=self._try_open_pdf_content_fallback,
        )

    def _replace_unresolved_action_promise(self, text: str) -> str:
        return gui_replace_unresolved_pdf_action_promise(
            text,
            looks_like_pdf_read_promise=self._looks_like_pdf_read_promise,
            get_pdf_state=self._tool_gui_pdf_get_state,
        )

    def _apply_empty_ollama_recovery(
        self,
        text: str,
        *,
        used_direct_gui_fallback: bool,
        direct_gui_text: str,
    ) -> Tuple[str, bool]:
        return gui_apply_empty_ollama_recovery(
            text,
            provider=self.provider,
            model=self.model,
            used_direct_gui_fallback=used_direct_gui_fallback,
            direct_gui_text=direct_gui_text,
            recover_with_plain_ollama_reply=self._recover_with_plain_ollama_reply,
            ollama_mark_plain_mode=self._resolve_backend_attr(
                "ollama_mark_plain_mode", ollama_mark_plain_mode
            ),
        )

    def _ensure_non_empty_final_text(self, text: str) -> str:
        if not str(text or "").strip() and (
            self._tool_first_live_web_missed
            or self._live_web_fallback_attempted
            or bool(self._web_fallback_results)
        ):
            return self._live_web_failure_message()
        return gui_ensure_non_empty_final_text(
            text, provider=self.provider, model=self.model
        )

    def _finalize_live_web_text(self, text: str, *, tool_run_count: int) -> str:
        failed_lookup = bool(self._web_fallback_results) and not any(
            result.succeeded for result in self._web_fallback_results
        )
        if should_return_live_web_failure(
            text,
            tool_first_missed=bool(self._tool_first_live_web_missed),
            failed_lookup=failed_lookup,
            tool_run_count=tool_run_count,
            is_web_refusal_fn=self._should_apply_web_refusal_fallback,
        ):
            return self._live_web_failure_message()
        return text

    def _live_web_failure_message(self) -> str:
        return tool_first_live_web_error_message(
            self.prompt,
            attempts=tuple(self._web_fallback_results),
            provider=self.provider,
            model=self.model,
            model_was_called=self._model_was_called,
        )

    def _log_agent_result(
        self,
        result: Any,
        used_recovery: bool,
        used_direct_gui_fallback: bool,
    ) -> None:
        gui_log_agent_result(
            logger=self._resolve_backend_attr("logger", logger),
            session_id=self.session_id,
            provider=self.provider,
            model=self.model,
            result=result,
            used_recovery=used_recovery,
            used_direct_gui_fallback=used_direct_gui_fallback,
        )

    @staticmethod
    def _looks_like_local_access_refusal(text: str) -> bool:
        return looks_like_local_access_refusal(text)

    @staticmethod
    def _looks_like_web_access_refusal(text: str) -> bool:
        return looks_like_web_access_refusal(text)

    @staticmethod
    def _looks_like_knowledge_gap_response(text: str) -> bool:
        return looks_like_knowledge_gap_response(text)

    @staticmethod
    def _looks_like_open_url_suggestion(text: str) -> bool:
        return looks_like_open_url_suggestion(text)

    @staticmethod
    def _looks_like_open_pdf_suggestion(text: str) -> bool:
        return looks_like_open_pdf_suggestion(text)

    @staticmethod
    def _looks_like_pdf_read_promise(text: str) -> bool:
        return looks_like_pdf_read_promise(text)

    @staticmethod
    def _looks_like_pdf_phrase_miss_response(text: str) -> bool:
        return looks_like_pdf_phrase_miss_response(text)

    @staticmethod
    def _looks_like_pdf_summary_request(text: str) -> bool:
        return looks_like_pdf_summary_request(text)

    @staticmethod
    def _extract_web_urls(text: str) -> List[str]:
        return extract_web_urls(text)

    def _candidate_web_urls_for_prompt(self, prompt: str) -> List[str]:
        return candidate_web_urls_for_prompt(
            prompt,
            extract_web_urls=self._extract_web_urls,
            load_history_messages=self._load_history_messages,
        )

    @staticmethod
    def _build_extractive_summary(
        text: str,
        *,
        max_sentences: int = 6,
        max_chars: int = 1200,
    ) -> str:
        return build_extractive_summary(
            text, max_sentences=max_sentences, max_chars=max_chars
        )

    def _build_llm_pdf_summary(
        self,
        text: str,
        *,
        max_chars: int = 1800,
        pdf_path: str = "",
    ) -> str:
        llm_cache = getattr(self, "_pdf_llm_summary_cache", None)
        if not isinstance(llm_cache, dict):
            llm_cache = {}
            self._pdf_llm_summary_cache = llm_cache
        return build_llm_pdf_summary_text(
            text=text,
            prompt=self.prompt,
            provider=self.provider,
            model=self.model,
            settings=self.settings,
            session_id=self.session_id,
            max_chars=max_chars,
            pdf_path=pdf_path,
            llm_cache=llm_cache,
            provider_dependency_error=self._provider_dependency_error,
            resolve_provider_kind=self._resolve_backend_attr(
                "resolve_chat_provider_kind", resolve_chat_provider_kind
            ),
            build_source_candidates=build_llm_summary_source_candidates,
            build_ollama_llm_callable=self._build_ollama_llm_callable,
            run_async=self._run_async,
            run_openai=self._resolve_backend_attr("run_chat_openai", run_chat_openai),
            run_gemini=self._resolve_backend_attr("run_chat_gemini", run_chat_gemini),
            agent_loop_llm_timeout_seconds=self._agent_loop_llm_timeout_seconds,
            looks_like_pdf_read_promise=self._looks_like_pdf_read_promise,
            logger_obj=self._resolve_backend_attr("logger", logger),
        )

    @staticmethod
    def _run_sync_call_loop_safe(func: Callable[..., Any], /, **kwargs: Any) -> Any:
        return run_sync_call_loop_safe(func, **kwargs)

    async def _try_web_fetch_fallback(
        self, prompt: str, tools: Optional[FunctionToolRegistry]
    ) -> str:
        result = await try_web_fetch_fallback_result(
            prompt=prompt,
            tools=tools,
            candidate_urls_for_prompt=self._candidate_web_urls_for_prompt,
            build_summary=self._build_extractive_summary,
            emit_progress=self._emit_progress,
        )
        return self._record_web_fallback_result(result)

    async def _try_web_search_fallback(
        self, prompt: str, tools: Optional[FunctionToolRegistry]
    ) -> str:
        result = await try_web_search_fallback_result(
            prompt=prompt,
            tools=tools,
            emit_progress=self._emit_progress,
        )
        return self._record_web_fallback_result(result)

    @staticmethod
    def _extract_page_text_from_web_steps(payload: Dict[str, Any]) -> str:
        return extract_page_text_from_web_steps(payload)

    async def _try_browser_search_fallback(
        self, prompt: str, tools: Optional[FunctionToolRegistry]
    ) -> str:
        result = await try_browser_search_fallback_result(
            prompt=prompt,
            tools=tools,
            emit_progress=self._emit_progress,
            build_summary=self._build_extractive_summary,
        )
        return self._record_web_fallback_result(result)

    def _record_web_fallback_result(self, result: WebFallbackResult) -> str:
        self._web_fallback_results.append(result)
        if result.attempted:
            self._live_web_fallback_attempted = True
        return result.text

    def _try_open_page_content_fallback(self) -> str:
        return try_open_page_content_fallback(
            prompt=self.prompt,
            get_state=self._tool_gui_web_get_state,
            get_dom_text=self._tool_gui_web_get_dom_text,
            should_use_open_page_fallback=self._should_use_open_page_fallback,
            topic_tokens=self._topic_tokens,
            build_summary=self._build_extractive_summary,
        )

    def _try_open_pdf_content_fallback(self) -> str:
        return self._summarize_active_pdf_with_cache()

    def _summarize_active_pdf_with_cache_compat(
        self, *, max_pages: int, max_extract_chars: int
    ) -> str:
        try:
            return self._summarize_active_pdf_with_cache(
                max_pages=max_pages, max_extract_chars=max_extract_chars
            )
        except TypeError:
            return self._summarize_active_pdf_with_cache()

    def _summarize_active_pdf_with_cache(
        self, *, max_pages: int = 80, max_extract_chars: int = 350000
    ) -> str:
        return self._resolve_backend_attr(
            "gui_summarize_active_pdf_with_cache", gui_summarize_active_pdf_with_cache
        )(
            workspace=self.workspace,
            get_pdf_state=self._tool_gui_pdf_get_state,
            build_summary=self._build_extractive_summary,
            build_llm_summary=self._build_llm_pdf_summary,
            require_llm_summary=True,
            max_pages=max(1, min(int(max_pages or 80), 200)),
            max_extract_chars=max(
                10000, min(int(max_extract_chars or 350000), 2000000)
            ),
            on_telemetry=self._log_pdf_summary_telemetry,
        )

    def _upgrade_pdf_summary_response(self, text: str) -> str:
        if not self._looks_like_pdf_summary_request(self.prompt):
            return text
        if text and not gui_looks_like_raw_pdf_extract_response(text):
            if not self._looks_like_pdf_read_promise(text):
                return text
        if text and self._looks_like_pdf_read_promise(text):
            self._emit_progress("Converting PDF read promise into concrete summary")
        elif text and gui_looks_like_raw_pdf_extract_response(text):
            self._emit_progress("Compressing raw PDF extraction into summary")
        upgraded = self._summarize_active_pdf_with_cache()
        return upgraded or text

    def _recover_with_plain_ollama_reply(self) -> str:
        importlib_mod = self._resolve_backend_attr("importlib", importlib)
        return recover_with_plain_ollama_reply(
            prompt=self.prompt,
            image_path=self.image_path,
            model=self.model,
            settings=self.settings,
            logger=self._resolve_backend_attr("logger", logger),
            import_module=importlib_mod.import_module,
            first_timeout_s=self._ollama_plain_recovery_timeout_seconds(),
            nudge_timeout_s=self._ollama_plain_recovery_nudge_timeout_seconds(),
        )

    def _build_compact_system_prompt(
        self,
        workspace: Path,
        *,
        allowed_read_roots: Optional[List[str]] = None,
        allow_web_tools: Optional[bool] = None,
        available_tool_names: Optional[List[str]] = None,
        selected_skill_names: Optional[List[str]] = None,
        selected_tool_names: Optional[List[str]] = None,
        tool_policy_profile: str = "",
        tool_policy_source: str = "",
        include_workspace_docs: bool = True,
    ) -> str:
        prompt = build_gui_compact_system_prompt(
            inputs=PromptBuildInputs(
                workspace=workspace,
                prompt=self.prompt,
                enable_web_tools=self.enable_web_tools,
                enable_ollama_fallback=getattr(self, "enable_ollama_fallback", False),
                allowed_read_roots=allowed_read_roots,
                allow_web_tools=allow_web_tools,
                available_tool_names=available_tool_names,
                relevant_skills=suggest_relevant_skills_for_prompt(
                    workspace, self.prompt
                ),
                tool_policy_profile=tool_policy_profile,
                tool_policy_source=tool_policy_source,
                include_workspace_docs=include_workspace_docs,
                now=datetime.now(),
            ),
            read_text_limited=_read_text_limited_cached,
            list_skill_names=_list_workspace_skill_names_cached,
            should_attach_live_web_context=self._should_attach_live_web_context,
            should_attach_live_pdf_context=self._should_attach_live_pdf_context,
            should_attach_tracking_stats_context=self._should_attach_tracking_stats_context,
            build_live_web_context_prompt_block=self._build_live_web_context_prompt_block,
            build_live_pdf_context_prompt_block=self._build_live_pdf_context_prompt_block,
        )
        return _append_selected_capabilities_prompt(
            prompt,
            selected_skill_names=selected_skill_names,
            selected_tool_names=selected_tool_names,
        )

    @staticmethod
    def _contains_hint(text: str, hints: Tuple[str, ...]) -> bool:
        return contains_hint(text, hints)

    @staticmethod
    def _looks_like_url_request(text: str) -> bool:
        return looks_like_url_request(text)

    def _should_attach_live_web_context(self, prompt: str) -> bool:
        return should_attach_live_web_context(prompt)

    def _should_attach_live_pdf_context(self, prompt: str) -> bool:
        return should_attach_live_pdf_context(prompt)

    def _should_attach_tracking_stats_context(self, prompt: str) -> bool:
        return should_attach_tracking_stats_context(prompt)

    def _should_use_open_page_fallback(self, prompt: str) -> bool:
        return self._should_attach_live_web_context(prompt)

    @staticmethod
    def _topic_tokens(text: str) -> List[str]:
        return topic_tokens(text)

    def _build_live_web_context_prompt_block(
        self, *, include_snapshot: bool = True
    ) -> str:
        return build_live_web_context_prompt_block(
            get_state=self._tool_gui_web_get_state,
            get_dom_text=self._tool_gui_web_get_dom_text,
            include_snapshot=include_snapshot,
        )

    def _build_live_pdf_context_prompt_block(
        self, *, include_snapshot: bool = True, prompt: str = ""
    ) -> str:
        return build_live_pdf_context_prompt_block(
            get_state=self._tool_gui_pdf_get_state,
            get_text=self._tool_gui_pdf_get_text,
            prompt=str(prompt or self.prompt or ""),
            include_snapshot=include_snapshot,
        )

    def _build_ollama_llm_callable(self):
        return build_gui_ollama_llm_callable(
            prompt=self.prompt,
            settings=self.settings,
            prompt_may_need_tools=self._prompt_may_need_tools,
            logger=self._resolve_backend_attr("logger", logger),
            tool_request_timeout_s=self._ollama_agent_tool_timeout_seconds(),
            plain_request_timeout_s=self._ollama_agent_plain_timeout_seconds(),
        )

    @classmethod
    def _collect_ollama_stream(
        cls, stream_iter: Any
    ) -> Tuple[str, List[Dict[str, Any]], str]:
        return collect_gui_ollama_stream(stream_iter)

    @staticmethod
    def _parse_ollama_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
        return parse_gui_ollama_tool_calls(raw_calls)

    @staticmethod
    def _normalize_messages_for_ollama(
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return normalize_gui_messages_for_ollama(messages)

    @staticmethod
    def _extract_ollama_text(response: Dict[str, Any]) -> str:
        return extract_gui_ollama_text(response)

    @staticmethod
    def _format_tool_trace(tool_runs: Any) -> str:
        return format_gui_tool_trace(tool_runs)

    @staticmethod
    def _prompt_may_need_tools(prompt: str) -> bool:
        return prompt_may_need_tools(prompt)

    @staticmethod
    def _prompt_may_need_mcp(prompt: str) -> bool:
        return prompt_may_need_mcp(prompt)


__all__ = [
    "StreamingChatProvidersMixin",
    "_TaskCancelledError",
    "format_final_text_with_tool_trace",
    "is_cancelled_message_allowed",
    "normalize_turn_status",
    "resolve_cli_runtime_label",
    "resolve_configured_mcp_servers",
    "should_return_live_web_failure",
    "should_skip_direct_gui_fallback_for_pdf",
]
