from __future__ import annotations

import contextlib
import importlib as importlib
import logging
from pathlib import Path
from threading import Event
import time
from typing import Any, Dict, List, Optional, Tuple

from qtpy import QtCore
from qtpy.QtCore import QRunnable

from annolid.gui.widgets.ai_chat_backend_pdf_mixin import StreamingChatPdfMixin
from annolid.gui.widgets.ai_chat_backend_video_mixin import StreamingChatVideoMixin
from annolid.gui.widgets.ai_chat_prompts import (
    InboundChatMessage as InboundChatMessage,
    NormalizedInboundPayload as NormalizedInboundPayload,
    SENSITIVE_APPROVAL_ARG_TOKENS as SENSITIVE_APPROVAL_ARG_TOKENS,
    _AgentExecutionContext as _AgentExecutionContext,
    _PROMPT_FILE_CACHE as _PROMPT_FILE_CACHE,
    _PROMPT_FILE_CACHE_LOCK as _PROMPT_FILE_CACHE_LOCK,
    _SKILL_DIR_CACHE as _SKILL_DIR_CACHE,
    _SKILL_DIR_CACHE_LOCK as _SKILL_DIR_CACHE_LOCK,
    _append_selected_capabilities_prompt as _append_selected_capabilities_prompt,
    _list_workspace_skill_names_cached as _list_workspace_skill_names_cached,
    _read_text_limited_cached as _read_text_limited_cached,
    append_selected_capabilities_prompt as append_selected_capabilities_prompt,
    build_pdf_summary_cache_key as build_pdf_summary_cache_key,
    build_pdf_summary_prompts as build_pdf_summary_prompts,
    build_tutorial_output_filename as build_tutorial_output_filename,
    format_attachment_context_summary as format_attachment_context_summary,
    list_workspace_skill_names_cached as list_workspace_skill_names_cached,
    normalize_inbound_chat_inputs,
    parse_json_object_lenient as parse_json_object_lenient,
    read_text_limited_cached as read_text_limited_cached,
    render_slash_command_summary as render_slash_command_summary,
    render_tool_run_summary as render_tool_run_summary,
)
from annolid.gui.widgets.ai_chat_providers import (
    StreamingChatProvidersMixin,
    _TaskCancelledError as _TaskCancelledError,
)
from annolid.gui.widgets.ai_chat_tool_runner import StreamingChatToolRunnerMixin
from annolid.infrastructure.agent_config import load_agent_config as load_config
from annolid.infrastructure.agent_workspace import (
    get_agent_workspace_path as get_agent_workspace_path,
)
from annolid.services.agent_update import (
    bot_update_requires_operator_consent as bot_update_requires_operator_consent,
    check_gui_agent_update as check_gui_agent_update,
    has_operator_consent as has_operator_consent,
    operator_consent_phrase as operator_consent_phrase,
    run_agent_update as run_agent_update,
)
from annolid.services.chat_agent_core import (
    AgentMemoryStore,
    BusInboundMessage,
    FunctionToolRegistry,
    PROVIDER_OLLAMA_FORCE_PLAIN_CACHE as _PROVIDER_OLLAMA_FORCE_PLAIN_CACHE,
    PROVIDER_OLLAMA_PLAIN_MODE_COOLDOWN_TURNS as _PROVIDER_OLLAMA_PLAIN_MODE_COOLDOWN_TURNS,
    PROVIDER_OLLAMA_TOOL_SUPPORT_CACHE as _PROVIDER_OLLAMA_TOOL_SUPPORT_CACHE,
    EmailTool,
    clawhub_install_skill as clawhub_install_skill,
    clawhub_search_skills as clawhub_search_skills,
    ollama_mark_plain_mode as ollama_mark_plain_mode,
    ollama_plain_mode_decrement as ollama_plain_mode_decrement,
    ollama_plain_mode_remaining as ollama_plain_mode_remaining,
    resolve_allowed_tools as resolve_allowed_tools,
)
from annolid.services.chat_arxiv import (
    arxiv_search_tool as gui_arxiv_search_tool,
    list_local_pdfs as gui_list_local_pdfs,
    safe_run_arxiv_search as gui_safe_run_arxiv_search,
)
from annolid.services.chat_backend_support import (
    TURN_STATUS_QUEUED,
    WebFallbackResult,
    build_workspace_roots,
    emit_agent_loop_result as emit_agent_loop_result,
    gui_summarize_active_pdf_with_cache as gui_summarize_active_pdf_with_cache,
    looks_like_local_search_promise as looks_like_local_search_promise,
    resolve_video_path_for_roots,
)
from annolid.services.chat_citations import (
    add_citation_raw_tool as gui_add_citation_raw_tool,
    list_citations_tool as gui_list_citations_tool,
    save_citation_tool as gui_save_citation_tool,
)
from annolid.services.chat_context import (
    load_chat_execution_prerequisites,
    prepare_chat_context_tools,
    register_chat_gui_toolset,
)
from annolid.services.chat_controls import (
    run_ai_text_segmentation_tool as gui_run_ai_text_segmentation_tool,
    select_annotation_model_tool as gui_select_annotation_model_tool,
    send_chat_prompt_tool as gui_send_chat_prompt_tool,
    set_ai_text_prompt_tool as gui_set_ai_text_prompt_tool,
    set_chat_model_tool as gui_set_chat_model_tool,
    set_chat_prompt_tool as gui_set_chat_prompt_tool,
    set_frame_tool as gui_set_frame_tool,
    track_next_frames_tool as gui_track_next_frames_tool,
)
from annolid.services.chat_devtools import (
    chat_annolid_run as chat_annolid_run,
    chat_exec_command,
    chat_exec_process,
    chat_exec_start,
    chat_git_diff,
    chat_git_log,
    chat_git_status,
    chat_github_pr_checks,
    chat_github_pr_status,
    chat_list_dir,
    chat_read_file,
)
from annolid.services.chat_filesystem import (
    rename_file_tool as gui_rename_file_tool,
)
from annolid.services.chat_media_probe import (
    build_media_payload as build_media_payload,
    canonical_existing_path as canonical_existing_path,
    describe_image_with_adapter as describe_image_with_adapter,
    extract_camera_source_from_memory_text as extract_camera_source_from_memory_text,
    extract_snapshot_path_from_payload as extract_snapshot_path_from_payload,
    extract_video_probe_summary as extract_video_probe_summary,
    inspect_image_attachment as inspect_image_attachment,
    is_network_camera_source as is_network_camera_source,
    looks_like_network_camera_intent as looks_like_network_camera_intent,
    normalize_camera_probe_source as normalize_camera_probe_source,
    normalize_email_recipient as normalize_email_recipient,
    probe_stream_source as probe_stream_source,
    prompt_requests_camera_email as prompt_requests_camera_email,
    resolve_camera_source_by_intent as resolve_camera_source_by_intent,
    select_first_valid_email_recipient,
    select_preferred_camera_source as select_preferred_camera_source,
    send_camera_snapshot_email,
)
from annolid.services.chat_provider_runtime import (
    build_chat_agent_loop,
    chat_agent_loop_llm_timeout_seconds,
    chat_agent_loop_tool_timeout_seconds,
    chat_browser_first_for_web,
    chat_fast_mode_timeout_seconds,
    chat_provider_dependency_error,
    format_chat_dependency_error,
    format_chat_provider_config_error,
    has_chat_image_context,
    is_chat_provider_config_error,
    log_chat_runtime_timeouts,
    resolve_chat_provider_kind,
    run_chat_fast_mode,
    run_chat_fast_provider_chat,
    run_chat_gemini,
    run_chat_ollama,
    run_chat_openai,
    run_chat_provider_fallback,
)
from annolid.services.chat_realtime import (
    check_stream_source_tool as gui_check_stream_source_tool,
    get_realtime_status_tool as gui_get_realtime_status_tool,
    list_log_files_tool as gui_list_log_files_tool,
    list_logs_tool as gui_list_logs_tool,
    list_realtime_logs_tool as gui_list_realtime_logs_tool,
    list_realtime_models_tool as gui_list_realtime_models_tool,
    open_log_folder_tool as gui_open_log_folder_tool,
    read_log_file_tool as gui_read_log_file_tool,
    remove_log_folder_tool as gui_remove_log_folder_tool,
    search_logs_tool as gui_search_logs_tool,
    start_realtime_stream_tool as gui_start_realtime_stream_tool,
    stop_realtime_stream_tool as gui_stop_realtime_stream_tool,
)
from annolid.services.chat_runtime import (
    build_chat_pdf_search_roots,
    build_chat_vcs_read_roots,
    get_chat_attachment_roots,
    get_chat_camera_snapshots_dir,
    get_chat_email_defaults,
    get_chat_realtime_defaults,
    get_chat_tutorials_dir,
    get_chat_workspace,
    read_chat_memory_text,
    resolve_chat_local_file_path,
    resolve_chat_pdf_path,
)
from annolid.services.chat_session import (
    PersistentSessionStore,
    clear_chat_session as clear_chat_session_service,
    emit_chat_chunk,
    emit_chat_final,
    emit_chat_media,
    emit_chat_progress,
    emit_chat_thinking,
    get_chat_session_store,
    load_chat_history_messages,
    persist_chat_turn,
)
from annolid.services.chat_shape_files import (
    delete_shapes_in_annotation_tool as gui_delete_shapes_in_annotation_tool,
    list_shapes_in_annotation_tool as gui_list_shapes_in_annotation_tool,
    relabel_shapes_in_annotation_tool as gui_relabel_shapes_in_annotation_tool,
)
from annolid.services.chat_shapes import (
    delete_selected_shapes_tool as gui_delete_selected_shapes_tool,
    list_shapes_tool as gui_list_shapes_tool,
    select_shapes_tool as gui_select_shapes_tool,
    set_selected_shape_label_tool as gui_set_selected_shape_label_tool,
)
from annolid.services.chat_video import (
    label_chat_behavior_segments_tool,
    open_chat_video_tool,
    process_chat_video_behaviors_tool as process_chat_video_behaviors_tool,
    resolve_chat_video_path_for_gui_tool,
    score_chat_aggression_bouts_tool as score_chat_aggression_bouts_tool,
    segment_track_chat_video_tool,
)
from annolid.services.chat_web_pdf import (
    capture_chat_web_screenshot,
    click_chat_web,
    describe_chat_web_view,
    extract_chat_first_web_url,
    extract_chat_web_structured,
    find_chat_pdf_sections,
    find_chat_web_forms,
    get_chat_pdf_state,
    get_chat_pdf_text,
    get_chat_web_dom_text,
    get_chat_web_state,
    open_chat_in_browser_tool,
    open_chat_pdf_tool,
    open_chat_url_tool,
    run_chat_web_steps,
    scroll_chat_web,
    type_chat_web,
)
from annolid.services.chat_widget_bridge import (
    build_chat_gui_context_payload,
    execute_chat_direct_gui_command,
    get_chat_widget_action_result,
    invoke_chat_widget_json_slot,
    invoke_chat_widget_slot,
    run_chat_awaitable_sync,
)
from annolid.utils.citations import (
    entry_to_dict,
    load_bibtex,
    parse_bibtex,
    save_bibtex,
    search_entries,
    upsert_entry,
    validate_citation_metadata as validate_citation_metadata,
)
from annolid.utils.llm_settings import resolve_agent_runtime_config
from annolid.utils.logger import logger

# Backward-compat alias used by tests that monkeypatch invokeMethod.
QMetaObject = QtCore.QMetaObject

_GUI_ALWAYS_DISABLED_TOOLS = {"spawn", "message"}
_GUI_WEB_TOOLS = {"web_search", "web_fetch"}
# Backward-compat aliases retained for tests/internal callers that reference
# backend module globals directly.
_OLLAMA_TOOL_SUPPORT_CACHE = _PROVIDER_OLLAMA_TOOL_SUPPORT_CACHE
_OLLAMA_FORCE_PLAIN_CACHE = _PROVIDER_OLLAMA_FORCE_PLAIN_CACHE
_OLLAMA_PLAIN_MODE_COOLDOWN_TURNS = _PROVIDER_OLLAMA_PLAIN_MODE_COOLDOWN_TURNS


def clear_chat_session(session_id: str) -> None:
    """Clear persisted chat history/facts for a specific GUI session."""
    clear_chat_session_service(session_id)


class StreamingChatTask(
    StreamingChatProvidersMixin,
    StreamingChatToolRunnerMixin,
    StreamingChatPdfMixin,
    StreamingChatVideoMixin,
    QRunnable,
):
    """Stream a chat response from the selected provider back to a widget."""

    def __init__(
        self,
        prompt: str,
        image_path: Optional[str] = None,
        widget=None,
        model: str = "llama3.2-vision:latest",
        provider: str = "ollama",
        settings: Optional[Dict[str, Any]] = None,
        session_id: str = "gui:annolid_bot:default",
        session_store: Optional[PersistentSessionStore] = None,
        show_tool_trace: bool = False,
        enable_web_tools: bool = True,
        chat_mode: str = "default",
        inbound: Optional[Any] = None,
    ):
        super().__init__()
        normalized = normalize_inbound_chat_inputs(
            prompt=prompt,
            image_path=image_path,
            model=model,
            provider=provider,
            settings=settings,
            session_id=session_id,
            show_tool_trace=show_tool_trace,
            enable_web_tools=enable_web_tools,
            chat_mode=chat_mode,
            inbound=inbound,
            bus_message_cls=BusInboundMessage,
        )
        self.prompt = normalized.prompt
        self.image_path = normalized.image_path
        self.model = normalized.model
        self.provider = normalized.provider
        self.settings = normalized.settings
        self.session_id = normalized.session_id
        self.show_tool_trace = normalized.show_tool_trace
        self.enable_web_tools = normalized.enable_web_tools
        self.chat_mode = normalized.chat_mode
        self.selected_skill_names = normalized.selected_skill_names
        self.selected_tool_names = normalized.selected_tool_names
        self.inbound = inbound
        self.widget = widget
        self.session_store = session_store or get_chat_session_store()
        self.workspace = get_chat_workspace()
        self.workspace_memory = AgentMemoryStore(self.workspace)
        runtime_cfg = resolve_agent_runtime_config(profile="playground")
        self.max_history_messages = int(runtime_cfg.max_history_messages)
        self._last_progress_update: str = ""
        self._captured_thinking_chunks: List[str] = []
        self._captured_media_items: List[Dict[str, Any]] = []
        self._canvas_loaded_media_paths: set[str] = set()
        self._turn_started_at: float = time.time()
        self._cancel_event = Event()
        self._cancelled_notice_emitted = False
        self._live_web_fallback_attempted = False
        self._tool_first_live_web_missed = False
        self._model_was_called = False
        self._web_fallback_results: List[WebFallbackResult] = []
        self._last_tool_permission_context: Optional[Any] = None
        self.turn_id = self._build_turn_id(inbound=inbound)
        self._turn_status = TURN_STATUS_QUEUED

    def _run_provider_fallback(self, original_error: Exception) -> None:
        run_chat_provider_fallback(
            **self._build_provider_fallback_kwargs(original_error)
        )

    @staticmethod
    def _is_provider_config_error(exc: Exception | str) -> bool:
        return is_chat_provider_config_error(exc)

    def _format_provider_config_error(self, raw_error: str) -> str:
        return format_chat_provider_config_error(raw_error, provider=self.provider)

    def _has_image_context(self) -> bool:
        return has_chat_image_context(self.image_path)

    def _run_fast_mode(self) -> None:
        run_chat_fast_mode(
            chat_mode=self.chat_mode,
            run_fast_provider_chat=lambda include_image,
            include_history: self._run_fast_provider_chat(
                include_image=include_image,
                include_history=include_history,
            ),
        )

    def _run_fast_provider_chat(
        self, *, include_image: bool, include_history: bool
    ) -> None:
        run_chat_fast_provider_chat(
            **self._build_fast_provider_chat_kwargs(
                include_image=include_image, include_history=include_history
            )
        )

    def _fast_mode_timeout_seconds(self) -> float:
        return chat_fast_mode_timeout_seconds(self.settings)

    def _agent_loop_llm_timeout_seconds(self, *, prompt_needs_tools: bool) -> float:
        return chat_agent_loop_llm_timeout_seconds(
            settings=self.settings,
            provider=self.provider,
            prompt_needs_tools=prompt_needs_tools,
        )

    def _agent_loop_tool_timeout_seconds(self) -> float:
        return chat_agent_loop_tool_timeout_seconds(
            settings=self.settings, provider=self.provider, prompt=self.prompt
        )

    def _browser_first_for_web(self) -> bool:
        return chat_browser_first_for_web(self.settings)

    def _provider_dependency_error(self) -> Optional[str]:
        return chat_provider_dependency_error(
            settings=self.settings, provider=self.provider
        )

    def _format_dependency_error(self, raw_error: str) -> str:
        return format_chat_dependency_error(
            raw_error=raw_error, settings=self.settings, provider=self.provider
        )

    def _emit_chunk(self, chunk: str) -> None:
        if self._is_cancel_requested():
            return
        emit_chat_chunk(widget=self.widget, chunk=chunk, turn_id=self.turn_id)

    def _emit_thinking(self, chunk: str) -> None:
        if self._is_cancel_requested():
            return
        text = str(chunk or "")
        if not text:
            return
        chunks = getattr(self, "_captured_thinking_chunks", None)
        if isinstance(chunks, list):
            chunks.append(text)
        emit_chat_thinking(widget=self.widget, chunk=text, turn_id=self.turn_id)

    def _emit_media(self, items: List[Dict[str, Any]]) -> None:
        if self._is_cancel_requested() or not items:
            return
        captured = getattr(self, "_captured_media_items", None)
        if isinstance(captured, list):
            existing_paths = {str(r.get("path") or "") for r in captured}
            for item in items:
                p = str(item.get("path") or "")
                if p and p not in existing_paths:
                    captured.append(dict(item))
                    existing_paths.add(p)
        emit_chat_media(widget=self.widget, items=items, turn_id=self.turn_id)

    def _attach_media_to_last_assistant_history(
        self, items: List[Dict[str, Any]]
    ) -> None:
        if not items or self.session_store is None:
            return
        try:
            history = list(self.session_store.get_history(self.session_id) or [])
            if not history:
                return
            for idx in range(len(history) - 1, -1, -1):
                if str(history[idx].get("role") or "") == "assistant":
                    clean_media = [
                        {
                            "path": str(item.get("path") or ""),
                            "kind": str(item.get("kind") or ""),
                            "label": str(item.get("label") or ""),
                        }
                        for item in items
                        if str(item.get("path") or "").strip()
                    ]
                    if clean_media:
                        updated = [dict(row) for row in history]
                        updated[idx]["media"] = clean_media
                        self.session_store.clear_history(self.session_id)
                        self.session_store.append_history(
                            self.session_id,
                            updated,
                            max_messages=self.max_history_messages,
                        )
                    return
        except Exception:
            logger.debug(
                "Failed attaching media items to session history", exc_info=True
            )

    def _surface_generated_media(
        self,
        *,
        tool_runs: Any,
        final_text: str,
        extra_media_paths: Any = None,
        persist_on_last_assistant: bool = True,
    ) -> List[Dict[str, Any]]:
        """Detect generated images/videos, display them inline, and load primary media onto canvas."""
        from annolid.services.chat_media_gen import (
            extract_chat_generated_media,
            select_chat_primary_canvas_media,
        )

        allowed_roots = (
            self._resolve_effective_allowed_read_roots()
            if hasattr(self, "_resolve_effective_allowed_read_roots")
            else []
        )
        exclude_paths: List[str] = []
        input_img = str(getattr(self, "image_path", "") or "").strip()
        if input_img:
            exclude_paths.append(input_img)
        items = extract_chat_generated_media(
            tuple(tool_runs or ()),
            final_text=str(final_text or ""),
            workspace=getattr(self, "workspace", None),
            allowed_read_roots=allowed_roots,
            exclude_paths=exclude_paths,
            extra_media_paths=tuple(extra_media_paths or ()),
            turn_started_at=getattr(self, "_turn_started_at", None),
        )
        if not items:
            return []
        self._emit_media(items)
        if persist_on_last_assistant:
            self._attach_media_to_last_assistant_history(items)

        primary = select_chat_primary_canvas_media(items)
        if primary and self.widget is not None:
            path_str = str(primary.get("path") or "").strip()
            kind = str(primary.get("kind") or "").strip().lower()
            loaded_set = getattr(self, "_canvas_loaded_media_paths", None)
            already_loaded = isinstance(loaded_set, set) and path_str in loaded_set
            if path_str and not already_loaded:
                slot = "bot_open_video" if kind == "video" else "bot_open_image"
                ok = self._invoke_widget_slot(slot, QtCore.Q_ARG(str, path_str))
                if ok and isinstance(loaded_set, set):
                    loaded_set.add(path_str)
        return items

    def _handle_agent_loop_event(self, event: Dict[str, Any]) -> None:
        if self._is_cancel_requested() or not isinstance(event, dict):
            return
        ev_type = str(event.get("type") or "").strip().lower()
        if ev_type == "thinking_delta":
            delta = str(event.get("delta") or "")
            if delta:
                self._emit_thinking(delta)

    def _emit_progress(self, update: str) -> None:
        if self._is_cancel_requested():
            return
        self._last_progress_update = emit_chat_progress(
            widget=self.widget,
            update=update,
            last_progress_update=self._last_progress_update,
            turn_id=self.turn_id,
            turn_status=self._turn_status,
        )

    def _emit_final(
        self, message: str, *, is_error: bool, error_type: str = ""
    ) -> None:
        if not self._prepare_emit_final(message, is_error=is_error):
            return
        emit_chat_final(
            widget=self.widget,
            message=message,
            is_error=is_error,
            emit_progress_cb=self._emit_progress,
            turn_id=self.turn_id,
            turn_status=self._turn_status,
            error_type=str(error_type or "").strip().lower(),
        )

    def _load_history_messages(self) -> List[Dict[str, Any]]:
        return load_chat_history_messages(
            session_store=self.session_store,
            session_id=self.session_id,
            max_history_messages=self.max_history_messages,
        )

    def _persist_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        persist_session_history: bool = True,
    ) -> None:
        if self._is_cancel_requested():
            return
        captured_thinking = "".join(
            getattr(self, "_captured_thinking_chunks", []) or []
        ).strip()
        captured_media = list(getattr(self, "_captured_media_items", []) or [])
        persist_chat_turn(
            user_text=user_text,
            assistant_text=assistant_text,
            session_id=self.session_id,
            session_store=self.session_store,
            max_history_messages=self.max_history_messages,
            workspace_memory=self.workspace_memory,
            persist_session_history=persist_session_history,
            thinking_text=captured_thinking,
            media_items=captured_media or None,
        )

    async def _run_agent_loop_async(self) -> bool:
        self._raise_if_cancelled()
        if await self._try_execute_direct_gui_command():
            return True
        self._raise_if_cancelled()
        provider_kind_name = resolve_chat_provider_kind(
            settings=self.settings, provider=self.provider
        )
        return await self._run_agent_loop_with_provider_kind(provider_kind_name)

    def _log_runtime_timeouts(self, *, prompt_needs_tools: bool) -> None:
        log_chat_runtime_timeouts(
            logger=logger,
            session_id=self.session_id,
            model=self.model,
            loop_llm_s=self._agent_loop_llm_timeout_seconds(
                prompt_needs_tools=prompt_needs_tools
            ),
            loop_tool_s=self._agent_loop_tool_timeout_seconds(),
            ollama_tool_s=self._ollama_agent_tool_timeout_seconds(),
            ollama_plain_s=self._ollama_agent_plain_timeout_seconds(),
            recover_s=self._ollama_plain_recovery_timeout_seconds(),
            recover_nudge_s=self._ollama_plain_recovery_nudge_timeout_seconds(),
        )

    async def _request_destructive_tool_approval(
        self, tool_name: str, args: Dict[str, Any], reason: str
    ) -> bool | Dict[str, Any]:
        inline_result = await self._invoke_inline_destructive_tool_approval(
            tool_name, args, reason
        )
        if isinstance(inline_result, dict):
            approved = bool(inline_result.get("approved", False))
            note = str(inline_result.get("note") or "").strip()
            if note:
                return {"approved": approved, "note": note}
            return approved
        if not await self._invoke_destructive_tool_approval(tool_name, args, reason):
            return False
        result = get_chat_widget_action_result(
            widget=self.widget, action_name="tool_approval"
        )
        if isinstance(result, dict):
            approved = bool(result.get("approved", False))
            note = str(result.get("note") or "").strip()
            if note:
                return {"approved": approved, "note": note}
            return approved
        return False

    def _build_agent_loop_instance(
        self,
        *,
        context: _AgentExecutionContext,
        prompt_needs_tools: bool,
        mcp_servers: Dict[str, Any],
    ):
        return build_chat_agent_loop(
            **self._build_agent_loop_kwargs(
                context=context,
                prompt_needs_tools=prompt_needs_tools,
                mcp_servers=mcp_servers,
            )
        )

    def _load_execution_prerequisites(
        self, profile_t0: float
    ) -> Tuple[Path, Any, List[str], float, float]:
        del profile_t0
        prepared = load_chat_execution_prerequisites()
        return (
            prepared.workspace,
            prepared.agent_cfg,
            prepared.allowed_read_roots,
            prepared.t_after_workspace,
            prepared.t_after_config,
        )

    async def _prepare_context_tools(
        self,
        *,
        include_tools: bool,
        workspace: Path,
        allowed_read_roots: List[str],
        agent_cfg: Any,
    ) -> Tuple[FunctionToolRegistry, str, str, float, float, float, float]:
        prepared = await prepare_chat_context_tools(
            **self._build_prepare_context_tools_kwargs(
                include_tools=include_tools,
                workspace=workspace,
                allowed_read_roots=allowed_read_roots,
                agent_cfg=agent_cfg,
                always_disabled_tools=_GUI_ALWAYS_DISABLED_TOOLS,
                web_tools=_GUI_WEB_TOOLS,
            )
        )
        self._last_tool_permission_context = getattr(
            prepared, "permission_context", None
        )
        return (
            prepared.tools,
            prepared.policy_profile,
            prepared.policy_source,
            prepared.t_after_register,
            prepared.t_after_policy,
            prepared.t_before_register,
            prepared.t_before_policy,
        )

    def _register_gui_tools(self, tools: FunctionToolRegistry) -> None:
        register_chat_gui_toolset(
            tools,
            context_callback=self._build_gui_context_payload,
            image_path_callback=self._get_shared_image_path,
            wrap_tool_callback=self._wrap_tool_callback,
            handlers=self._build_gui_tool_handlers(),
        )

    def _build_gui_context_payload(self) -> Dict[str, Any]:
        return build_chat_gui_context_payload(
            session_id=self.session_id,
            provider=self.provider,
            model=self.model,
            prompt=self.prompt,
            image_path=str(self.image_path or ""),
            widget=self.widget,
            web_state_getter=self._tool_gui_web_get_state,
            pdf_state_getter=self._tool_gui_pdf_get_state,
        )

    def _invoke_widget_slot(self, slot_name: str, *qargs: Any) -> bool:
        return invoke_chat_widget_slot(
            widget=self.widget,
            session_id=self.session_id,
            slot_name=slot_name,
            qargs=qargs,
            logger=logger,
        )

    def _invoke_widget_json_slot(self, slot_name: str, *qargs: Any) -> Dict[str, Any]:
        return invoke_chat_widget_json_slot(
            widget=self.widget,
            invoke_slot=self._invoke_widget_slot,
            slot_name=slot_name,
            qargs=qargs,
        )

    def _tool_gui_open_video(self, path: str) -> Dict[str, Any]:
        payload = open_chat_video_tool(
            path,
            resolve_video_path=self._resolve_video_path_for_gui_tool,
            invoke_open_video=lambda video_path: self._invoke_widget_slot(
                "bot_open_video", QtCore.Q_ARG(str, str(video_path))
            ),
        )
        if isinstance(payload, dict) and payload.get("ok"):
            opened_path = str(
                payload.get("video_path") or payload.get("path") or ""
            ).strip()
            if opened_path:
                loaded_set = getattr(self, "_canvas_loaded_media_paths", None)
                if isinstance(loaded_set, set):
                    try:
                        loaded_set.add(str(Path(opened_path).expanduser().resolve()))
                    except OSError:
                        loaded_set.add(opened_path)
        return payload

    async def _tool_gui_open_url(self, url: str) -> Dict[str, Any]:
        return await open_chat_url_tool(
            url,
            extract_first_web_url_fn=self._extract_first_web_url,
            emit_progress=self._emit_progress,
            run_arxiv_search=lambda query: self._safe_run_arxiv_search(query=query),
            invoke_open_url=lambda target_url: self._invoke_widget_slot(
                "bot_open_url", QtCore.Q_ARG(str, target_url)
            ),
            resolve_local_file=lambda candidate: resolve_chat_local_file_path(
                candidate,
                roots=[
                    Path(self.workspace),
                    *(Path(root) for root in self._vcs_read_roots()),
                ],
            ),
        )

    def _tool_gui_open_in_browser(self, url: str) -> Dict[str, Any]:
        return open_chat_in_browser_tool(
            url,
            extract_first_web_url_fn=self._extract_first_web_url,
            invoke_open_in_browser=lambda target_url: self._invoke_widget_slot(
                "bot_open_in_browser", QtCore.Q_ARG(str, target_url)
            ),
        )

    def _tool_gui_web_get_dom_text(self, max_chars: int = 8000) -> Dict[str, Any]:
        return get_chat_web_dom_text(
            invoke_widget_json_slot=self._invoke_widget_json_slot, max_chars=max_chars
        )

    def _tool_gui_web_get_state(self) -> Dict[str, Any]:
        return get_chat_web_state(invoke_widget_json_slot=self._invoke_widget_json_slot)

    def _tool_gui_web_capture_screenshot(self, max_width: int = 1600) -> Dict[str, Any]:
        return capture_chat_web_screenshot(
            invoke_widget_json_slot=self._invoke_widget_json_slot, max_width=max_width
        )

    def _tool_gui_web_describe_view(self, max_width: int = 1600) -> Dict[str, Any]:
        return describe_chat_web_view(
            invoke_widget_json_slot=self._invoke_widget_json_slot, max_width=max_width
        )

    def _tool_gui_web_extract_structured(
        self,
        fields: List[str] | None = None,
        regex_overrides: Dict[str, str] | None = None,
        selector_hints: Dict[str, str] | None = None,
        extraction_mode: str = "auto",
        max_chars: int = 9000,
        include_excerpt: bool = True,
    ) -> Dict[str, Any]:
        return extract_chat_web_structured(
            get_state=self._tool_gui_web_get_state,
            get_dom_text=self._tool_gui_web_get_dom_text,
            fields=fields,
            regex_overrides=regex_overrides,
            selector_hints=selector_hints,
            extraction_mode=extraction_mode,
            max_chars=max_chars,
            include_excerpt=include_excerpt,
        )

    def _tool_gui_web_click(self, selector: str) -> Dict[str, Any]:
        return click_chat_web(
            invoke_widget_json_slot=self._invoke_widget_json_slot, selector=selector
        )

    def _tool_gui_web_type(
        self, selector: str, text: str, submit: bool = False
    ) -> Dict[str, Any]:
        return type_chat_web(
            invoke_widget_json_slot=self._invoke_widget_json_slot,
            selector=selector,
            text=text,
            submit=submit,
        )

    def _tool_gui_web_scroll(self, delta_y: int = 800) -> Dict[str, Any]:
        return scroll_chat_web(
            invoke_widget_json_slot=self._invoke_widget_json_slot, delta_y=delta_y
        )

    def _tool_gui_web_find_forms(self) -> Dict[str, Any]:
        return find_chat_web_forms(
            invoke_widget_json_slot=self._invoke_widget_json_slot
        )

    async def _tool_gui_web_run_steps(
        self, steps: Any, stop_on_error: bool = True, max_steps: int = 12
    ) -> Dict[str, Any]:
        return await run_chat_web_steps(
            **self._build_web_run_steps_kwargs(
                steps=steps, stop_on_error=stop_on_error, max_steps=max_steps
            )
        )

    @staticmethod
    def _extract_first_web_url(text: str) -> str:
        return extract_chat_first_web_url(
            text, extract_web_urls=StreamingChatTask._extract_web_urls
        )

    def _resolve_pdf_path_for_gui_tool(self, raw_path: str) -> Optional[Path]:
        return resolve_chat_pdf_path(raw_path)

    def _pdf_search_roots(self) -> List[Path]:
        return build_chat_pdf_search_roots()

    def _vcs_read_roots(self) -> List[str]:
        return build_chat_vcs_read_roots()

    async def _tool_gui_open_pdf(self, path: str = "") -> Dict[str, Any]:
        return await open_chat_pdf_tool(
            path,
            extract_pdf_path_candidates=self._extract_pdf_path_candidates,
            extract_web_urls=self._extract_web_urls,
            download_pdf=self._download_pdf_for_gui_tool,
            resolve_pdf_path=self._resolve_pdf_path_for_gui_tool,
            list_available_pdfs=lambda limit: self._list_available_pdfs(limit=limit),
            invoke_open_pdf=lambda resolved_path: self._invoke_widget_slot(
                "bot_open_pdf", QtCore.Q_ARG(str, str(resolved_path))
            ),
            get_pdf_state=self._tool_gui_pdf_get_state,
        )

    def _tool_gui_pdf_get_state(self) -> Dict[str, Any]:
        return get_chat_pdf_state(invoke_widget_json_slot=self._invoke_widget_json_slot)

    def _tool_gui_pdf_get_text(
        self,
        max_chars: int = 8000,
        pages: int = 2,
        start_page: int = 0,
        path: str = "",
    ) -> Dict[str, Any]:
        path_text, open_error = self._prepare_pdf_get_text(path)
        if open_error is not None:
            return open_error
        payload = get_chat_pdf_text(
            invoke_widget_json_slot=self._invoke_widget_json_slot,
            max_chars=max_chars,
            pages=pages,
            start_page=start_page,
            path=path_text,
        )
        if path_text:
            payload["path"] = path_text
        return payload

    def _tool_gui_pdf_find_sections(
        self, max_sections: int = 20, max_pages: int = 12
    ) -> Dict[str, Any]:
        return find_chat_pdf_sections(
            invoke_widget_json_slot=self._invoke_widget_json_slot,
            max_sections=max_sections,
            max_pages=max_pages,
        )

    @staticmethod
    def _run_async(awaitable: Any) -> Any:
        return run_chat_awaitable_sync(awaitable)

    def _resolve_video_path_for_gui_tool(self, raw_path: str) -> Optional[Path]:
        return resolve_chat_video_path_for_gui_tool(
            raw_path,
            widget=self.widget,
            load_config_fn=load_config,
            get_workspace_path_fn=get_agent_workspace_path,
            build_workspace_roots_fn=build_workspace_roots,
            resolve_video_path_for_roots_fn=resolve_video_path_for_roots,
        )

    async def _execute_direct_gui_command(self, prompt: str) -> str:
        command = self._parse_direct_gui_command_with_defaults(prompt)
        if not command:
            return ""
        result = await execute_chat_direct_gui_command(
            prompt=self.prompt,
            parse_direct_gui_command=lambda _prompt: command,
            handlers=self._direct_command_handlers(),
        )
        return self._format_direct_gui_command_result(command, result)

    def _resolve_default_email_recipient(self) -> str:
        candidates = self._collect_host_email_candidates()
        with contextlib.suppress(Exception):
            candidates.append(
                str(get_chat_realtime_defaults().get("bot_email_to", "") or "")
            )
            candidates.append(
                str(get_chat_email_defaults().get("default_to", "") or "")
            )
        return select_first_valid_email_recipient(candidates)

    def _tool_gui_set_frame(self, frame_index: int) -> Dict[str, Any]:
        return gui_set_frame_tool(
            frame_index,
            invoke_set_frame=lambda target_frame: self._invoke_widget_slot(
                "bot_set_frame", QtCore.Q_ARG(int, target_frame)
            ),
        )

    def _tool_gui_set_chat_prompt(self, text: str) -> Dict[str, Any]:
        return gui_set_chat_prompt_tool(
            text,
            invoke_set_chat_prompt=lambda prompt_text: self._invoke_widget_slot(
                "bot_set_chat_prompt", QtCore.Q_ARG(str, prompt_text)
            ),
        )

    def _tool_gui_send_chat_prompt(self) -> Dict[str, Any]:
        return gui_send_chat_prompt_tool(
            invoke_send_chat_prompt=lambda: self._invoke_widget_slot(
                "bot_send_chat_prompt"
            )
        )

    def _tool_gui_set_chat_model(self, provider: str, model: str) -> Dict[str, Any]:
        return gui_set_chat_model_tool(
            provider,
            model,
            invoke_set_chat_model=lambda p, m: self._invoke_widget_slot(
                "bot_set_chat_model", QtCore.Q_ARG(str, p), QtCore.Q_ARG(str, m)
            ),
        )

    def _tool_gui_select_annotation_model(self, model_name: str) -> Dict[str, Any]:
        return gui_select_annotation_model_tool(
            model_name,
            invoke_select_annotation_model=lambda model_text: self._invoke_widget_slot(
                "bot_select_annotation_model", QtCore.Q_ARG(str, model_text)
            ),
        )

    def _tool_gui_track_next_frames(self, to_frame: int) -> Dict[str, Any]:
        return gui_track_next_frames_tool(
            to_frame,
            invoke_track_next_frames=lambda frame: self._invoke_widget_slot(
                "bot_track_next_frames", QtCore.Q_ARG(int, frame)
            ),
        )

    def _tool_gui_list_shapes(
        self,
        label_contains: str = "",
        shape_type: str = "",
        selected_only: bool = False,
        max_results: int = 200,
    ) -> Dict[str, Any]:
        return gui_list_shapes_tool(
            label_contains=label_contains,
            shape_type=shape_type,
            selected_only=selected_only,
            max_results=max_results,
            invoke_widget_json_slot=self._make_json_slot_invoker(str, str, bool, int),
        )

    def _tool_gui_select_shapes(
        self,
        label_contains: str = "",
        shape_type: str = "",
        max_select: int = 20,
        clear_existing: bool = True,
    ) -> Dict[str, Any]:
        return gui_select_shapes_tool(
            label_contains=label_contains,
            shape_type=shape_type,
            max_select=max_select,
            clear_existing=clear_existing,
            invoke_widget_json_slot=self._make_json_slot_invoker(str, str, int, bool),
        )

    def _tool_gui_set_selected_shape_label(self, new_label: str) -> Dict[str, Any]:
        return gui_set_selected_shape_label_tool(
            new_label=new_label,
            invoke_widget_json_slot=self._make_json_slot_invoker(str),
        )

    def _tool_gui_delete_selected_shapes(self) -> Dict[str, Any]:
        return gui_delete_selected_shapes_tool(
            invoke_widget_json_slot=lambda slot_name: self._invoke_widget_json_slot(
                slot_name
            )
        )

    def _tool_gui_list_shapes_in_annotation(
        self, path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        return gui_list_shapes_in_annotation_tool(
            path=path,
            workspace=Path(self.workspace),
            allowed_roots=self._vcs_read_roots(),
            **kwargs,
        )

    def _tool_gui_relabel_shapes_in_annotation(
        self, path: str, old_label: str, new_label: str, **kwargs: Any
    ) -> Dict[str, Any]:
        return gui_relabel_shapes_in_annotation_tool(
            path=path,
            old_label=old_label,
            new_label=new_label,
            workspace=Path(self.workspace),
            allowed_roots=self._vcs_read_roots(),
            **kwargs,
        )

    def _tool_gui_delete_shapes_in_annotation(
        self, path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        return gui_delete_shapes_in_annotation_tool(
            path=path,
            workspace=Path(self.workspace),
            allowed_roots=self._vcs_read_roots(),
            **kwargs,
        )

    def _tool_gui_set_ai_text_prompt(
        self,
        text: str,
        use_countgd: bool = False,
        *,
        box_threshold: Optional[float] = None,
        output_mode: Optional[str] = None,
        replace_existing: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return gui_set_ai_text_prompt_tool(
            text,
            use_countgd=use_countgd,
            box_threshold=box_threshold,
            output_mode=output_mode,
            replace_existing=replace_existing,
            invoke_set_ai_text_prompt=lambda prompt_text, flag: (
                self._invoke_widget_slot(
                    "bot_set_ai_text_prompt",
                    QtCore.Q_ARG(str, prompt_text),
                    QtCore.Q_ARG(bool, flag),
                )
            ),
            invoke_configure_ai_text_prompt=lambda options: (
                self._invoke_widget_json_slot(
                    "bot_configure_ai_text_prompt",
                    QtCore.Q_ARG(
                        str, __import__("json").dumps(options, ensure_ascii=False)
                    ),
                )
            ),
        )

    def _tool_gui_run_ai_text_segmentation(self) -> Dict[str, Any]:
        return gui_run_ai_text_segmentation_tool(
            invoke_run_ai_text_segmentation=lambda: self._invoke_widget_slot(
                "bot_run_ai_text_segmentation"
            )
        )

    def _tool_gui_segment_track_video(
        self,
        *,
        path: str,
        text_prompt: str,
        mode: str = "track",
        use_countgd: bool = False,
        model_name: str = "",
        to_frame: Optional[int] = None,
    ) -> Dict[str, Any]:
        invoke_segment_track = self._make_segment_track_invoker()
        sam3_result = self._try_sam3_segment_track_video(
            path=path,
            text_prompt=text_prompt,
            mode=mode,
            use_countgd=use_countgd,
            model_name=model_name,
            to_frame=to_frame,
            invoke_segment_track=invoke_segment_track,
        )
        if sam3_result is not None:
            return sam3_result
        return segment_track_chat_video_tool(
            path=path,
            text_prompt=text_prompt,
            mode=mode,
            use_countgd=use_countgd,
            model_name=model_name,
            to_frame=to_frame,
            resolve_video_path=self._resolve_video_path_for_gui_tool,
            invoke_segment_track=invoke_segment_track,
            get_action_result=self._get_widget_action_result,
        )

    def _tool_gui_label_behavior_segments(self, **kwargs: Any) -> Dict[str, Any]:
        return label_chat_behavior_segments_tool(
            **self._prepare_label_behavior_segments_kwargs(**kwargs)
        )

    def _get_widget_action_result(self, action_name: str) -> Dict[str, Any]:
        return get_chat_widget_action_result(
            widget=self.widget, action_name=action_name
        )

    async def _safe_run_arxiv_search(self, query: str) -> None:
        await gui_safe_run_arxiv_search(
            query=query,
            run_arxiv_search=lambda **kwargs: self._tool_gui_arxiv_search(**kwargs),
            emit_progress=self._emit_progress,
            log_error=lambda msg: logging.error(
                "ArXiv operation crashed: %s", msg, exc_info=True
            ),
        )

    def _tool_gui_list_pdfs(self, query: str = None) -> Dict[str, Any]:
        return gui_list_local_pdfs(
            workspace=get_agent_workspace_path(), query=query, max_results=20
        )

    def _tool_gui_save_citation(self, **kwargs: Any) -> Dict[str, Any]:
        return gui_save_citation_tool(**self._build_save_citation_kwargs(**kwargs))

    def _tool_gui_add_citation_raw(
        self, *, bibtex: str = "", bib_file: str = ""
    ) -> Dict[str, Any]:
        return gui_add_citation_raw_tool(
            bibtex=bibtex,
            bib_file=bib_file,
            parse_bibtex=parse_bibtex,
            resolve_bib_path=self._resolve_bib_output_path,
            load_bibtex=load_bibtex,
            upsert_entry=upsert_entry,
            save_bibtex=lambda path, entries, sort_keys=True: save_bibtex(
                path, entries, sort_keys=sort_keys
            ),
        )

    def _tool_gui_list_citations(
        self, *, bib_file: str = "", query: str = "", limit: int = 20
    ) -> Dict[str, Any]:
        return gui_list_citations_tool(
            bib_file=bib_file,
            query=query,
            limit=limit,
            resolve_bib_path=self._resolve_bib_output_path,
            load_bibtex=load_bibtex,
            search_entries=search_entries,
            entry_to_dict=entry_to_dict,
        )

    async def _tool_gui_arxiv_search(
        self, query: str, max_results: int = 1
    ) -> Dict[str, Any]:
        return await gui_arxiv_search_tool(
            query=query,
            max_results=max_results,
            workspace=Path(self.workspace),
            emit_progress=self._emit_progress,
            open_pdf=self._tool_gui_open_pdf,
        )

    def _tool_gui_start_realtime_stream(self, **kwargs: Any) -> Dict[str, Any]:
        return gui_start_realtime_stream_tool(
            **self._prepare_start_realtime_stream_kwargs(**kwargs)
        )

    def _tool_gui_stop_realtime_stream(self) -> Dict[str, Any]:
        return gui_stop_realtime_stream_tool(
            invoke_stop=lambda: self._invoke_widget_slot("bot_stop_realtime_stream")
        )

    def _tool_gui_get_realtime_status(self) -> Dict[str, Any]:
        return gui_get_realtime_status_tool(
            invoke_widget_json_slot=self._invoke_widget_json_slot
        )

    def _tool_gui_list_realtime_models(self) -> Dict[str, Any]:
        return gui_list_realtime_models_tool(
            invoke_widget_json_slot=self._invoke_widget_json_slot
        )

    def _tool_gui_list_realtime_logs(self) -> Dict[str, Any]:
        return gui_list_realtime_logs_tool(
            invoke_widget_json_slot=self._invoke_widget_json_slot
        )

    def _tool_gui_list_logs(self) -> Dict[str, Any]:
        return gui_list_logs_tool(invoke_widget_json_slot=self._invoke_widget_json_slot)

    def _tool_gui_open_log_folder(self, target: str) -> Dict[str, Any]:
        return gui_open_log_folder_tool(
            target=target, invoke_widget_json_slot=self._make_json_slot_invoker(str)
        )

    def _tool_gui_remove_log_folder(self, target: str) -> Dict[str, Any]:
        return gui_remove_log_folder_tool(
            target=target, invoke_widget_json_slot=self._make_json_slot_invoker(str)
        )

    def _tool_gui_list_log_files(
        self,
        target: str,
        pattern: str = "*",
        limit: int = 200,
        recursive: bool = True,
        sort_by: str = "name",
        descending: bool = False,
    ) -> Dict[str, Any]:
        return gui_list_log_files_tool(
            target=target,
            pattern=pattern,
            limit=limit,
            recursive=recursive,
            sort_by=sort_by,
            descending=descending,
            invoke_widget_json_slot=self._make_json_slot_invoker(
                str, str, int, bool, str, bool
            ),
        )

    def _tool_gui_read_log_file(
        self, path: str, max_chars: int = 12000, tail_lines: int = 200
    ) -> Dict[str, Any]:
        return gui_read_log_file_tool(
            path=path,
            max_chars=max_chars,
            tail_lines=tail_lines,
            invoke_widget_json_slot=self._make_json_slot_invoker(str, int, int),
        )

    def _tool_gui_search_logs(
        self,
        query: str,
        target: str = "logs",
        pattern: str = "*",
        case_sensitive: bool = False,
        use_regex: bool = False,
        max_matches: int = 100,
        max_files: int = 50,
    ) -> Dict[str, Any]:
        return gui_search_logs_tool(
            query=query,
            target=target,
            pattern=pattern,
            case_sensitive=case_sensitive,
            use_regex=use_regex,
            max_matches=max_matches,
            max_files=max_files,
            invoke_widget_json_slot=self._make_json_slot_invoker(
                str, str, str, bool, bool, int, int
            ),
        )

    async def _tool_gui_check_stream_source(
        self,
        *,
        camera_source: str = "",
        rtsp_transport: str = "auto",
        timeout_sec: float = 3.0,
        probe_frames: int = 3,
        save_snapshot: bool = False,
        email_to: str = "",
        email_subject: str = "",
        email_content: str = "",
    ) -> Dict[str, Any]:
        resolved_camera_source = self._resolve_stream_probe_camera_source(camera_source)
        payload = gui_check_stream_source_tool(
            camera_source=resolved_camera_source,
            rtsp_transport=rtsp_transport,
            timeout_sec=timeout_sec,
            probe_frames=probe_frames,
            save_snapshot=save_snapshot,
            email_to=email_to,
            email_subject=email_subject,
            email_content=email_content,
            invoke_check=self._check_stream_source_local,
        )
        return await self._finalize_stream_probe_result(
            payload=payload,
            resolved_camera_source=resolved_camera_source,
            email_to=email_to,
            email_subject=email_subject,
            email_content=email_content,
        )

    async def _tool_gui_generate_annolid_tutorial(
        self,
        *,
        topic: str = "",
        level: str = "intermediate",
        save_to_file: bool = False,
        include_code_refs: bool = True,
        open_in_web_viewer: bool = True,
    ) -> Dict[str, Any]:
        return await self._run_generate_annolid_tutorial_impl(
            topic=topic,
            level=level,
            save_to_file=save_to_file,
            include_code_refs=include_code_refs,
            open_in_web_viewer=open_in_web_viewer,
            tutorials_dir_provider=lambda: get_chat_tutorials_dir(),
        )

    def _resolve_preferred_camera_source(
        self, camera_source: str, *, prefer_network: bool = True
    ) -> str:
        explicit = str(camera_source or "").strip()
        if explicit:
            return explicit
        realtime_defaults: Dict[str, Any] = {}
        with contextlib.suppress(Exception):
            realtime_defaults = dict(get_chat_realtime_defaults() or {})
        memory_text = ""
        with contextlib.suppress(Exception):
            memory_text = str(read_chat_memory_text("MEMORY.md") or "")
        return self._select_preferred_camera_from_sources(
            explicit,
            realtime_defaults=realtime_defaults,
            memory_text=memory_text,
            prefer_network=prefer_network,
        )

    async def _send_camera_snapshot_email(
        self, *, to: str, subject: str, content: str, snapshot_path: str
    ) -> Dict[str, Any]:
        return await send_camera_snapshot_email(
            to=to,
            subject=subject,
            content=content,
            snapshot_path=snapshot_path,
            email_cfg=get_chat_email_defaults(),
            allowed_attachment_roots=get_chat_attachment_roots(),
            email_tool_cls=EmailTool,
        )

    def _check_stream_source_local(
        self,
        camera_source: str,
        rtsp_transport: str,
        timeout_sec: float,
        probe_frames: int,
        save_snapshot: bool,
    ) -> Dict[str, Any]:
        return self._probe_stream_source_impl(
            camera_source,
            rtsp_transport,
            timeout_sec,
            probe_frames,
            save_snapshot,
            snapshots_dir_provider=lambda: get_chat_camera_snapshots_dir(),
        )

    async def _tool_gui_list_dir(self, path: str) -> Dict[str, Any]:
        return await chat_list_dir(path)

    async def _tool_gui_read_file(self, path: str) -> Dict[str, Any]:
        return await chat_read_file(path)

    async def _tool_gui_exec_command(self, command: str) -> Dict[str, Any]:
        return await chat_exec_command(command)

    async def _tool_gui_git_status(
        self, repo_path: str = ".", short: bool = True
    ) -> Dict[str, Any]:
        return await chat_git_status(
            repo_path=repo_path, short=short, allowed_read_roots=self._vcs_read_roots()
        )

    async def _tool_gui_git_diff(
        self,
        repo_path: str = ".",
        cached: bool = False,
        target: Optional[str] = None,
        name_only: bool = False,
    ) -> Dict[str, Any]:
        return await chat_git_diff(
            repo_path=repo_path,
            cached=cached,
            target=target,
            name_only=name_only,
            allowed_read_roots=self._vcs_read_roots(),
        )

    async def _tool_gui_git_log(
        self, repo_path: str = ".", max_count: int = 20, oneline: bool = True
    ) -> Dict[str, Any]:
        return await chat_git_log(
            repo_path=repo_path,
            max_count=max_count,
            oneline=oneline,
            allowed_read_roots=self._vcs_read_roots(),
        )

    async def _tool_gui_github_pr_status(self, repo_path: str = ".") -> Dict[str, Any]:
        return await chat_github_pr_status(
            repo_path=repo_path, allowed_read_roots=self._vcs_read_roots()
        )

    async def _tool_gui_github_pr_checks(self, repo_path: str = ".") -> Dict[str, Any]:
        return await chat_github_pr_checks(
            repo_path=repo_path, allowed_read_roots=self._vcs_read_roots()
        )

    async def _tool_gui_exec_start(
        self,
        command: str,
        working_dir: str = "",
        background: bool = True,
        timeout_s: float = 0.0,
        pty: bool = False,
    ) -> Dict[str, Any]:
        return await chat_exec_start(
            command=command,
            working_dir=working_dir,
            background=background,
            timeout_s=timeout_s,
            pty=pty,
        )

    async def _tool_gui_exec_process(
        self,
        action: str,
        session_id: str = "",
        wait_ms: int = 0,
        tail_lines: int = 200,
        text: str = "",
        submit: bool = False,
    ) -> Dict[str, Any]:
        return await chat_exec_process(
            action=action,
            session_id=session_id,
            wait_ms=wait_ms,
            tail_lines=tail_lines,
            text=text,
            submit=submit,
        )

    def _tool_gui_rename_file(self, **kwargs: Any) -> Dict[str, Any]:
        return gui_rename_file_tool(**self._build_rename_file_kwargs(**kwargs))

    def _persist_direct_reply_with_media(
        self,
        user_text: str,
        assistant_text: str,
        *,
        extra_media_paths: Optional[List[str]] = None,
    ) -> None:
        if (
            hasattr(self, "_surface_generated_media")
            and not self._is_cancel_requested()
        ):
            self._surface_generated_media(
                tool_runs=(),
                final_text=assistant_text,
                extra_media_paths=extra_media_paths,
                persist_on_last_assistant=False,
            )
        self._persist_turn(user_text, assistant_text)

    def _run_ollama(self) -> None:
        run_chat_ollama(
            prompt=self.prompt,
            image_path=self.image_path,
            model=self.model,
            settings=self.settings,
            load_history_messages=self._load_history_messages,
            emit_chunk=self._emit_chunk,
            emit_thinking=self._emit_thinking,
            emit_final=lambda message, is_error: self._emit_final(
                message, is_error=is_error
            ),
            persist_turn=lambda user_text,
            assistant_text: self._persist_direct_reply_with_media(
                user_text, assistant_text
            ),
        )

    def _run_openai(
        self,
        provider_name: str = "openai",
        *,
        timeout_s: Optional[float] = None,
        max_tokens: int = 4096,
        model_override: str = "",
    ) -> None:
        import inspect as _inspect

        cli_artifacts: List[str] = []
        target_model = str(model_override or "").strip() or self.model
        call_kwargs: Dict[str, Any] = {
            "prompt": self.prompt,
            "image_path": self.image_path,
            "model": target_model,
            "provider_name": provider_name,
            "settings": self.settings,
            "load_history_messages": self._load_history_messages,
            "session_id": self.session_id,
            "timeout_s": timeout_s,
            "max_tokens": max_tokens,
            "emit_thinking": self._emit_thinking,
            "emit_chunk": self._emit_chunk,
        }
        optional_kwargs: Dict[str, Any] = {
            "workspace": str(getattr(self, "workspace", "") or ""),
            "cancel_event": getattr(self, "_cancel_event", None),
            "emit_progress": self._emit_progress,
            "emit_artifact": cli_artifacts.append,
        }
        try:
            sig = _inspect.signature(run_chat_openai)
            accepts_var_kw = any(
                p.kind == _inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            for key, val in optional_kwargs.items():
                if accepts_var_kw or key in sig.parameters:
                    call_kwargs[key] = val
        except (TypeError, ValueError):
            call_kwargs.update(optional_kwargs)

        user_prompt, text = run_chat_openai(**call_kwargs)
        self._persist_direct_reply_with_media(
            user_prompt,
            text,
            extra_media_paths=cli_artifacts,
        )
        self._emit_final(text, is_error=False)

    def _run_gemini(self) -> None:
        user_prompt, text = run_chat_gemini(
            prompt=self.prompt,
            image_path=self.image_path,
            model=self.model,
            provider_name=self.provider,
            settings=self.settings,
            emit_thinking=self._emit_thinking,
            emit_chunk=self._emit_chunk,
        )
        self._persist_direct_reply_with_media(user_prompt, text)
        self._emit_final(text, is_error=False)

    # Collaborator hooks allowing PDF/video/provider/tool mixins to resolve
    # backend module globals cleanly without sys.modules back-patching.
    def _resolve_backend_attr(self, name: str, default: Any) -> Any:
        return globals().get(name, default)

    def _summarize_active_pdf_with_cache_fn(self) -> Any:
        return gui_summarize_active_pdf_with_cache

    def _resolve_agent_workspace_path(self) -> Path:
        return get_agent_workspace_path()

    def _process_chat_video_behaviors_tool(self) -> Any:
        return process_chat_video_behaviors_tool

    def _score_chat_aggression_bouts_tool(self) -> Any:
        return score_chat_aggression_bouts_tool
