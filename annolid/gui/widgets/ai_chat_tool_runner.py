"""Tool-call dispatch, approval gating, direct GUI command routing, and tool helpers."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import uuid

from annolid.gui.realtime_launch import build_realtime_launch_payload
from annolid.gui.widgets.ai_chat_prompts import (
    annotate_sam3_fallback_payload,
    apply_direct_gui_command_defaults,
    format_tool_approval_args_preview,
    generate_tutorial_text_with_provider,
    is_self_update_status_ok,
    normalize_self_update_channel,
    resolve_behavior_labeling_llm_route,
    run_generate_annolid_tutorial,
    should_prompt_destructive_tool_approval,
)
from annolid.infrastructure.agent_workspace import get_agent_workspace_path
from annolid.services.agent_update import (
    bot_update_requires_operator_consent,
    check_gui_agent_update,
    has_operator_consent,
    operator_consent_phrase,
    run_agent_update,
)
from annolid.services.chat_agent_core import (
    AutomationSchedulerTool,
    BusInboundMessage,
    CronTool,
    EmailTool,
    RenameFileTool,
    _annotate_snapshot_frame,
    build_camera_mission_status,
    clawhub_install_skill,
    clawhub_search_skills,
)
from annolid.services.chat_backend_support import (
    build_tutorial_fallback_markdown,
    build_tutorial_model_prompts,
    collect_tutorial_evidence,
    extract_pdf_path_candidates,
    extract_video_path_candidates,
    find_video_by_basename_in_roots,
    gui_wrap_tool_callback,
    list_available_pdfs_in_roots,
    parse_direct_gui_command,
    select_annolid_reference_paths,
)
from annolid.services.chat_citations import (
    citation_fields_from_pdf_state as gui_citation_fields_from_pdf_state,
    citation_fields_from_web_state as gui_citation_fields_from_web_state,
    extract_doi as gui_extract_doi,
    extract_year as gui_extract_year,
    normalize_citation_key as gui_normalize_citation_key,
    resolve_bib_output_path as gui_resolve_bib_output_path,
    verify_citations_tool as gui_verify_citations_tool,
)
from annolid.services.chat_devtools import chat_annolid_run
from annolid.services.chat_dreaming import run_chat_dream_action
from annolid.services.chat_media_probe import (
    build_media_payload,
    canonical_existing_path,
    describe_image_with_adapter,
    extract_camera_source_from_memory_text,
    extract_snapshot_path_from_payload,
    finalize_stream_probe_payload,
    infer_realtime_camera_intent,
    infer_stream_probe_intent,
    is_network_camera_source,
    looks_like_network_camera_intent,
    missing_email_recipient_note_required,
    normalize_email_recipient,
    probe_stream_source,
    prompt_requests_camera_email,
    resolve_camera_source_by_intent,
    resolve_default_analysis_source,
    resolve_sim2real_studio_inputs,
    select_preferred_camera_source,
)
from annolid.services.chat_provider_runtime import (
    resolve_chat_provider_kind,
    run_chat_gemini,
    run_chat_openai,
)
from annolid.services.chat_realtime import (
    redact_camera_source_for_bot_display as gui_redact_camera_source_for_bot_display,
)
from annolid.services.chat_video import segment_track_chat_video_tool
from annolid.services.chat_web_pdf import save_chat_web_current
from annolid.utils.citations import (
    BibEntry,
    load_bibtex,
    merge_validated_fields,
    save_bibtex,
    upsert_entry,
    validate_basic_citation_fields,
    validate_citation_metadata,
)
from annolid.utils.logger import logger


def _qarg(arg_type: type, value: Any) -> Any:
    from qtpy import QtCore

    return QtCore.Q_ARG(arg_type, value)


def build_tool_approval_payload(
    tool_name: str, args: Mapping[str, Any], reason: str
) -> Dict[str, Any]:
    """Build sanitized confirmation payload sent to the GUI approval dialog."""
    return {
        "tool_name": str(tool_name or "").strip(),
        "reason": str(reason or "").strip(),
        "args_preview": format_tool_approval_args_preview(args),
    }


def resolve_inbound_channel_chat_id(
    inbound: Any,
    *,
    bus_message_cls: Optional[type] = None,
    default_channel: str = "gui",
    default_chat_id: str = "annolid_bot",
) -> Tuple[str, str]:
    """Resolve ``(channel, chat_id)`` from an inbound bus message or defaults."""
    channel = default_channel
    chat_id = default_chat_id
    cls = bus_message_cls or BusInboundMessage
    if cls is not None and isinstance(inbound, cls):
        channel = str(inbound.channel or channel).strip() or channel
        chat_id = str(inbound.chat_id or chat_id).strip() or chat_id
    return channel, chat_id


def extract_host_window(widget: Any) -> Any:
    """Resolve the host Annolid window from a chat widget if available."""
    if widget is None:
        return None
    host = getattr(widget, "host_window_widget", None)
    if host is None:
        with contextlib.suppress(Exception):
            host = widget.window()
    return host


def collect_host_email_candidates(widget: Any) -> List[str]:
    """Collect candidate recipient email addresses from the live host window."""
    candidates: List[str] = []
    host = extract_host_window(widget)
    if host is None:
        return candidates
    manager = getattr(host, "realtime_manager", None)
    if manager is not None:
        candidates.append(str(getattr(manager, "_bot_email_to", "") or ""))
        control = getattr(manager, "realtime_control_widget", None)
        email_edit = getattr(control, "bot_email_to_edit", None)
        text_getter = getattr(email_edit, "text", None)
        if callable(text_getter):
            with contextlib.suppress(Exception):
                candidates.append(str(text_getter() or ""))
    return candidates


def collect_host_camera_candidates(widget: Any) -> List[str]:
    """Collect configured or recently used camera sources from the live host window."""
    candidates: List[str] = []
    host = extract_host_window(widget)
    if host is None:
        return candidates
    manager = getattr(host, "realtime_manager", None)
    if manager is not None:
        last_source = str(
            getattr(manager, "_last_realtime_camera_source", "") or ""
        ).strip()
        if last_source:
            candidates.append(last_source)
        control_widget = getattr(manager, "realtime_control_widget", None)
        camera_edit = getattr(control_widget, "camera_edit", None)
        text_getter = getattr(camera_edit, "text", None)
        if callable(text_getter):
            with contextlib.suppress(Exception):
                configured = str(text_getter() or "").strip()
                if configured:
                    candidates.append(configured)
    realtime_cfg = getattr(host, "_config", {}).get("realtime", {})
    if isinstance(realtime_cfg, dict):
        configured = str(realtime_cfg.get("camera_index", "") or "").strip()
        if configured:
            candidates.append(configured)
    return candidates


def format_direct_gui_command_output(command: Mapping[str, Any], result: Any) -> str:
    """Normalize direct GUI command return payloads and append missing-email notices."""
    if isinstance(result, dict):
        message = str(result.get("message") or "").strip()
        payload = result.get("payload") or {}
        snapshot_path = extract_snapshot_path_from_payload(payload)
        if snapshot_path and not str(payload.get("email_to") or "").strip():
            payload["snapshot_path_intercepted"] = snapshot_path
    else:
        message = str(result or "").strip()

    if missing_email_recipient_note_required(command, message=message):
        note = (
            " Email requested, but no recipient is configured. "
            "Set a recipient email in Realtime settings or include an address."
        )
        return f"{message}{note}".strip()
    return message


class StreamingChatToolRunnerMixin:
    """Mixin encapsulating GUI tool registration, approval gating, and tool dispatch."""

    def _resolve_backend_attr(self, name: str, default: Any) -> Any:
        return default

    def _make_json_slot_invoker(
        self, *arg_types: type
    ) -> Callable[..., Dict[str, Any]]:
        def _invoke(slot_name: str, *raw_args: Any) -> Dict[str, Any]:
            qargs = tuple(
                _qarg(arg_type, arg_type(raw))
                for arg_type, raw in zip(arg_types, raw_args)
            )
            return self._invoke_widget_json_slot(slot_name, *qargs)

        return _invoke

    def _make_segment_track_invoker(
        self,
    ) -> Callable[[str, str, str, bool, str, int], bool]:
        def _invoke(
            vpath: str,
            prompt: str,
            mode_norm: str,
            countgd: bool,
            model: str,
            frame: int,
        ) -> bool:
            return self._invoke_widget_slot(
                "bot_segment_track_video",
                _qarg(str, vpath),
                _qarg(str, prompt),
                _qarg(str, mode_norm),
                _qarg(bool, countgd),
                _qarg(str, model),
                _qarg(int, frame),
            )

        return _invoke

    def _make_label_behavior_invoker(self) -> Callable[..., bool]:
        normalize_count = self._normalize_positive_instance_count
        invoke_slot = self._invoke_label_behavior_segments_slot

        def _invoke(
            resolved_path: str,
            labels: str,
            use_defined: bool,
            mode_norm: str,
            frames: int,
            seconds: float,
            sample_frames: int,
            max_seg: int,
            subj: str,
            overwrite: bool,
            profile: str,
            provider: str,
            model: str,
            video_description_text: str,
            instance_count_value: Any,
            experiment_context_text: str,
            behavior_definitions_text: str,
            focus_points_text: str,
            subject_term_text: str,
        ) -> bool:
            return invoke_slot(
                resolved_path=resolved_path,
                labels=labels,
                use_defined=bool(use_defined),
                mode_norm=mode_norm,
                frames=int(frames),
                seconds=float(seconds),
                sample_frames=int(sample_frames),
                max_seg=int(max_seg),
                subj=str(subj),
                overwrite=bool(overwrite),
                profile=str(profile),
                provider=str(provider),
                model=str(model),
                video_description_text=str(video_description_text or ""),
                instance_count_value=normalize_count(instance_count_value),
                experiment_context_text=str(experiment_context_text or ""),
                behavior_definitions_text=str(behavior_definitions_text or ""),
                focus_points_text=str(focus_points_text or ""),
                subject_term_text=str(subject_term_text or ""),
            )

        return _invoke

    def _make_start_realtime_invoker(self) -> Callable[..., bool]:
        def _invoke(
            camera_text: str,
            model_text: str,
            targets: str,
            threshold: float,
            viewer: str,
            rtsp_transport_value: str,
            classify: bool,
            ear_threshold: float,
            min_blink_frames: int,
            start_options_json: str,
        ) -> bool:
            return self._invoke_widget_slot(
                "bot_start_realtime_stream",
                _qarg(str, camera_text),
                _qarg(str, model_text),
                _qarg(str, targets),
                _qarg(float, threshold),
                _qarg(str, viewer),
                _qarg(str, rtsp_transport_value),
                _qarg(bool, classify),
                _qarg(float, ear_threshold),
                _qarg(int, min_blink_frames),
                _qarg(str, start_options_json),
            )

        return _invoke

    def _should_prompt_destructive_tool_approval(self) -> bool:
        return should_prompt_destructive_tool_approval(
            widget=self.widget, settings=self.settings
        )

    @staticmethod
    def _format_tool_approval_args_preview(args: Dict[str, Any]) -> str:
        return format_tool_approval_args_preview(args)

    async def _invoke_destructive_tool_approval(
        self, tool_name: str, args: Dict[str, Any], reason: str
    ) -> bool:
        if self._is_cancel_requested():
            return False
        payload = build_tool_approval_payload(tool_name, args, reason)
        self._emit_progress(f"Waiting for confirmation: {payload['tool_name']}")
        slot_result = await asyncio.to_thread(
            self._invoke_widget_json_slot,
            "request_tool_approval_json",
            _qarg(str, json.dumps(payload, ensure_ascii=False)),
        )
        if isinstance(slot_result, dict) and slot_result.get("transport_error"):
            return False
        return bool(slot_result)

    async def _invoke_inline_destructive_tool_approval(
        self, tool_name: str, args: Dict[str, Any], reason: str
    ) -> Optional[Dict[str, Any]]:
        """Invoke the non-blocking inline ToolApprovalCard when supported by the widget."""
        widget = getattr(self, "widget", None)
        if widget is None:
            return None
        if getattr(widget, "tool_approval_card", None) is None:
            return None
        register_waiter = getattr(widget, "register_inline_approval_waiter", None)
        pop_result = getattr(widget, "pop_inline_approval_result", None)
        if not callable(register_waiter) or not callable(pop_result):
            return None
        if self._is_cancel_requested():
            return {"ok": True, "approved": False, "note": "Stopped by user."}

        request_id = uuid.uuid4().hex
        payload = build_tool_approval_payload(tool_name, args, reason)
        payload["request_id"] = request_id
        self._emit_progress(f"Waiting for confirmation: {payload['tool_name']}")
        wait_event = register_waiter(request_id)
        try:
            invoked = await asyncio.to_thread(
                self._invoke_widget_slot,
                "request_inline_tool_approval_json",
                _qarg(str, json.dumps(payload, ensure_ascii=False)),
            )
            if not invoked:
                pop_result(request_id)
                return {"ok": False, "approved": False}

            def _wait_until_decided() -> bool:
                while not wait_event.wait(0.05):
                    if self._is_cancel_requested():
                        self._invoke_widget_slot(
                            "cancel_inline_tool_approval",
                            _qarg(str, "Stopped by user."),
                        )
                        return False
                return True

            completed = await asyncio.to_thread(_wait_until_decided)
            result = pop_result(request_id)
            if not completed and not result:
                return {"ok": True, "approved": False, "note": "Stopped by user."}
            return result or {"ok": True, "approved": False}
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                self._invoke_widget_slot(
                    "cancel_inline_tool_approval",
                    _qarg(str, "Stopped by user."),
                )
            with contextlib.suppress(Exception):
                pop_result(request_id)
            raise

    def _build_media_payload(self) -> Optional[List[str]]:
        return build_media_payload(self.image_path)

    async def _try_execute_direct_gui_command(self) -> bool:
        """Attempt to execute a direct GUI command if the prompt matches a pattern."""
        if not self.prompt:
            return False
        log = self._resolve_backend_attr("logger", logger)
        try:
            direct_command_text = await self._execute_direct_gui_command(self.prompt)
        except Exception as exc:
            log.warning(
                "annolid-bot direct gui command failed session=%s model=%s error=%s",
                self.session_id,
                self.model,
                exc,
            )
            return False
        if not direct_command_text:
            return False
        self._emit_progress("Executed direct GUI command")
        log.info(
            "annolid-bot direct gui command handled session=%s model=%s",
            self.session_id,
            self.model,
        )
        self._persist_turn(self.prompt, direct_command_text)
        self._emit_final(direct_command_text, is_error=False)
        return True

    def _build_gui_tool_handlers(self) -> Dict[str, Callable[..., Any]]:
        return {
            "open_image": self._tool_gui_open_image,
            "generate_image": self._tool_gui_generate_image,
            "open_video": self._tool_gui_open_video,
            "open_url": self._tool_gui_open_url,
            "open_in_browser": self._tool_gui_open_in_browser,
            "open_threejs": self._tool_gui_open_threejs,
            "open_threejs_example": self._tool_gui_open_threejs_example,
            "open_sim2real_studio": self._tool_gui_open_sim2real_studio,
            "web_get_dom_text": self._tool_gui_web_get_dom_text,
            "web_capture_screenshot": self._tool_gui_web_capture_screenshot,
            "web_describe_view": self._tool_gui_web_describe_view,
            "web_extract_structured": self._tool_gui_web_extract_structured,
            "web_click": self._tool_gui_web_click,
            "web_type": self._tool_gui_web_type,
            "web_scroll": self._tool_gui_web_scroll,
            "web_find_forms": self._tool_gui_web_find_forms,
            "web_save_current": self._tool_gui_web_save_current,
            "web_run_steps": self._tool_gui_web_run_steps,
            "open_pdf": self._tool_gui_open_pdf,
            "pdf_get_state": self._tool_gui_pdf_get_state,
            "pdf_get_text": self._tool_gui_pdf_get_text,
            "pdf_summarize": self._tool_gui_pdf_summarize,
            "pdf_find_sections": self._tool_gui_pdf_find_sections,
            "set_frame": self._tool_gui_set_frame,
            "set_prompt": self._tool_gui_set_chat_prompt,
            "send_prompt": self._tool_gui_send_chat_prompt,
            "set_chat_model": self._tool_gui_set_chat_model,
            "select_annotation_model": self._tool_gui_select_annotation_model,
            "track_next_frames": self._tool_gui_track_next_frames,
            "set_ai_text_prompt": self._tool_gui_set_ai_text_prompt,
            "run_ai_text_segmentation": self._tool_gui_run_ai_text_segmentation,
            "segment_track_video": self._tool_gui_segment_track_video,
            "sam3_agent_video_track": self._tool_gui_sam3_agent_video_track,
            "describe_video_behavior": self._tool_gui_describe_video_behavior,
            "label_behavior_segments": self._tool_gui_label_behavior_segments,
            "process_video_behaviors": self._tool_gui_process_video_behaviors,
            "score_aggression_bouts": self._tool_gui_score_aggression_bouts,
            "behavior_catalog": self._tool_gui_behavior_catalog,
            "analyze_tracking_stats": self._tool_gui_analyze_tracking_stats,
            "correct_tracking_ndjson": self._tool_gui_correct_tracking_ndjson,
            "start_realtime_stream": self._tool_gui_start_realtime_stream,
            "stop_realtime_stream": self._tool_gui_stop_realtime_stream,
            "get_realtime_status": self._tool_gui_get_realtime_status,
            "list_realtime_models": self._tool_gui_list_realtime_models,
            "list_realtime_logs": self._tool_gui_list_realtime_logs,
            "list_logs": self._tool_gui_list_logs,
            "open_log_folder": self._tool_gui_open_log_folder,
            "remove_log_folder": self._tool_gui_remove_log_folder,
            "list_log_files": self._tool_gui_list_log_files,
            "read_log_file": self._tool_gui_read_log_file,
            "search_logs": self._tool_gui_search_logs,
            "check_stream_source": self._tool_gui_check_stream_source,
            "list_shapes": self._tool_gui_list_shapes,
            "select_shapes": self._tool_gui_select_shapes,
            "set_selected_shape_label": self._tool_gui_set_selected_shape_label,
            "delete_selected_shapes": self._tool_gui_delete_selected_shapes,
            "list_shapes_in_annotation": self._tool_gui_list_shapes_in_annotation,
            "relabel_shapes_in_annotation": self._tool_gui_relabel_shapes_in_annotation,
            "delete_shapes_in_annotation": self._tool_gui_delete_shapes_in_annotation,
            "arxiv_search": self._tool_gui_arxiv_search,
            "list_pdfs": self._tool_gui_list_pdfs,
            "save_citation": self._tool_gui_save_citation,
            "verify_citations": self._tool_gui_verify_citations,
            "generate_annolid_tutorial": self._tool_gui_generate_annolid_tutorial,
            "self_update": self._tool_gui_self_update,
            "open_track_dialog": self._tool_gui_open_track_dialog,
            "open_behavior_dialog": self._tool_gui_open_behavior_dialog,
        }

    def _wrap_tool_callback(
        self, name: str, callback: Callable[..., Any]
    ) -> Callable[..., Any]:
        return gui_wrap_tool_callback(
            name=name, callback=callback, emit_progress=self._emit_progress
        )

    def _get_shared_image_path(self) -> str:
        return str(self.image_path or "")

    def _tool_gui_open_image(self, path: str) -> Dict[str, Any]:
        from annolid.services.chat_media_gen import resolve_authorized_image_path

        ws = (
            self._get_workspace()
            if hasattr(self, "_get_workspace")
            else Path(self.workspace)
        )
        resolved, err = resolve_authorized_image_path(
            path,
            workspace=ws,
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )
        if resolved is None:
            return {"ok": False, "error": err}
        if not self._invoke_widget_slot("bot_open_image", _qarg(str, str(resolved))):
            return {"ok": False, "error": "Failed to load image onto Annolid canvas."}
        loaded_set = getattr(self, "_canvas_loaded_media_paths", None)
        if isinstance(loaded_set, set):
            loaded_set.add(str(resolved))
        return {
            "ok": True,
            "image_path": str(resolved),
            "media_kind": "image",
            "loaded_to_canvas": True,
        }

    def _tool_gui_generate_image(
        self,
        prompt: str,
        provider: str = "auto",
        model: str = "",
        output_path: str = "",
        load_to_canvas: bool = True,
    ) -> Dict[str, Any]:
        from annolid.services.chat_media_gen import generate_chat_image

        ws = (
            self._get_workspace()
            if hasattr(self, "_get_workspace")
            else Path(self.workspace)
        )
        self._emit_progress("Generating image…")
        payload = generate_chat_image(
            prompt=prompt,
            provider=provider,
            active_provider=str(getattr(self, "provider", "") or ""),
            model=model,
            settings=getattr(self, "settings", None),
            workspace=ws,
            output_path=output_path,
            cancel_event=getattr(self, "_cancel_event", None),
        )
        if not payload.get("ok"):
            return payload
        image_path = str(payload.get("image_path") or "").strip()
        loaded = False
        if bool(load_to_canvas) and image_path and self.widget is not None:
            loaded = bool(
                self._invoke_widget_slot("bot_open_image", _qarg(str, image_path))
            )
            if loaded:
                loaded_set = getattr(self, "_canvas_loaded_media_paths", None)
                if isinstance(loaded_set, set):
                    loaded_set.add(image_path)
        payload["loaded_to_canvas"] = loaded
        return payload

    def _tool_gui_describe_image(self, path: str, prompt: str = "") -> Dict[str, Any]:
        payload = describe_image_with_adapter(
            path,
            prompt=prompt,
            provider=str(self.provider or ""),
            model=str(self.model or ""),
        )
        if payload.get("ok") and payload.get("image_path"):
            image_str = str(payload["image_path"])
            self.image_path = image_str
            self._invoke_widget_slot("bot_open_image", _qarg(str, image_str))
        return payload

    def _tool_gui_open_threejs(self, path_or_url: str) -> Dict[str, Any]:
        target = str(path_or_url or "").strip()
        if not target:
            return {
                "ok": False,
                "error": "Provide a local path or URL to open in Three.js.",
            }
        if not self._invoke_widget_slot("bot_open_threejs", _qarg(str, target)):
            return {"ok": False, "error": "Failed to queue Three.js open action"}
        return {"ok": True, "queued": True, "target": target}

    def _tool_gui_open_threejs_example(self, example_id: str = "") -> Dict[str, Any]:
        resolved = str(example_id or "").strip() or "two_mice_html"
        if not self._invoke_widget_slot(
            "bot_open_threejs_example", _qarg(str, resolved)
        ):
            return {"ok": False, "error": "Failed to queue Three.js example action"}
        return {"ok": True, "queued": True, "example_id": resolved}

    def _tool_gui_open_sim2real_studio(
        self,
        project_dir: str = "",
        example_videos: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        error_payload, resolved_project, resolved_videos = (
            resolve_sim2real_studio_inputs(
                project_dir=project_dir,
                example_videos=example_videos,
                workspace=self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace),
                allowed_read_roots=self._resolve_effective_allowed_read_roots(),
                resolve_video_path=self._resolve_video_path_for_gui_tool,
            )
        )
        if error_payload is not None:
            return error_payload
        if not self._invoke_widget_slot(
            "bot_open_sim2real_studio",
            _qarg(str, resolved_project),
            _qarg(str, json.dumps(resolved_videos, ensure_ascii=False)),
        ):
            return {"ok": False, "error": "Failed to queue Sim-to-Real Studio action"}
        return {
            "ok": True,
            "queued": True,
            "project_dir": resolved_project,
            "example_videos": resolved_videos,
        }

    def _tool_gui_web_save_current(self) -> Dict[str, Any]:
        return save_chat_web_current(
            invoke_widget_json_slot=self._invoke_widget_json_slot
        )

    def _build_web_run_steps_kwargs(
        self, *, steps: Any, stop_on_error: bool, max_steps: int
    ) -> Dict[str, Any]:
        return {
            "steps": steps,
            "stop_on_error": stop_on_error,
            "max_steps": max_steps,
            "open_url": self._tool_gui_open_url,
            "open_in_browser": self._tool_gui_open_in_browser,
            "get_dom_text": self._tool_gui_web_get_dom_text,
            "click": self._tool_gui_web_click,
            "type_text": self._tool_gui_web_type,
            "scroll": self._tool_gui_web_scroll,
            "find_forms": self._tool_gui_web_find_forms,
            "capture_screenshot": self._tool_gui_web_capture_screenshot,
            "describe_view": self._tool_gui_web_describe_view,
            "get_state": self._tool_gui_web_get_state,
            "save_current": self._tool_gui_web_save_current,
            "sleep_ms": lambda ms: asyncio.sleep(max(0, int(ms)) / 1000.0),
        }

    @staticmethod
    def _extract_pdf_path_candidates(raw: str) -> List[str]:
        return extract_pdf_path_candidates(raw)

    def _list_available_pdfs(
        self, *, limit: int = 8, max_scan: int = 40000
    ) -> List[Path]:
        return list_available_pdfs_in_roots(
            self._pdf_search_roots(), limit=limit, max_scan=max_scan
        )

    def _prepare_pdf_get_text(self, path: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        path_text = str(path or "").strip()
        if path_text:
            opened = self._run_async(self._tool_gui_open_pdf(path_text))
            if isinstance(opened, dict) and bool(opened.get("error")):
                return path_text, {
                    "ok": False,
                    "error": str(opened.get("error") or "Failed to open PDF."),
                    "open_pdf": opened,
                }
        return path_text, None

    @staticmethod
    def _canonical_existing_path(path_value: Any) -> str:
        return canonical_existing_path(path_value)

    @staticmethod
    def _extract_path_candidates(raw: str) -> List[str]:
        return extract_video_path_candidates(raw)

    @staticmethod
    def _find_video_by_basename_in_roots(
        *, basenames: set[str], roots: List[Path], max_scan: int = 30000
    ) -> Optional[Path]:
        return find_video_by_basename_in_roots(
            basenames=basenames, roots=roots, max_scan=max_scan
        )

    def _maybe_run_direct_gui_tool_from_prompt(self, prompt: str) -> str:
        return self._run_async(self._execute_direct_gui_command(prompt))

    def _format_direct_gui_command_result(
        self, command: Mapping[str, Any], result: Any
    ) -> str:
        return format_direct_gui_command_output(command, result)

    def _parse_direct_gui_command(self, prompt: str) -> Dict[str, Any]:
        return parse_direct_gui_command(prompt)

    def _parse_direct_gui_command_with_defaults(self, prompt: str) -> Dict[str, Any]:
        return apply_direct_gui_command_defaults(
            self._parse_direct_gui_command(prompt),
            prompt=prompt,
            session_id=self.session_id,
            resolve_default_recipient=self._resolve_default_email_recipient,
        )

    @staticmethod
    def _prompt_requests_camera_email(prompt: str) -> bool:
        return prompt_requests_camera_email(prompt)

    def _collect_host_email_candidates(self) -> List[str]:
        return collect_host_email_candidates(self.widget)

    def _collect_host_camera_candidates(self) -> List[str]:
        return collect_host_camera_candidates(self.widget)

    @staticmethod
    def _missing_email_recipient_note_required(
        command: Mapping[str, Any], *, message: str
    ) -> bool:
        return missing_email_recipient_note_required(command, message=message)

    def _direct_command_handlers(self) -> Dict[str, Callable[..., Any]]:
        return {
            "open_video": self._tool_gui_open_video,
            "describe_image": self._tool_gui_describe_image,
            "open_url": self._tool_gui_open_url,
            "open_in_browser": self._tool_gui_open_in_browser,
            "open_threejs": self._tool_gui_open_threejs,
            "open_threejs_example": self._tool_gui_open_threejs_example,
            "open_pdf": self._tool_gui_open_pdf,
            "pdf_summarize": self._tool_gui_pdf_summarize,
            "set_frame": self._tool_gui_set_frame,
            "track_next_frames": self._tool_gui_track_next_frames,
            "segment_track_video": self._tool_gui_segment_track_video,
            "sam3_agent_video_track": self._tool_gui_sam3_agent_video_track,
            "correct_tracking_ndjson": self._tool_gui_correct_tracking_ndjson,
            "describe_video_behavior": self._tool_gui_describe_video_behavior,
            "label_behavior_segments": self._tool_gui_label_behavior_segments,
            "process_video_behaviors": self._tool_gui_process_video_behaviors,
            "score_aggression_bouts": self._tool_gui_score_aggression_bouts,
            "behavior_catalog": self._tool_gui_behavior_catalog,
            "start_realtime_stream": self._tool_gui_start_realtime_stream,
            "stop_realtime_stream": self._tool_gui_stop_realtime_stream,
            "get_realtime_status": self._tool_gui_get_realtime_status,
            "list_realtime_models": self._tool_gui_list_realtime_models,
            "list_realtime_logs": self._tool_gui_list_realtime_logs,
            "git_status": self._tool_gui_git_status,
            "git_diff": self._tool_gui_git_diff,
            "git_log": self._tool_gui_git_log,
            "github_pr_status": self._tool_gui_github_pr_status,
            "github_pr_checks": self._tool_gui_github_pr_checks,
            "list_logs": self._tool_gui_list_logs,
            "open_log_folder": self._tool_gui_open_log_folder,
            "remove_log_folder": self._tool_gui_remove_log_folder,
            "list_log_files": self._tool_gui_list_log_files,
            "read_log_file": self._tool_gui_read_log_file,
            "search_logs": self._tool_gui_search_logs,
            "check_stream_source": self._tool_gui_check_stream_source,
            "list_pdfs": self._tool_gui_list_pdfs,
            "clawhub_search_skills": self._tool_clawhub_search_skills,
            "clawhub_install_skill": self._tool_clawhub_install_skill,
            "set_chat_model": self._tool_gui_set_chat_model,
            "rename_file": self._tool_gui_rename_file,
            "list_citations": self._tool_gui_list_citations,
            "verify_citations": self._tool_gui_verify_citations,
            "add_citation_raw": self._tool_gui_add_citation_raw,
            "save_citation": self._tool_gui_save_citation,
            "generate_annolid_tutorial": self._tool_gui_generate_annolid_tutorial,
            "automation_schedule": self._tool_gui_automation_schedule,
            "cron": self._tool_gui_cron,
            "dream_memory": self._tool_gui_dream_memory,
            "remember_slash": self._tool_gui_remember_slash,
            "memory_slash": self._tool_gui_memory_slash,
            "think_slash": self._tool_gui_think_slash,
            "swarm_slash": self._tool_gui_swarm_slash,
            "routine_slash": self._tool_gui_routine_slash,
            "approve_slash": self._tool_gui_approve_slash,
            "open_track_dialog": self._tool_gui_open_track_dialog,
            "open_behavior_dialog": self._tool_gui_open_behavior_dialog,
            "open_sim2real_studio": self._tool_gui_open_sim2real_studio,
            "list_dir": self._tool_gui_list_dir,
            "read_file": self._tool_gui_read_file,
            "exec_command": self._tool_gui_exec_command,
            "annolid_run": self._tool_gui_annolid_run,
            "exec_start": self._tool_gui_exec_start,
            "exec_process": self._tool_gui_exec_process,
            "self_update": self._tool_gui_self_update,
            "open_agent_capabilities": self._tool_gui_open_agent_capabilities,
            "stats_slash": self._tool_gui_stats_slash,
            "qc_slash": self._tool_gui_qc_slash,
            "report_slash": self._tool_gui_report_slash,
            "doctor_slash": self._tool_gui_doctor_slash,
            "compact_slash": self._tool_gui_compact_slash,
            "diff_slash": self._tool_gui_diff_slash,
            "materialize_slash": self._tool_gui_materialize_slash,
            "merge_slash": self._tool_gui_merge_slash,
            "snapshot_slash": self._tool_gui_snapshot_slash,
            "split_slash": self._tool_gui_split_slash,
        }

    def _resolve_default_analysis_source(self) -> Optional[Path]:
        host = getattr(self.widget, "host_window_widget", None) if self.widget else None
        host_candidates = (
            [
                getattr(host, attr, None)
                for attr in (
                    "video_file",
                    "video_results_folder",
                    "annotation_dir",
                    "lastOpenDir",
                )
            ]
            if host is not None
            else []
        )
        return resolve_default_analysis_source(
            host_candidates=host_candidates, workspace=self.workspace
        )

    def _tool_gui_stats_slash(
        self,
        *,
        path: str = "",
        fps: Optional[float] = None,
        px_per_cm: Optional[float] = None,
        calibration: str = "",
    ) -> Dict[str, Any]:
        from annolid.services.chat_tracking_stats import (
            run_chat_stats_slash_tool as gui_run_chat_stats_slash_tool,
        )

        return gui_run_chat_stats_slash_tool(
            path=path,
            fps=fps,
            px_per_cm=px_per_cm,
            calibration=calibration,
            default_source=self._resolve_default_analysis_source(),
        )

    def _tool_gui_qc_slash(
        self,
        *,
        path: str = "",
        fps: Optional[float] = None,
        schema_path: str = "",
    ) -> Dict[str, Any]:
        from annolid.services.chat_tracking_stats import (
            run_chat_qc_slash_tool as gui_run_chat_qc_slash_tool,
        )

        return gui_run_chat_qc_slash_tool(
            path=path,
            fps=fps,
            schema_path=schema_path,
            default_source=self._resolve_default_analysis_source(),
        )

    def _tool_gui_report_slash(
        self,
        *,
        path: str = "",
        output_dir: str = "",
        events_csv: str = "",
        zone_file: str = "",
        calibration: str = "",
        fps: Optional[float] = None,
        px_per_cm: Optional[float] = None,
    ) -> Dict[str, Any]:
        from annolid.services.chat_tracking_stats import (
            run_chat_report_slash_tool as gui_run_chat_report_slash_tool,
        )

        return gui_run_chat_report_slash_tool(
            path=path,
            output_dir=output_dir,
            events_csv=events_csv,
            zone_file=zone_file,
            calibration=calibration,
            fps=fps,
            px_per_cm=px_per_cm,
            default_source=self._resolve_default_analysis_source(),
        )

    def _tool_gui_doctor_slash(
        self,
        *,
        path: str = "",
        fix: bool = False,
        compact: bool = False,
        dry_run: bool = False,
        training_ready: bool = False,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_doctor_slash_tool as gui_run_chat_doctor_slash_tool,
        )

        return gui_run_chat_doctor_slash_tool(
            path=path,
            fix=fix,
            compact=compact,
            dry_run=dry_run,
            training_ready=training_ready,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_compact_slash(
        self,
        *,
        path: str = "",
        dry_run: bool = True,
        salvage_corrupt: bool = False,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_compact_slash_tool as gui_run_chat_compact_slash_tool,
        )

        return gui_run_chat_compact_slash_tool(
            path=path,
            dry_run=dry_run,
            salvage_corrupt=salvage_corrupt,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_diff_slash(
        self,
        *,
        run_a: str = "",
        run_b: str = "",
        iou_threshold: float = 0.5,
        top_k: int = 25,
        labels: str = "",
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_diff_slash_tool as gui_run_chat_diff_slash_tool,
        )

        return gui_run_chat_diff_slash_tool(
            run_a=run_a,
            run_b=run_b,
            iou_threshold=iou_threshold,
            top_k=top_k,
            labels=labels,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_materialize_slash(
        self,
        *,
        source: str = "",
        direction: str = "to-json",
        output: str = "",
        overwrite: bool = False,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_materialize_slash_tool as gui_run_chat_materialize_slash_tool,
        )

        return gui_run_chat_materialize_slash_tool(
            source=source,
            direction=direction,
            output=output,
            overwrite=overwrite,
            dry_run=dry_run,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_merge_slash(
        self,
        *,
        run_a: str = "",
        run_b: str = "",
        output: str = "",
        strategy: str = "prefer-a",
        output_format: str = "auto",
        labels: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_merge_slash_tool as gui_run_chat_merge_slash_tool,
        )

        return gui_run_chat_merge_slash_tool(
            run_a=run_a,
            run_b=run_b,
            output=output,
            strategy=strategy,
            output_format=output_format,
            labels=labels,
            dry_run=dry_run,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_snapshot_slash(
        self,
        *,
        action: str = "create",
        source: str = "",
        output: str = "",
        recursive: bool = True,
        overwrite: bool = False,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_snapshot_slash_tool as gui_run_chat_snapshot_slash_tool,
        )

        return gui_run_chat_snapshot_slash_tool(
            action=action,
            source=source,
            output=output,
            recursive=recursive,
            overwrite=overwrite,
            dry_run=dry_run,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_split_slash(
        self,
        *,
        source: str = "",
        output: str = "",
        val_ratio: float = 0.2,
        test_ratio: float = 0.0,
        seed: int = 42,
        link_mode: str = "copy",
        group_regex: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        from annolid.services.chat_project_health import (
            run_chat_split_slash_tool as gui_run_chat_split_slash_tool,
        )

        return gui_run_chat_split_slash_tool(
            source=source,
            output=output,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            link_mode=link_mode,
            group_regex=group_regex,
            dry_run=dry_run,
            default_source=self._resolve_default_analysis_source(),
            allowed_dir=(
                self._get_workspace()
                if hasattr(self, "_get_workspace")
                else Path(self.workspace)
            ),
            allowed_read_roots=self._resolve_effective_allowed_read_roots(),
        )

    def _tool_gui_open_agent_capabilities(self) -> Dict[str, Any]:
        if self.widget is None or not self._invoke_widget_slot(
            "open_agent_capabilities_dialog"
        ):
            return {"ok": False, "error": "Agent capabilities dialog is unavailable."}
        return {"ok": True, "opened": True}

    def _tool_gui_open_track_dialog(self) -> Dict[str, Any]:
        if self.widget is None:
            return {"ok": False, "error": "Guided track dialog is unavailable."}
        return self._invoke_widget_json_slot("bot_open_track_slash_dialog")

    def _tool_gui_open_behavior_dialog(self) -> Dict[str, Any]:
        if self.widget is None:
            return {"ok": False, "error": "Guided behavior dialog is unavailable."}
        return self._invoke_widget_json_slot("bot_open_behavior_slash_dialog")

    def _try_sam3_segment_track_video(
        self,
        *,
        path: str,
        text_prompt: str,
        mode: str,
        use_countgd: bool,
        model_name: str,
        to_frame: Optional[int],
        invoke_segment_track: Callable[[str, str, str, bool, str, int], bool],
    ) -> Optional[Dict[str, Any]]:
        if (
            str(model_name or "").strip().lower() != "sam3"
            or str(mode or "track").strip().lower() != "track"
        ):
            return None
        try:
            sam3_payload = self._tool_gui_sam3_agent_video_track(
                video_path=path,
                agent_prompt=text_prompt,
                llm_provider=str(self.provider or "").strip(),
                llm_model=str(self.model or "").strip(),
            )
            if isinstance(sam3_payload, dict) and bool(sam3_payload.get("ok", False)):
                return sam3_payload
            sam3_error = str(
                (sam3_payload or {}).get("error")
                or "SAM3 agent returned an unsuccessful result."
            )
        except Exception as exc:
            sam3_error = str(exc)
        return self._fallback_from_sam3_agent_to_gui_tracking(
            path=path,
            text_prompt=text_prompt,
            mode=mode,
            use_countgd=use_countgd,
            to_frame=to_frame,
            invoke_segment_track=invoke_segment_track,
            sam3_error=sam3_error,
        )

    def _fallback_from_sam3_agent_to_gui_tracking(
        self,
        *,
        path: str,
        text_prompt: str,
        mode: str,
        use_countgd: bool,
        to_frame: Optional[int],
        invoke_segment_track: Callable[[str, str, str, bool, str, int], bool],
        sam3_error: str,
    ) -> Dict[str, Any]:
        fallback_model = self._resolve_gui_track_fallback_model_name()
        self._resolve_backend_attr("logger", logger).warning(
            "SAM3 agent tracking failed; falling back to GUI video workflow "
            "session=%s model=%s fallback_model=%s error=%s",
            getattr(self, "session_id", ""),
            self.model,
            fallback_model,
            sam3_error,
        )
        fallback_payload = self._resolve_backend_attr(
            "segment_track_chat_video_tool", segment_track_chat_video_tool
        )(
            path=path,
            text_prompt=text_prompt,
            mode=mode,
            use_countgd=use_countgd,
            model_name=fallback_model,
            to_frame=to_frame,
            resolve_video_path=self._resolve_video_path_for_gui_tool,
            invoke_segment_track=invoke_segment_track,
            get_action_result=self._get_widget_action_result,
        )
        return annotate_sam3_fallback_payload(fallback_payload, sam3_error=sam3_error)

    def _resolve_behavior_labeling_llm_route(
        self, *, llm_provider: str = "", llm_model: str = ""
    ) -> tuple[str, str]:
        return resolve_behavior_labeling_llm_route(
            active_provider=str(self.provider or ""),
            active_model=str(self.model or ""),
            llm_provider=llm_provider,
            llm_model=llm_model,
        )

    def _prepare_label_behavior_segments_kwargs(
        self,
        *,
        path: str = "",
        behavior_labels: Any = None,
        use_defined_behavior_list: bool = True,
        segment_mode: str = "timeline",
        segment_frames: int = 60,
        segment_seconds: Optional[float] = None,
        sample_frames_per_segment: int = 4,
        frames_per_grid: Optional[int] = None,
        max_segments: int = 0,
        subject: str = "Agent",
        subject_term: str = "",
        overwrite_existing: bool = False,
        llm_profile: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        video_description: str = "",
        instance_count: Optional[int] = None,
        experiment_context: str = "",
        behavior_definitions: str = "",
        focus_points: str = "",
    ) -> Dict[str, Any]:
        resolved_provider, resolved_model = self._resolve_behavior_labeling_llm_route(
            llm_provider=llm_provider, llm_model=llm_model
        )
        if frames_per_grid is not None:
            sample_frames_per_segment = int(frames_per_grid)
        return {
            "path": path,
            "behavior_labels": behavior_labels,
            "use_defined_behavior_list": use_defined_behavior_list,
            "segment_mode": segment_mode,
            "segment_frames": segment_frames,
            "segment_seconds": segment_seconds,
            "sample_frames_per_segment": sample_frames_per_segment,
            "max_segments": max_segments,
            "subject": subject,
            "overwrite_existing": overwrite_existing,
            "llm_profile": llm_profile,
            "llm_provider": resolved_provider,
            "llm_model": resolved_model,
            "video_description": video_description,
            "instance_count": instance_count,
            "experiment_context": experiment_context,
            "behavior_definitions": behavior_definitions,
            "focus_points": focus_points,
            "subject_term": subject_term,
            "resolve_video_path": self._resolve_video_path_for_gui_tool,
            "invoke_label_behavior": self._make_label_behavior_invoker(),
            "get_action_result": self._get_widget_action_result,
        }

    @staticmethod
    def _extract_doi(text: str) -> str:
        return gui_extract_doi(text)

    @staticmethod
    def _extract_year(text: str) -> str:
        return gui_extract_year(text)

    @staticmethod
    def _normalize_citation_key(title: str, year: str, fallback: str = "paper") -> str:
        return gui_normalize_citation_key(title, year, fallback=fallback)

    def _resolve_bib_output_path(self, bib_file: str) -> Path:
        workspace = self._resolve_backend_attr(
            "get_agent_workspace_path", get_agent_workspace_path
        )()
        return gui_resolve_bib_output_path(bib_file, workspace=workspace)

    def _citation_fields_from_pdf_state(self) -> Dict[str, Any]:
        return gui_citation_fields_from_pdf_state(
            get_pdf_state=self._tool_gui_pdf_get_state,
            get_pdf_text=self._tool_gui_pdf_get_text,
        )

    def _citation_fields_from_web_state(self) -> Dict[str, Any]:
        return gui_citation_fields_from_web_state(
            get_web_state=self._tool_gui_web_get_state,
            get_web_text=self._tool_gui_web_get_dom_text,
        )

    def _build_save_citation_kwargs(
        self,
        *,
        key: str = "",
        bib_file: str = "",
        source: str = "auto",
        entry_type: str = "article",
        validate_before_save: bool = True,
        strict_validation: bool = False,
        verify_after_save: bool = False,
    ) -> Dict[str, Any]:
        validate_meta = self._resolve_backend_attr(
            "validate_citation_metadata", validate_citation_metadata
        )
        return {
            "key": key,
            "bib_file": bib_file,
            "source": source,
            "entry_type": entry_type,
            "validate_before_save": validate_before_save,
            "strict_validation": strict_validation,
            "verify_after_save": verify_after_save,
            "choose_pdf_fields": self._citation_fields_from_pdf_state,
            "choose_web_fields": self._citation_fields_from_web_state,
            "resolve_bib_path": self._resolve_bib_output_path,
            "validate_basic_fields": validate_basic_citation_fields,
            "validate_metadata": lambda fields, timeout: validate_meta(
                fields, timeout_s=timeout
            ),
            "merge_fields": lambda fields, validation, replace: merge_validated_fields(
                fields, validation, replace_when_confident=replace
            ),
            "load_bibtex": load_bibtex,
            "upsert_entry": upsert_entry,
            "save_bibtex": lambda path, entries, sort_keys=True: save_bibtex(
                path, entries, sort_keys=sort_keys
            ),
            "bib_entry_cls": BibEntry,
        }

    def _tool_gui_verify_citations(
        self, *, bib_file: str = "", limit: int = 200
    ) -> Dict[str, Any]:
        validate_meta = self._resolve_backend_attr(
            "validate_citation_metadata", validate_citation_metadata
        )
        return gui_verify_citations_tool(
            bib_file=bib_file,
            limit=limit,
            resolve_bib_path=self._resolve_bib_output_path,
            load_bibtex=load_bibtex,
            validate_metadata=lambda fields, timeout: validate_meta(
                fields, timeout_s=timeout
            ),
        )

    async def _tool_clawhub_search_skills(
        self, query: str, limit: int = 5
    ) -> Dict[str, Any]:
        self._emit_progress(f"ClawHub search: {str(query or '').strip()}")
        return await self._resolve_backend_attr(
            "clawhub_search_skills", clawhub_search_skills
        )(
            str(query or ""),
            limit=int(limit or 5),
            workspace=self._resolve_backend_attr(
                "get_agent_workspace_path", get_agent_workspace_path
            )(),
        )

    async def _tool_clawhub_install_skill(self, slug: str) -> Dict[str, Any]:
        self._emit_progress(f"Installing ClawHub skill: {str(slug or '').strip()}")
        return await self._resolve_backend_attr(
            "clawhub_install_skill", clawhub_install_skill
        )(
            str(slug or ""),
            workspace=self._resolve_backend_attr(
                "get_agent_workspace_path", get_agent_workspace_path
            )(),
        )

    def _prepare_start_realtime_stream_kwargs(
        self,
        *,
        camera_source: str = "",
        model_name: str = "",
        target_behaviors: Any = None,
        confidence_threshold: Optional[float] = None,
        viewer_type: str = "threejs",
        rtsp_transport: str = "auto",
        classify_eye_blinks: bool = False,
        blink_ear_threshold: Optional[float] = None,
        blink_min_consecutive_frames: Optional[int] = None,
        bot_report_enabled: bool = False,
        bot_report_interval_sec: Optional[float] = None,
        bot_watch_labels: Any = None,
        bot_email_report: bool = False,
        bot_email_to: str = "",
        save_detection_segments: bool = False,
        detection_segment_targets: Any = None,
        detection_segment_output_dir: str = "",
        detection_segment_prebuffer_sec: Optional[float] = None,
        detection_segment_postbuffer_sec: Optional[float] = None,
        detection_segment_min_duration_sec: Optional[float] = None,
        detection_segment_max_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        source_intent = infer_realtime_camera_intent(
            camera_source=camera_source,
            prompt=str(self.prompt or ""),
            model_name=model_name,
            classify_eye_blinks=bool(classify_eye_blinks),
        )
        resolved_camera_source = self._resolve_camera_source_by_intent(
            camera_source, intent=source_intent
        )
        from annolid.utils.log_paths import resolve_annolid_realtime_logs_root
        from annolid.utils.model_assets import pretrained_models_dir

        write_roots = [Path(self.workspace), resolve_annolid_realtime_logs_root()]
        read_roots = [
            Path(self.workspace),
            resolve_annolid_realtime_logs_root(),
            pretrained_models_dir(),
        ]
        return {
            "camera_source": resolved_camera_source,
            "model_name": model_name,
            "target_behaviors": target_behaviors,
            "confidence_threshold": confidence_threshold,
            "viewer_type": viewer_type,
            "rtsp_transport": rtsp_transport,
            "classify_eye_blinks": classify_eye_blinks,
            "blink_ear_threshold": blink_ear_threshold,
            "blink_min_consecutive_frames": blink_min_consecutive_frames,
            "bot_report_enabled": bot_report_enabled,
            "bot_report_interval_sec": bot_report_interval_sec,
            "bot_watch_labels": bot_watch_labels,
            "bot_email_report": bot_email_report,
            "bot_email_to": bot_email_to,
            "save_detection_segments": save_detection_segments,
            "detection_segment_targets": detection_segment_targets,
            "detection_segment_output_dir": detection_segment_output_dir,
            "detection_segment_prebuffer_sec": detection_segment_prebuffer_sec,
            "detection_segment_postbuffer_sec": detection_segment_postbuffer_sec,
            "detection_segment_min_duration_sec": detection_segment_min_duration_sec,
            "detection_segment_max_duration_sec": detection_segment_max_duration_sec,
            "allowed_write_roots": write_roots,
            "allowed_read_roots": read_roots,
            "invoke_start": self._make_start_realtime_invoker(),
            "get_action_result": self._get_widget_action_result,
        }

    def _resolve_stream_probe_camera_source(self, camera_source: str) -> str:
        source_intent = infer_stream_probe_intent(
            camera_source=camera_source, prompt=str(self.prompt or "")
        )
        return self._resolve_camera_source_by_intent(
            camera_source, intent=source_intent
        )

    async def _finalize_stream_probe_result(
        self,
        *,
        payload: Dict[str, Any],
        resolved_camera_source: str,
        email_to: str,
        email_subject: str,
        email_content: str,
    ) -> Dict[str, Any]:
        return await finalize_stream_probe_payload(
            payload=payload,
            resolved_camera_source=resolved_camera_source,
            email_to=email_to,
            email_subject=email_subject,
            email_content=email_content,
            open_snapshot_on_canvas=lambda snapshot_path: self._invoke_widget_slot(
                "bot_open_image", _qarg(str, snapshot_path)
            ),
            send_email_fn=self._send_camera_snapshot_email,
            build_mission_status_fn=build_camera_mission_status,
        )

    async def _tool_gui_automation_schedule(
        self,
        *,
        action: str = "",
        task_id: str = "",
        name: str = "",
        task_type: str = "",
        every_seconds: float = 0.0,
        camera_source: str = "",
        email_to: str = "",
        notes: str = "",
        run_immediately: bool = True,
        max_runs: Optional[int] = None,
    ) -> Dict[str, Any]:
        host = extract_host_window(self.widget)
        manager = getattr(host, "ai_chat_manager", None) if host is not None else None
        scheduler = getattr(manager, "_task_scheduler", None)
        tool = AutomationSchedulerTool(scheduler=scheduler)
        channel, chat_id = resolve_inbound_channel_chat_id(self.inbound)
        tool.set_context(channel, chat_id)
        result = await tool.execute(
            action=str(action or "").strip(),
            task_id=str(task_id or "").strip(),
            name=str(name or "").strip(),
            task_type=str(task_type or "").strip(),
            every_seconds=float(every_seconds or 0.0),
            camera_source=str(camera_source or "").strip(),
            email_to=str(email_to or "").strip(),
            notes=str(notes or "").strip(),
            run_immediately=bool(run_immediately),
            max_runs=max_runs,
        )
        if str(result or "").startswith("Error:"):
            return {"ok": False, "error": str(result)}
        return {"ok": True, "result": str(result)}

    async def _tool_gui_cron(
        self, *, action: str = "", job_id: str = ""
    ) -> Dict[str, Any]:
        host = extract_host_window(self.widget)
        manager = getattr(host, "ai_chat_manager", None) if host is not None else None
        store_path = None
        if manager is not None:
            service = getattr(manager, "_cron_service", None)
            if service is not None:
                store_path = getattr(service, "_store_path", None)
        tool = CronTool(store_path=store_path)
        channel, chat_id = resolve_inbound_channel_chat_id(self.inbound)
        tool.set_context(channel, chat_id)
        result = await tool.execute(
            action=str(action or "").strip(),
            job_id=str(job_id or "").strip(),
        )
        if str(result or "").startswith("Error:"):
            return {"ok": False, "error": str(result)}
        return {"ok": True, "result": str(result)}

    async def _tool_gui_dream_memory(
        self, *, action: str = "run", run_id: str = ""
    ) -> Dict[str, Any]:
        return run_chat_dream_action(action=action, run_id=run_id)

    def _resolve_slash_workspace(self) -> Path:
        if hasattr(self, "_get_workspace"):
            try:
                return Path(self._get_workspace())
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Falling back to default workspace path: %s", exc)
        return Path(
            self._resolve_backend_attr(
                "get_agent_workspace_path", get_agent_workspace_path
            )()
        )

    def _resolve_effective_allowed_read_roots(self) -> List[Path]:
        existing = getattr(self, "_allowed_read_roots", None)
        if existing:
            return [Path(p) for p in existing]
        roots: List[Path] = []
        if hasattr(self, "_pdf_search_roots"):
            with contextlib.suppress(Exception):
                roots.extend(Path(p) for p in self._pdf_search_roots())
        if hasattr(self, "_vcs_read_roots"):
            with contextlib.suppress(Exception):
                roots.extend(Path(p) for p in self._vcs_read_roots())
        return roots

    async def _tool_gui_remember_slash(self, *, note: str = "") -> Dict[str, Any]:
        from annolid.services.chat_bot_commands import run_chat_remember_command

        return run_chat_remember_command(
            note=note, workspace=self._resolve_slash_workspace()
        )

    async def _tool_gui_memory_slash(
        self, *, action: str = "show", query: str = "", target: str = ""
    ) -> Dict[str, Any]:
        from annolid.services.chat_bot_commands import run_chat_memory_command

        return run_chat_memory_command(
            action=action,
            query=query,
            target=target,
            workspace=self._resolve_slash_workspace(),
        )

    async def _tool_gui_think_slash(self, *, level: str = "") -> Dict[str, Any]:
        if self.widget is None:
            return {"ok": False, "error": "Chat widget is unavailable for `/think`."}
        payload = {"level": str(level or "").strip().lower()}
        res = await asyncio.to_thread(
            self._invoke_widget_json_slot,
            "bot_set_reasoning_effort",
            _qarg(str, json.dumps(payload, ensure_ascii=False)),
        )
        if isinstance(res, dict) and not res.get("transport_error"):
            return res
        return {"ok": False, "error": "Failed to update reasoning effort."}

    async def _tool_gui_approve_slash(
        self, *, action: str = "status", value: str = ""
    ) -> Dict[str, Any]:
        if self.widget is None:
            return {"ok": False, "error": "Chat widget is unavailable for `/approve`."}
        payload = {
            "action": str(action or "status").strip().lower(),
            "value": str(value or "").strip().lower(),
        }
        res = await asyncio.to_thread(
            self._invoke_widget_json_slot,
            "bot_manage_approval_policy",
            _qarg(str, json.dumps(payload, ensure_ascii=False)),
        )
        if isinstance(res, dict) and not res.get("transport_error"):
            return res
        return {"ok": False, "error": "Failed to update approval policy."}

    async def _tool_gui_routine_slash(
        self,
        *,
        action: str = "list",
        name: str = "",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from annolid.services.chat_bot_commands import run_chat_routine_command

        act = str(action or "list").strip().lower()
        if act in {"record", "stop"}:
            if self.widget is None:
                return {
                    "ok": False,
                    "error": "Chat widget is unavailable for routine recording.",
                }
            payload = {
                "action": act,
                "name": str(name or "").strip(),
                "workspace": str(self._resolve_slash_workspace()),
            }
            res = await asyncio.to_thread(
                self._invoke_widget_json_slot,
                "bot_manage_routine_recording",
                _qarg(str, json.dumps(payload, ensure_ascii=False)),
            )
            if isinstance(res, dict) and not res.get("transport_error"):
                return res
            return {"ok": False, "error": "Failed to update routine recording."}

        res = run_chat_routine_command(
            action=act,
            name=name,
            params=params,
            workspace=self._resolve_slash_workspace(),
        )
        if act == "run" and res.get("ok") and res.get("replay_prompt"):
            # Re-queue the compiled replay prompt into the chat composer/runner.
            if self.widget is not None:
                self._invoke_widget_slot(
                    "bot_set_chat_prompt",
                    _qarg(str, str(res["replay_prompt"])),
                )
                self._invoke_widget_slot("bot_send_chat_prompt")
                return {
                    "ok": True,
                    "result": (
                        f"Queued learned routine `{res.get('slug')}` for execution:\n\n"
                        f"{res['replay_prompt']}"
                    ),
                }
        return res

    async def _tool_gui_swarm_slash(
        self,
        *,
        action: str = "status",
        task: str = "",
        mode: str = "chief_of_staff",
        max_turns: int = 8,
        agents: Optional[List[str]] = None,
        swarm_id: str = "",
    ) -> Dict[str, Any]:
        from annolid.services.chat_bot_commands import run_chat_swarm_control_command

        act = str(action or "status").strip().lower()
        if act == "view":
            return self._tool_gui_open_threejs_example("swarm")
        if act in {"status", "stop", "help"}:
            return run_chat_swarm_control_command(action=act, swarm_id=swarm_id)
        if act == "run" and str(task or "").strip():
            # Queue a clean swarm-tool prompt so AgentLoop invokes run_swarm with full policy & UI streaming.
            agents_clause = f" with agents {', '.join(agents)}" if agents else ""
            swarm_prompt = (
                f"Use the `run_swarm` tool in mode='{mode}' (max_turns={int(max_turns)})"
                f"{agents_clause} to accomplish this task: {task}"
            )
            if self.widget is not None:
                self._invoke_widget_slot(
                    "bot_set_chat_prompt", _qarg(str, swarm_prompt)
                )
                self._invoke_widget_slot("bot_send_chat_prompt")
                return {
                    "ok": True,
                    "result": (
                        f"Launched `{mode}` swarm (max_turns={int(max_turns)}) for: {task}"
                    ),
                }
            return {"ok": True, "result": swarm_prompt}
        return run_chat_swarm_control_command(action="help")

    @staticmethod
    def _annolid_project_root() -> Path:
        return Path(__file__).resolve().parents[3]

    def _select_annolid_reference_paths(
        self, *, topic: str, include_code_refs: bool
    ) -> list[str]:
        return select_annolid_reference_paths(
            root=self._annolid_project_root(),
            topic=topic,
            include_code_refs=include_code_refs,
        )

    async def _generate_tutorial_with_model(
        self,
        *,
        topic: str,
        level: str,
        evidence_rows: list[tuple[str, list[str]]],
        references: list[str],
    ) -> str:
        system_prompt, user_prompt = build_tutorial_model_prompts(
            topic=topic,
            level=level,
            evidence_rows=evidence_rows,
            references=references,
        )
        return await generate_tutorial_text_with_provider(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            provider=self.provider,
            model=self.model,
            settings=self.settings,
            session_id=self.session_id,
            provider_dependency_error=self._provider_dependency_error,
            resolve_provider_kind=self._resolve_backend_attr(
                "resolve_chat_provider_kind", resolve_chat_provider_kind
            ),
            build_ollama_llm_callable=self._build_ollama_llm_callable,
            run_openai=self._resolve_backend_attr("run_chat_openai", run_chat_openai),
            run_gemini=self._resolve_backend_attr("run_chat_gemini", run_chat_gemini),
            agent_loop_llm_timeout_seconds=self._agent_loop_llm_timeout_seconds,
        )

    async def _run_generate_annolid_tutorial_impl(
        self,
        *,
        topic: str,
        level: str,
        save_to_file: bool,
        include_code_refs: bool,
        open_in_web_viewer: bool,
        tutorials_dir_provider: Callable[[], Path],
    ) -> Dict[str, Any]:
        return await run_generate_annolid_tutorial(
            topic=topic,
            level=level,
            save_to_file=save_to_file,
            include_code_refs=include_code_refs,
            open_in_web_viewer=open_in_web_viewer,
            project_root=self._annolid_project_root(),
            select_reference_paths_cb=self._select_annolid_reference_paths,
            collect_evidence_cb=collect_tutorial_evidence,
            generate_with_model_cb=self._generate_tutorial_with_model,
            build_fallback_cb=build_tutorial_fallback_markdown,
            tutorials_dir_provider=tutorials_dir_provider,
            open_url_cb=self._tool_gui_open_url,
        )

    async def _tool_gui_self_update(
        self,
        *,
        channel: str = "stable",
        timeout_s: float = 4.0,
        require_signature: bool = False,
        execute: bool = False,
        run_post_check: bool = True,
        operator_consent: str = "",
    ) -> Dict[str, Any]:
        channel_name = normalize_self_update_channel(channel)
        if not bool(execute):
            payload = self._resolve_backend_attr(
                "check_gui_agent_update", check_gui_agent_update
            )(
                project="annolid",
                channel=channel_name,
                timeout_s=max(1.0, float(timeout_s)),
                require_signature=bool(require_signature),
            )
            result = dict(payload or {})
            result["status"] = "checked"
            result["ok"] = True
            return result

        if (
            bool(execute)
            and self._resolve_backend_attr(
                "bot_update_requires_operator_consent",
                bot_update_requires_operator_consent,
            )()
        ):
            if not self._resolve_backend_attr(
                "has_operator_consent", has_operator_consent
            )(operator_consent):
                return {
                    "ok": False,
                    "status": "blocked",
                    "reason": "operator_consent_required",
                    "required_phrase": self._resolve_backend_attr(
                        "operator_consent_phrase", operator_consent_phrase
                    )(),
                }

        payload, exit_code = self._resolve_backend_attr(
            "run_agent_update", run_agent_update
        )(
            project="annolid",
            channel=channel_name,
            timeout_s=max(1.0, float(timeout_s)),
            require_signature=bool(require_signature),
            execute=bool(execute),
            skip_post_check=not bool(run_post_check),
        )
        result = dict(payload or {})
        result["ok"] = is_self_update_status_ok(exit_code, result)
        return result

    @staticmethod
    def _normalize_email_recipient(value: str) -> str:
        return normalize_email_recipient(value)

    @staticmethod
    def _is_network_camera_source(value: str) -> bool:
        return is_network_camera_source(value)

    @staticmethod
    def _looks_like_network_camera_intent(text: str) -> bool:
        return looks_like_network_camera_intent(text)

    def _resolve_camera_source_by_intent(
        self, camera_source: str, *, intent: str
    ) -> str:
        return resolve_camera_source_by_intent(
            camera_source,
            intent=intent,
            preferred_resolver=self._resolve_preferred_camera_source,
        )

    @staticmethod
    def _extract_camera_source_from_memory_text(text: str) -> str:
        return extract_camera_source_from_memory_text(text)

    def _select_preferred_camera_from_sources(
        self,
        explicit: str,
        *,
        realtime_defaults: Mapping[str, Any],
        memory_text: str,
        prefer_network: bool,
    ) -> str:
        candidates = collect_host_camera_candidates(self.widget)
        configured = str(
            (realtime_defaults or {}).get("camera_index", "") or ""
        ).strip()
        if configured:
            candidates.append(configured)
        remembered = self._extract_camera_source_from_memory_text(memory_text)
        if remembered:
            candidates.append(remembered)
        return select_preferred_camera_source(
            explicit, candidates, prefer_network=prefer_network
        )

    def _probe_stream_source_impl(
        self,
        camera_source: str,
        rtsp_transport: str,
        timeout_sec: float,
        probe_frames: int,
        save_snapshot: bool,
        *,
        snapshots_dir_provider: Callable[[], Path],
    ) -> Dict[str, Any]:
        return probe_stream_source(
            camera_source,
            rtsp_transport=rtsp_transport,
            timeout_sec=timeout_sec,
            probe_frames=probe_frames,
            save_snapshot=save_snapshot,
            snapshots_dir_provider=snapshots_dir_provider,
            source_normalizer=lambda src, transport: build_realtime_launch_payload(
                camera_source=src,
                model_name="yolo11n",
                rtsp_transport=transport,
            )[0].camera_index,
            annotate_frame=_annotate_snapshot_frame,
            redact_source=gui_redact_camera_source_for_bot_display,
        )

    async def _tool_gui_annolid_run(
        self,
        command: str,
        working_dir: str = "",
        allow_mutation: bool = False,
    ) -> Dict[str, Any]:
        return await self._resolve_backend_attr("chat_annolid_run", chat_annolid_run)(
            command=command,
            working_dir=working_dir,
            allow_mutation=allow_mutation,
        )

    def _build_rename_file_kwargs(
        self,
        *,
        source_path: str = "",
        new_name: str = "",
        new_path: str = "",
        use_active_file: bool = False,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        workspace = self._resolve_backend_attr(
            "get_agent_workspace_path", get_agent_workspace_path
        )()
        return {
            "source_path": source_path,
            "new_name": new_name,
            "new_path": new_path,
            "use_active_file": use_active_file,
            "overwrite": overwrite,
            "get_pdf_state": self._tool_gui_pdf_get_state,
            "get_active_video_path": self._get_active_video_path,
            "workspace": workspace,
            "run_rename": lambda current, target_name, target_path, overwrite_flag: str(
                self._run_async(
                    RenameFileTool(allowed_dir=workspace).execute(
                        path=current,
                        new_name=target_name,
                        new_path=target_path,
                        overwrite=overwrite_flag,
                    )
                )
                or ""
            ),
            "reopen_pdf": lambda resolved_new_path: self._invoke_widget_slot(
                "bot_open_pdf", _qarg(str, str(resolved_new_path))
            ),
        }

    def _get_active_video_path(self) -> str:
        widget = self.widget
        host = getattr(widget, "host_window_widget", None) if widget else None
        return str(getattr(host, "video_file", "") or "").strip()


__all__ = [
    "EmailTool",
    "StreamingChatToolRunnerMixin",
    "build_tool_approval_payload",
    "collect_host_camera_candidates",
    "collect_host_email_candidates",
    "extract_host_window",
    "format_direct_gui_command_output",
    "resolve_inbound_channel_chat_id",
]
