"""Consolidated GUI chat tool and transport service facades.

Replaces scattered 10-35 line pass-through wrappers with a single navigable
module while preserving legacy ``annolid.services.chat_*`` compatibility shims.
"""

from __future__ import annotations

from typing import Any

from annolid.core.agent.bus import InboundMessage, MessageBus, OutboundMessage
from annolid.core.agent.channels.zulip import ZulipChannel
from annolid.core.agent.gui_backend.session_io import decode_outbound_chat_event
from annolid.core.agent.gui_backend.tool_handlers_arxiv import (
    arxiv_search_tool,
    list_local_pdfs,
    safe_run_arxiv_search,
)
from annolid.core.agent.gui_backend.tool_handlers_chat_controls import (
    run_ai_text_segmentation_tool,
    select_annotation_model_tool,
    send_chat_prompt_tool,
    set_ai_text_prompt_tool,
    set_chat_model_tool,
    set_chat_prompt_tool,
    set_frame_tool,
    track_next_frames_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_citations import (
    add_citation_raw_tool,
    citation_fields_from_pdf_state,
    citation_fields_from_web_state,
    extract_doi,
    extract_year,
    list_citations_tool,
    normalize_citation_key,
    resolve_bib_output_path,
    save_citation_tool,
    verify_citations_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_filesystem import (
    rename_file_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_realtime import (
    _redact_camera_source_for_bot_display as redact_camera_source_for_bot_display,
    check_stream_source_tool,
    get_realtime_status_tool,
    list_log_files_tool,
    list_logs_tool,
    list_realtime_logs_tool,
    list_realtime_models_tool,
    open_log_folder_tool,
    read_log_file_tool,
    remove_log_folder_tool,
    search_logs_tool,
    start_realtime_stream_tool,
    stop_realtime_stream_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_shape_files import (
    delete_shapes_in_annotation_tool,
    list_shapes_in_annotation_tool,
    relabel_shapes_in_annotation_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_shapes import (
    delete_selected_shapes_tool,
    list_shapes_tool,
    select_shapes_tool,
    set_selected_shape_label_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_tracking_correction import (
    correct_tracking_ndjson_tool as gui_correct_tracking_ndjson_tool,
)


def correct_chat_tracking_ndjson_tool(**kwargs: Any) -> dict[str, Any]:
    return gui_correct_tracking_ndjson_tool(**kwargs)


__all__ = [
    "InboundMessage",
    "MessageBus",
    "OutboundMessage",
    "ZulipChannel",
    "add_citation_raw_tool",
    "arxiv_search_tool",
    "check_stream_source_tool",
    "citation_fields_from_pdf_state",
    "citation_fields_from_web_state",
    "correct_chat_tracking_ndjson_tool",
    "decode_outbound_chat_event",
    "delete_selected_shapes_tool",
    "delete_shapes_in_annotation_tool",
    "extract_doi",
    "extract_year",
    "get_realtime_status_tool",
    "list_citations_tool",
    "list_local_pdfs",
    "list_log_files_tool",
    "list_logs_tool",
    "list_realtime_logs_tool",
    "list_realtime_models_tool",
    "list_shapes_in_annotation_tool",
    "list_shapes_tool",
    "normalize_citation_key",
    "open_log_folder_tool",
    "read_log_file_tool",
    "redact_camera_source_for_bot_display",
    "relabel_shapes_in_annotation_tool",
    "remove_log_folder_tool",
    "rename_file_tool",
    "resolve_bib_output_path",
    "run_ai_text_segmentation_tool",
    "safe_run_arxiv_search",
    "save_citation_tool",
    "search_logs_tool",
    "select_annotation_model_tool",
    "select_shapes_tool",
    "send_chat_prompt_tool",
    "set_ai_text_prompt_tool",
    "set_chat_model_tool",
    "set_chat_prompt_tool",
    "set_frame_tool",
    "set_selected_shape_label_tool",
    "start_realtime_stream_tool",
    "stop_realtime_stream_tool",
    "track_next_frames_tool",
    "verify_citations_tool",
]
