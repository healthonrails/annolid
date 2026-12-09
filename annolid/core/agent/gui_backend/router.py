"""Direct GUI command dispatch router delegating to focused domain handler registries."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict

from annolid.core.agent.gui_backend.router_media_behavior import (
    MEDIA_BEHAVIOR_HANDLERS,
)
from annolid.core.agent.gui_backend.router_realtime_logs import (
    REALTIME_LOGS_HANDLERS,
    _safe_source_for_display as _safe_source_for_display,
)
from annolid.core.agent.gui_backend.router_vcs_devtools import (
    VCS_DEVTOOLS_HANDLERS,
)
from annolid.core.agent.gui_backend.router_workspace_citations import (
    WORKSPACE_CITATIONS_HANDLERS,
)

_COMMAND_DISPATCH = {
    **MEDIA_BEHAVIOR_HANDLERS,
    **REALTIME_LOGS_HANDLERS,
    **VCS_DEVTOOLS_HANDLERS,
    **WORKSPACE_CITATIONS_HANDLERS,
}


async def _run_handler(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    res = func(*args, **kwargs)
    if asyncio.iscoroutine(res):
        return await res
    return res


async def execute_direct_gui_command(
    command: Dict[str, Any],
    *,
    open_video: Callable[[str], Any],
    describe_image: Callable[..., Any],
    open_url: Callable[[str], Any],
    open_in_browser: Callable[[str], Any],
    open_threejs: Callable[[str], Any],
    open_threejs_example: Callable[[str], Any],
    open_pdf: Callable[[str], Any],
    pdf_summarize: Callable[..., Any],
    set_frame: Callable[[int], Any],
    track_next_frames: Callable[[int], Any],
    segment_track_video: Callable[..., Any],
    describe_video_behavior: Callable[..., Any] | None = None,
    label_behavior_segments: Callable[..., Any],
    process_video_behaviors: Callable[..., Any],
    score_aggression_bouts: Callable[..., Any],
    sam3_agent_video_track: Callable[..., Any],
    correct_tracking_ndjson: Callable[..., Any],
    behavior_catalog: Callable[..., Any],
    start_realtime_stream: Callable[..., Any],
    stop_realtime_stream: Callable[[], Any],
    get_realtime_status: Callable[[], Any],
    list_realtime_models: Callable[[], Any],
    list_realtime_logs: Callable[[], Any],
    git_status: Callable[..., Any],
    git_diff: Callable[..., Any],
    git_log: Callable[..., Any],
    github_pr_status: Callable[..., Any],
    github_pr_checks: Callable[..., Any],
    list_logs: Callable[[], Any],
    open_log_folder: Callable[[str], Any],
    remove_log_folder: Callable[[str], Any],
    list_log_files: Callable[..., Any],
    read_log_file: Callable[..., Any],
    search_logs: Callable[..., Any],
    check_stream_source: Callable[..., Any],
    list_pdfs: Callable[..., Any],
    clawhub_search_skills: Callable[..., Any],
    clawhub_install_skill: Callable[..., Any],
    set_chat_model: Callable[[str, str], Any],
    rename_file: Callable[..., Any],
    list_citations: Callable[..., Any],
    verify_citations: Callable[..., Any],
    add_citation_raw: Callable[..., Any],
    save_citation: Callable[..., Any],
    generate_annolid_tutorial: Callable[..., Any],
    automation_schedule: Callable[..., Any],
    cron: Callable[..., Any],
    open_track_dialog: Callable[[], Any] | None = None,
    open_behavior_dialog: Callable[[], Any] | None = None,
    open_sim2real_studio: Callable[..., Any] | None = None,
    open_agent_capabilities: Callable[[], Any] | None = None,
    list_dir: Callable[..., Any],
    read_file: Callable[..., Any],
    exec_command: Callable[..., Any],
    annolid_run: Callable[..., Any],
    exec_start: Callable[..., Any],
    exec_process: Callable[..., Any],
    self_update: Callable[..., Any] | None = None,
    dream_memory: Callable[..., Any] | None = None,
    stats_slash: Callable[..., Any] | None = None,
    qc_slash: Callable[..., Any] | None = None,
    report_slash: Callable[..., Any] | None = None,
) -> str | Dict[str, Any]:
    """Dispatch a parsed direct GUI command through the domain handler registry."""
    if not command:
        return {"message": "", "payload": {}}
    name = str(command.get("name") or "")
    handler_fn = _COMMAND_DISPATCH.get(name)
    if handler_fn is None:
        return ""
    args = dict(command.get("args") or {})
    handlers: Dict[str, Callable[..., Any] | None] = {
        "open_video": open_video,
        "describe_image": describe_image,
        "open_url": open_url,
        "open_in_browser": open_in_browser,
        "open_threejs": open_threejs,
        "open_threejs_example": open_threejs_example,
        "open_pdf": open_pdf,
        "pdf_summarize": pdf_summarize,
        "set_frame": set_frame,
        "track_next_frames": track_next_frames,
        "segment_track_video": segment_track_video,
        "describe_video_behavior": describe_video_behavior,
        "label_behavior_segments": label_behavior_segments,
        "process_video_behaviors": process_video_behaviors,
        "score_aggression_bouts": score_aggression_bouts,
        "sam3_agent_video_track": sam3_agent_video_track,
        "correct_tracking_ndjson": correct_tracking_ndjson,
        "behavior_catalog": behavior_catalog,
        "start_realtime_stream": start_realtime_stream,
        "stop_realtime_stream": stop_realtime_stream,
        "get_realtime_status": get_realtime_status,
        "list_realtime_models": list_realtime_models,
        "list_realtime_logs": list_realtime_logs,
        "git_status": git_status,
        "git_diff": git_diff,
        "git_log": git_log,
        "github_pr_status": github_pr_status,
        "github_pr_checks": github_pr_checks,
        "list_logs": list_logs,
        "open_log_folder": open_log_folder,
        "remove_log_folder": remove_log_folder,
        "list_log_files": list_log_files,
        "read_log_file": read_log_file,
        "search_logs": search_logs,
        "check_stream_source": check_stream_source,
        "list_pdfs": list_pdfs,
        "clawhub_search_skills": clawhub_search_skills,
        "clawhub_install_skill": clawhub_install_skill,
        "set_chat_model": set_chat_model,
        "rename_file": rename_file,
        "list_citations": list_citations,
        "verify_citations": verify_citations,
        "add_citation_raw": add_citation_raw,
        "save_citation": save_citation,
        "generate_annolid_tutorial": generate_annolid_tutorial,
        "automation_schedule": automation_schedule,
        "cron": cron,
        "open_track_dialog": open_track_dialog,
        "open_behavior_dialog": open_behavior_dialog,
        "open_sim2real_studio": open_sim2real_studio,
        "open_agent_capabilities": open_agent_capabilities,
        "list_dir": list_dir,
        "read_file": read_file,
        "exec_command": exec_command,
        "annolid_run": annolid_run,
        "exec_start": exec_start,
        "exec_process": exec_process,
        "self_update": self_update,
        "dream_memory": dream_memory,
        "stats_slash": stats_slash,
        "qc_slash": qc_slash,
        "report_slash": report_slash,
    }
    return await handler_fn(args, handlers, _run_handler)
