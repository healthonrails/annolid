"""Direct GUI command dispatch router delegating to focused domain handler registries."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping as MappingABC
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping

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

_KNOWN_HANDLER_KEYS: tuple[str, ...] = (
    "open_video",
    "describe_image",
    "open_url",
    "open_in_browser",
    "open_threejs",
    "open_threejs_example",
    "open_pdf",
    "pdf_summarize",
    "set_frame",
    "track_next_frames",
    "segment_track_video",
    "describe_video_behavior",
    "label_behavior_segments",
    "process_video_behaviors",
    "score_aggression_bouts",
    "sam3_agent_video_track",
    "correct_tracking_ndjson",
    "behavior_catalog",
    "start_realtime_stream",
    "stop_realtime_stream",
    "get_realtime_status",
    "list_realtime_models",
    "list_realtime_logs",
    "git_status",
    "git_diff",
    "git_log",
    "github_pr_status",
    "github_pr_checks",
    "list_logs",
    "open_log_folder",
    "remove_log_folder",
    "list_log_files",
    "read_log_file",
    "search_logs",
    "check_stream_source",
    "list_pdfs",
    "clawhub_search_skills",
    "clawhub_install_skill",
    "set_chat_model",
    "rename_file",
    "list_citations",
    "verify_citations",
    "add_citation_raw",
    "save_citation",
    "generate_annolid_tutorial",
    "automation_schedule",
    "cron",
    "open_track_dialog",
    "open_behavior_dialog",
    "open_sim2real_studio",
    "open_agent_capabilities",
    "list_dir",
    "read_file",
    "exec_command",
    "annolid_run",
    "exec_start",
    "exec_process",
    "self_update",
    "dream_memory",
    "remember_slash",
    "memory_slash",
    "think_slash",
    "swarm_slash",
    "routine_slash",
    "approve_slash",
    "stats_slash",
    "qc_slash",
    "report_slash",
    "doctor_slash",
    "compact_slash",
    "diff_slash",
    "materialize_slash",
    "merge_slash",
    "snapshot_slash",
    "split_slash",
)


@dataclass(frozen=True)
class DirectCommandResult:
    """Normalized typed return value for direct GUI command dispatch."""

    message: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"message": self.message, "payload": dict(self.payload)}

    @classmethod
    def from_raw(cls, raw: Any) -> "DirectCommandResult":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            payload = raw.get("payload")
            return cls(
                message=str(raw.get("message") or ""),
                payload=dict(payload) if isinstance(payload, dict) else {},
            )
        return cls(message=str(raw or ""), payload={})


class DirectCommandHandlers(MappingABC[str, Callable[..., Any] | None]):
    """Typed read-only Mapping of GUI command callbacks replacing 62 kwargs."""

    def __init__(
        self,
        mapping: Mapping[str, Callable[..., Any] | None] | None = None,
        **kwargs: Callable[..., Any] | None,
    ) -> None:
        merged: Dict[str, Callable[..., Any] | None] = {
            key: None for key in _KNOWN_HANDLER_KEYS
        }
        if mapping is not None:
            merged.update(dict(mapping))
        if kwargs:
            merged.update(kwargs)
        self._handlers = merged

    def __getitem__(self, key: str) -> Callable[..., Any] | None:
        return self._handlers[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._handlers)

    def __len__(self) -> int:
        return len(self._handlers)

    def as_mapping(self) -> Dict[str, Callable[..., Any] | None]:
        return dict(self._handlers)


async def _run_handler(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    res = func(*args, **kwargs)
    if asyncio.iscoroutine(res):
        return await res
    return res


def _normalize_handler_mapping(
    handlers: DirectCommandHandlers | Mapping[str, Callable[..., Any] | None] | None,
    overrides: Mapping[str, Callable[..., Any] | None],
) -> Dict[str, Callable[..., Any] | None]:
    if isinstance(handlers, DirectCommandHandlers):
        merged = handlers.as_mapping()
    else:
        merged = {key: None for key in _KNOWN_HANDLER_KEYS}
        if handlers is not None:
            merged.update(dict(handlers))
    for key, fn in overrides.items():
        if fn is not None or key not in merged:
            merged[key] = fn
    return merged


async def dispatch_direct_gui_command(
    command: Dict[str, Any],
    handlers: DirectCommandHandlers | Mapping[str, Callable[..., Any] | None],
) -> DirectCommandResult:
    """Dispatch a parsed direct GUI command and always return a DirectCommandResult."""
    if not command:
        return DirectCommandResult()
    name = str(command.get("name") or "")
    handler_fn = _COMMAND_DISPATCH.get(name)
    if handler_fn is None:
        return DirectCommandResult()
    args = dict(command.get("args") or {})
    normalized = _normalize_handler_mapping(handlers, {})
    raw = await handler_fn(args, normalized, _run_handler)
    return DirectCommandResult.from_raw(raw)


async def execute_direct_gui_command(
    command: Dict[str, Any],
    *,
    handlers: DirectCommandHandlers
    | Mapping[str, Callable[..., Any] | None]
    | None = None,
    open_video: Callable[[str], Any] | None = None,
    describe_image: Callable[..., Any] | None = None,
    open_url: Callable[[str], Any] | None = None,
    open_in_browser: Callable[[str], Any] | None = None,
    open_threejs: Callable[[str], Any] | None = None,
    open_threejs_example: Callable[[str], Any] | None = None,
    open_pdf: Callable[[str], Any] | None = None,
    pdf_summarize: Callable[..., Any] | None = None,
    set_frame: Callable[[int], Any] | None = None,
    track_next_frames: Callable[[int], Any] | None = None,
    segment_track_video: Callable[..., Any] | None = None,
    describe_video_behavior: Callable[..., Any] | None = None,
    label_behavior_segments: Callable[..., Any] | None = None,
    process_video_behaviors: Callable[..., Any] | None = None,
    score_aggression_bouts: Callable[..., Any] | None = None,
    sam3_agent_video_track: Callable[..., Any] | None = None,
    correct_tracking_ndjson: Callable[..., Any] | None = None,
    behavior_catalog: Callable[..., Any] | None = None,
    start_realtime_stream: Callable[..., Any] | None = None,
    stop_realtime_stream: Callable[[], Any] | None = None,
    get_realtime_status: Callable[[], Any] | None = None,
    list_realtime_models: Callable[[], Any] | None = None,
    list_realtime_logs: Callable[[], Any] | None = None,
    git_status: Callable[..., Any] | None = None,
    git_diff: Callable[..., Any] | None = None,
    git_log: Callable[..., Any] | None = None,
    github_pr_status: Callable[..., Any] | None = None,
    github_pr_checks: Callable[..., Any] | None = None,
    list_logs: Callable[[], Any] | None = None,
    open_log_folder: Callable[[str], Any] | None = None,
    remove_log_folder: Callable[[str], Any] | None = None,
    list_log_files: Callable[..., Any] | None = None,
    read_log_file: Callable[..., Any] | None = None,
    search_logs: Callable[..., Any] | None = None,
    check_stream_source: Callable[..., Any] | None = None,
    list_pdfs: Callable[..., Any] | None = None,
    clawhub_search_skills: Callable[..., Any] | None = None,
    clawhub_install_skill: Callable[..., Any] | None = None,
    set_chat_model: Callable[[str, str], Any] | None = None,
    rename_file: Callable[..., Any] | None = None,
    list_citations: Callable[..., Any] | None = None,
    verify_citations: Callable[..., Any] | None = None,
    add_citation_raw: Callable[..., Any] | None = None,
    save_citation: Callable[..., Any] | None = None,
    generate_annolid_tutorial: Callable[..., Any] | None = None,
    automation_schedule: Callable[..., Any] | None = None,
    cron: Callable[..., Any] | None = None,
    open_track_dialog: Callable[[], Any] | None = None,
    open_behavior_dialog: Callable[[], Any] | None = None,
    open_sim2real_studio: Callable[[], Any] | None = None,
    open_agent_capabilities: Callable[[], Any] | None = None,
    list_dir: Callable[..., Any] | None = None,
    read_file: Callable[..., Any] | None = None,
    exec_command: Callable[..., Any] | None = None,
    annolid_run: Callable[..., Any] | None = None,
    exec_start: Callable[..., Any] | None = None,
    exec_process: Callable[..., Any] | None = None,
    self_update: Callable[..., Any] | None = None,
    dream_memory: Callable[..., Any] | None = None,
    remember_slash: Callable[..., Any] | None = None,
    memory_slash: Callable[..., Any] | None = None,
    think_slash: Callable[..., Any] | None = None,
    swarm_slash: Callable[..., Any] | None = None,
    routine_slash: Callable[..., Any] | None = None,
    approve_slash: Callable[..., Any] | None = None,
    stats_slash: Callable[..., Any] | None = None,
    qc_slash: Callable[..., Any] | None = None,
    report_slash: Callable[..., Any] | None = None,
    doctor_slash: Callable[..., Any] | None = None,
    compact_slash: Callable[..., Any] | None = None,
    diff_slash: Callable[..., Any] | None = None,
    materialize_slash: Callable[..., Any] | None = None,
    merge_slash: Callable[..., Any] | None = None,
    snapshot_slash: Callable[..., Any] | None = None,
    split_slash: Callable[..., Any] | None = None,
) -> str | Dict[str, Any]:
    """Dispatch a parsed direct GUI command through the domain handler registry.

    Accepts either a :class:`DirectCommandHandlers` / mapping via ``handlers=``
    or legacy individual keyword handlers for backward compatibility.
    """
    if not command:
        return {"message": "", "payload": {}}
    name = str(command.get("name") or "")
    handler_fn = _COMMAND_DISPATCH.get(name)
    if handler_fn is None:
        return ""
    args = dict(command.get("args") or {})
    merged_handlers = _normalize_handler_mapping(
        handlers,
        {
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
            "remember_slash": remember_slash,
            "memory_slash": memory_slash,
            "think_slash": think_slash,
            "swarm_slash": swarm_slash,
            "routine_slash": routine_slash,
            "approve_slash": approve_slash,
            "stats_slash": stats_slash,
            "qc_slash": qc_slash,
            "report_slash": report_slash,
            "doctor_slash": doctor_slash,
            "compact_slash": compact_slash,
            "diff_slash": diff_slash,
            "materialize_slash": materialize_slash,
            "merge_slash": merge_slash,
            "snapshot_slash": snapshot_slash,
            "split_slash": split_slash,
        },
    )
    return await handler_fn(args, merged_handlers, _run_handler)


__all__ = [
    "DirectCommandHandlers",
    "DirectCommandResult",
    "dispatch_direct_gui_command",
    "execute_direct_gui_command",
]
