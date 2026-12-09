"""Realtime streaming and log inspection handlers for the direct GUI router."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict

from annolid.core.agent.gui_backend.tool_handlers_realtime import (
    _redact_camera_source_for_bot_display,
)

RunCallable = Callable[..., Awaitable[Any]]
HandlerMap = Dict[str, Callable[..., Any] | None]
CommandHandler = Callable[
    [Dict[str, Any], HandlerMap, RunCallable], Awaitable[str | Dict[str, Any]]
]


def _safe_source_for_display(source: str) -> str:
    return _redact_camera_source_for_bot_display(source)


async def _handle_start_realtime_stream(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    start_kwargs: Dict[str, Any] = {
        "camera_source": str(args.get("camera_source") or ""),
        "model_name": str(args.get("model_name") or ""),
        "target_behaviors": args.get("target_behaviors"),
        "confidence_threshold": args.get("confidence_threshold"),
        "viewer_type": str(args.get("viewer_type") or ""),
        "rtsp_transport": str(args.get("rtsp_transport") or ""),
        "classify_eye_blinks": bool(args.get("classify_eye_blinks", False)),
        "blink_ear_threshold": args.get("blink_ear_threshold"),
        "blink_min_consecutive_frames": args.get("blink_min_consecutive_frames"),
    }
    if "save_detection_segments" in args:
        start_kwargs["save_detection_segments"] = bool(
            args.get("save_detection_segments", False)
        )
    if args.get("detection_segment_targets") is not None:
        start_kwargs["detection_segment_targets"] = args.get(
            "detection_segment_targets"
        )
    payload = await run(handlers["start_realtime_stream"], **start_kwargs)
    if payload.get("ok"):
        model_name = str(payload.get("model_name") or "")
        return (
            f"Started realtime stream with model {model_name}."
            if model_name
            else "Started realtime stream."
        )
    return str(payload.get("error") or "Failed to start realtime stream.")


async def _handle_stop_realtime_stream(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    payload = await run(handlers["stop_realtime_stream"])
    if payload.get("ok"):
        return "Stopped realtime stream."
    return str(payload.get("error") or "Failed to stop realtime stream.")


async def _handle_get_realtime_status(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    payload = await run(handlers["get_realtime_status"])
    if payload.get("ok"):
        running = bool(payload.get("running", False))
        model_name = str(payload.get("model_name") or "").strip()
        camera_source = _safe_source_for_display(
            str(payload.get("camera_source") or "").strip()
        )
        viewer_type = str(payload.get("viewer_type") or "").strip()
        state = "running" if running else "stopped"
        parts = [f"Realtime status: {state}."]
        if model_name:
            parts.append(f"Model: {model_name}.")
        if camera_source:
            parts.append(f"Source: {camera_source}.")
        if viewer_type:
            parts.append(f"Viewer: {viewer_type}.")
        return " ".join(parts)
    return str(payload.get("error") or "Failed to get realtime status.")


async def _handle_list_realtime_models(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    payload = await run(handlers["list_realtime_models"])
    if payload.get("ok"):
        models = payload.get("models", [])
        if not isinstance(models, list) or not models:
            return "No realtime models found."
        lines = [f"Available realtime models ({len(models)}):"]
        for item in models:
            if not isinstance(item, dict):
                continue
            display_name = str(item.get("display_name") or "").strip()
            weight = str(item.get("weight_file") or "").strip()
            if display_name and weight:
                lines.append(f"- {display_name} ({weight})")
            elif display_name:
                lines.append(f"- {display_name}")
            elif weight:
                lines.append(f"- {weight}")
        return "\n".join(lines)
    return str(payload.get("error") or "Failed to list realtime models.")


async def _handle_list_realtime_logs(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    payload = await run(handlers["list_realtime_logs"])
    if payload.get("ok"):
        detections = str(payload.get("detections_log_path") or "").strip()
        bot_events = str(payload.get("bot_event_log_path") or "").strip()
        if not detections and not bot_events:
            return "No realtime log files are currently available."
        lines = ["Realtime log files:"]
        if detections:
            lines.append(f"- detections: {detections}")
        if bot_events:
            lines.append(f"- bot-events: {bot_events}")
        return "\n".join(lines)
    return str(payload.get("error") or "Failed to list realtime logs.")


async def _handle_check_stream_source(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> Dict[str, Any]:
    payload = await run(
        handlers["check_stream_source"],
        camera_source=str(args.get("camera_source") or ""),
        rtsp_transport=str(args.get("rtsp_transport") or "auto"),
        timeout_sec=float(args.get("timeout_sec") or 3.0),
        probe_frames=int(args.get("probe_frames") or 3),
        save_snapshot=bool(args.get("save_snapshot", False)),
        email_to=str(args.get("email_to") or ""),
        email_subject=str(args.get("email_subject") or ""),
        email_content=str(args.get("email_content") or ""),
    )
    if payload.get("ok"):
        source = _safe_source_for_display(
            str(payload.get("camera_source") or "").strip()
        )
        size = ""
        width = int(payload.get("frame_width") or 0)
        height = int(payload.get("frame_height") or 0)
        if width > 0 and height > 0:
            size = f" {width}x{height}"
        message = f"Stream probe succeeded for {source or 'source'}.{size}".strip()
        snapshot_path = str(payload.get("snapshot_path") or "").strip()
        if snapshot_path:
            message += f" Snapshot saved: {snapshot_path}"
        if payload.get("snapshot_opened_on_canvas"):
            message += " Snapshot opened on canvas."
        if str(payload.get("email_to") or "").strip():
            if payload.get("email_sent"):
                message += " Email sent successfully."
            else:
                email_result = str(payload.get("email_result") or "").strip()
                if email_result:
                    message += f" Email send failed: {email_result}"
                else:
                    message += " Email send failed."
        return {"message": message, "payload": payload}
    return {
        "message": str(payload.get("error") or "Stream probe failed."),
        "payload": payload,
    }


async def _handle_list_logs(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    payload = await run(handlers["list_logs"])
    if payload.get("ok"):
        rows = payload.get("logs", [])
        if not isinstance(rows, list) or not rows:
            return "No Annolid log targets found."
        lines = ["Annolid log targets:"]
        for item in rows:
            if not isinstance(item, dict):
                continue
            target = str(item.get("target") or "").strip()
            path = str(item.get("path") or "").strip()
            exists = bool(item.get("exists", False))
            suffix = "" if exists else " (missing)"
            if target and path:
                lines.append(f"- {target}: {path}{suffix}")
        return "\n".join(lines)
    return str(payload.get("error") or "Failed to list Annolid logs.")


async def _handle_open_log_folder(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_log_folder"], str(args.get("target") or ""))
    if payload.get("ok"):
        target = str(payload.get("target") or "").strip()
        path = str(payload.get("path") or "").strip()
        if target and path:
            return f"Opened log folder '{target}': {path}"
        if path:
            return f"Opened log folder: {path}"
        return "Opened log folder."
    return str(payload.get("error") or "Failed to open log folder.")


async def _handle_remove_log_folder(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["remove_log_folder"], str(args.get("target") or ""))
    if payload.get("ok"):
        target = str(payload.get("target") or "").strip()
        removed = bool(payload.get("removed"))
        if target:
            return (
                f"Removed log folder '{target}'."
                if removed
                else f"Log folder '{target}' was already absent."
            )
        return "Removed log folder." if removed else "Log folder was already absent."
    return str(payload.get("error") or "Failed to remove log folder.")


async def _handle_list_log_files(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["list_log_files"],
        target=str(args.get("target") or "logs"),
        pattern=str(args.get("pattern") or "*"),
        limit=int(args.get("limit") or 200),
        recursive=bool(args.get("recursive", True)),
        sort_by=str(args.get("sort_by") or "name"),
        descending=bool(args.get("descending", False)),
    )
    if payload.get("ok"):
        files = payload.get("files", [])
        count = int(payload.get("count") or len(files or []))
        target = str(payload.get("target") or "").strip()
        return f"Found {count} log file(s)" + (f" in '{target}'." if target else ".")
    return str(payload.get("error") or "Failed to list log files.")


async def _handle_read_log_file(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["read_log_file"],
        path=str(args.get("path") or ""),
        max_chars=int(args.get("max_chars") or 12000),
        tail_lines=int(args.get("tail_lines") or 200),
    )
    if payload.get("ok"):
        content = str(payload.get("content") or "").strip()
        if content:
            return content
        path = str(payload.get("path") or "").strip()
        return f"Log file is empty: {path}" if path else "Log file is empty."
    return str(payload.get("error") or "Failed to read log file.")


async def _handle_search_logs(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["search_logs"],
        query=str(args.get("query") or ""),
        target=str(args.get("target") or "logs"),
        pattern=str(args.get("pattern") or "*"),
        case_sensitive=bool(args.get("case_sensitive", False)),
        use_regex=bool(args.get("use_regex", False)),
        max_matches=int(args.get("max_matches") or 100),
        max_files=int(args.get("max_files") or 50),
    )
    if payload.get("ok"):
        match_count = int(payload.get("match_count") or 0)
        target = str(payload.get("target") or "").strip()
        return f"Found {match_count} matching line(s)" + (
            f" in '{target}' logs." if target else "."
        )
    return str(payload.get("error") or "Failed to search logs.")


REALTIME_LOGS_HANDLERS: Dict[str, CommandHandler] = {
    "start_realtime_stream": _handle_start_realtime_stream,
    "stop_realtime_stream": _handle_stop_realtime_stream,
    "get_realtime_status": _handle_get_realtime_status,
    "list_realtime_models": _handle_list_realtime_models,
    "list_realtime_logs": _handle_list_realtime_logs,
    "check_stream_source": _handle_check_stream_source,
    "list_logs": _handle_list_logs,
    "open_log_folder": _handle_open_log_folder,
    "remove_log_folder": _handle_remove_log_folder,
    "list_log_files": _handle_list_log_files,
    "read_log_file": _handle_read_log_file,
    "search_logs": _handle_search_logs,
}
