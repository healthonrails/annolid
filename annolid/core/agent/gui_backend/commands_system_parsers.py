"""Schedule, realtime stream, navigation, filesystem, shell, and VCS direct GUI command parsers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

from annolid.core.agent.gui_backend.commands_extractors import (
    _extract_email_address,
    _normalize_threejs_example_id,
    _parse_interval_seconds,
    _strip_trailing_punctuation,
    _strip_wrapping_quotes,
)

__all__ = [
    "_parse_fs_shell_update_vcs_command",
    "_parse_navigation_and_open_command",
    "_parse_realtime_stream_command",
    "_parse_schedule_dream_cron_command",
]


def _parse_schedule_dream_cron_command(
    text: str, lower: str
) -> Optional[Dict[str, Any]]:
    stop_stream_match = re.search(
        r"\b(?:stop|end|close)\b\s+(?:realtime|real[-\s]?time|stream)\b",
        lower,
    )
    if stop_stream_match:
        return {"name": "stop_realtime_stream", "args": {}}

    schedule_add_match = re.search(
        r"\b(?:schedule|add)\b[\s\S]*?\b("
        r"camera\s*check|periodic\s*report|email\s*summary"
        r")\b[\s\S]*?\bevery\s+(\d+(?:\.\d+)?)\s*"
        r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)?\b",
        lower,
        flags=re.IGNORECASE,
    )
    if schedule_add_match:
        task_type_text = str(schedule_add_match.group(1) or "").strip().lower()
        if "camera" in task_type_text:
            task_type = "camera_check"
        elif "periodic" in task_type_text:
            task_type = "periodic_report"
        else:
            task_type = "email_summary"
        every_seconds = _parse_interval_seconds(
            str(schedule_add_match.group(2) or "").strip(),
            str(schedule_add_match.group(3) or "").strip(),
        )
        camera_source = ""
        source_match = re.search(
            r"\b(?:rtsp|rtsps|rtp|udp|srt|tcp|https?|http)://[^\s\"'<>]+",
            text,
            flags=re.IGNORECASE,
        )
        if source_match:
            camera_source = _strip_trailing_punctuation(source_match.group(0))
        email_to = _extract_email_address(text)
        max_runs_match = re.search(
            r"\b(?:for|max)\s+(\d+)\s+(?:runs?|times?)\b",
            lower,
        )
        return {
            "name": "automation_schedule",
            "args": {
                "action": "add",
                "task_type": task_type,
                "name": task_type,
                "every_seconds": every_seconds,
                "camera_source": camera_source,
                "email_to": email_to,
                "run_immediately": bool(
                    re.search(r"\b(?:start now|run now|immediately)\b", lower)
                ),
                "max_runs": (
                    int(max_runs_match.group(1)) if max_runs_match is not None else None
                ),
            },
        }

    cron_check_match = re.search(
        r"\b(?:check|show|status)\b[\s\S]*\bcron\b[\s\S]*\bjob\b[\s#:=-]*([a-zA-Z0-9_-]{3,128})\b",
        text,
        flags=re.IGNORECASE,
    ) or re.search(
        r"\b(?:check|show|status)\b[\s\S]*\bscheduled\b[\s\S]*\bjob\b[\s#:=-]*([a-zA-Z0-9_-]{3,128})\b",
        text,
        flags=re.IGNORECASE,
    )
    if cron_check_match:
        return {
            "name": "cron",
            "args": {"action": "check", "job_id": cron_check_match.group(1).strip()},
        }

    dream_restore_match = re.search(
        r"\b(?:restore|rollback|revert)\b[\s\S]*\bdream\b[\s\S]*\b(?:run|id)?\s*([a-zA-Z0-9]{8,32})\b",
        text,
        flags=re.IGNORECASE,
    )
    if dream_restore_match:
        return {
            "name": "dream_memory",
            "args": {
                "action": "restore",
                "run_id": str(dream_restore_match.group(1) or "").strip(),
            },
        }

    dream_status_match = re.search(
        r"\b(?:dream|dreaming)\b[\s\S]*\b(?:status|state|health)\b|\b(?:status|state|health)\b[\s\S]*\b(?:dream|dreaming)\b",
        lower,
    )
    if dream_status_match:
        return {"name": "dream_memory", "args": {"action": "status"}}

    dream_help_match = re.search(
        r"\b(?:dream|dreaming)\b[\s\S]*\bhelp\b|\bhelp\b[\s\S]*\b(?:dream|dreaming)\b",
        lower,
    )
    if dream_help_match:
        return {"name": "dream_memory", "args": {"action": "help"}}

    dream_log_match = re.search(
        r"\b(?:show|check|inspect|view|list)\b[\s\S]*\b(?:dream|dreaming)\b[\s\S]*\b(?:log|run|history)\b(?:[\s#:=-]*([a-zA-Z0-9]{8,32}))?",
        text,
        flags=re.IGNORECASE,
    )
    if dream_log_match:
        return {
            "name": "dream_memory",
            "args": {
                "action": "log",
                "run_id": str(dream_log_match.group(1) or "").strip(),
            },
        }

    dream_run_match = re.search(
        r"\b(?:run|start|trigger)\b[\s\S]*\b(?:dream|dreaming)\b",
        lower,
    ) or re.search(
        r"\b(?:dream|dreaming)\b[\s\S]*\b(?:now|memory)\b",
        lower,
    )
    if dream_run_match:
        return {"name": "dream_memory", "args": {"action": "run"}}

    cron_list_match = re.search(
        r"\b(?:list|show)\b[\s\S]*\b(?:cron|scheduled)\b[\s\S]*\bjobs?\b",
        lower,
    )
    if cron_list_match and "automation" not in lower:
        return {"name": "cron", "args": {"action": "list"}}

    cron_status_match = re.search(
        r"\bcron\b[\s\S]*\bstatus\b|\bstatus\b[\s\S]*\bcron\b",
        lower,
    ) or re.search(
        r"\b(?:scheduler|schedule)\b[\s\S]*\bstatus\b",
        lower,
    )
    if cron_status_match and "automation" not in lower:
        return {"name": "cron", "args": {"action": "status"}}

    schedule_list_match = re.search(
        r"\b(?:list|show)\b[\s\S]*\b(?:automation|scheduled)\b[\s\S]*\b(?:tasks?|jobs?)\b",
        lower,
    )
    if schedule_list_match:
        return {"name": "automation_schedule", "args": {"action": "list"}}

    schedule_status_match = re.search(
        r"\b(?:automation|scheduler)\b[\s\S]*\bstatus\b",
        lower,
    )
    if schedule_status_match:
        return {"name": "automation_schedule", "args": {"action": "status"}}

    schedule_run_match = re.search(
        r"\b(?:run|trigger)\b[\s\S]*\b(?:automation\s+)?(?:task|job)\s+([a-zA-Z0-9_-]+)\b",
        text,
        flags=re.IGNORECASE,
    )
    if schedule_run_match:
        return {
            "name": "automation_schedule",
            "args": {"action": "run", "task_id": schedule_run_match.group(1).strip()},
        }

    schedule_remove_match = re.search(
        r"\b(?:remove|delete|cancel)\b[\s\S]*\b(?:automation\s+)?(?:task|job)\s+([a-zA-Z0-9_-]+)\b",
        text,
        flags=re.IGNORECASE,
    )
    if schedule_remove_match:
        return {
            "name": "automation_schedule",
            "args": {
                "action": "remove",
                "task_id": schedule_remove_match.group(1).strip(),
            },
        }

    return None


def _parse_realtime_stream_command(text: str, lower: str) -> Optional[Dict[str, Any]]:
    check_stream_health_match = re.search(
        r"\b(?:check|test|probe|verify|take|get|send|show)\b.*\b(?:camera|wireless\s+camera|stream(?:ing)?|rtsp|rtp|snapshot|photo|image|frame)\b",
        lower,
    )
    asks_for_email = bool(
        re.search(r"\b(?:email|e-mail|mail)\b", lower)
        and re.search(r"\b(?:send|forward|share)\b", lower)
    )
    parsed_email_to = _extract_email_address(text)
    is_detection_request = bool(
        "yolo11" in lower
        or "mediapipe" in lower
        or re.search(r"\b(?:detect|predict|track)\b", lower)
    )
    if (
        check_stream_health_match
        and (not asks_for_email or parsed_email_to)
        and not is_detection_request
    ):
        camera_source = ""
        stream_match = re.search(
            r"\b(?:rtsp|rtsps|rtp|udp|srt|tcp|https?|http)://[^\s\"'<>]+",
            text,
            flags=re.IGNORECASE,
        )
        if stream_match:
            camera_source = _strip_trailing_punctuation(stream_match.group(0))
        cam_match = re.search(r"\bcamera\s+(\d+)\b", lower)
        if cam_match:
            camera_source = cam_match.group(1)
        elif "webcam" in lower:
            camera_source = "0"
        rtsp_transport = "auto"
        if "rtsp" in lower or "rtsps" in lower:
            if re.search(
                r"\b(?:rtsp(?:\s+over)?\s+tcp|tcp\s+rtsp|using\s+tcp)\b", lower
            ):
                rtsp_transport = "tcp"
            elif re.search(
                r"\b(?:rtsp(?:\s+over)?\s+udp|udp\s+rtsp|using\s+udp)\b", lower
            ):
                rtsp_transport = "udp"
        save_snapshot = bool(
            re.search(
                r"\b(?:save|take|capture)\b.*\b(?:snapshot|photo|image|frame)\b", lower
            )
            or re.search(r"\bsnapshot\b", lower)
        )
        return {
            "name": "check_stream_source",
            "args": {
                "camera_source": camera_source,
                "rtsp_transport": rtsp_transport,
                "timeout_sec": 3.0,
                "probe_frames": 3,
                "save_snapshot": (True if parsed_email_to else save_snapshot),
                "email_to": parsed_email_to,
            },
        }

    if re.search(r"\b(?:realtime|real[-\s]?time)\s+(?:status|state)\b", lower):
        return {"name": "get_realtime_status", "args": {}}

    if re.search(
        r"\b(?:list|show|get)\b.*\b(?:realtime|real[-\s]?time)\b.*\bmodels?\b", lower
    ) or (
        re.search(r"\b(?:realtime|real[-\s]?time)\s+models?\b", lower)
        and not re.search(r"\b(?:start|open|run|launch|begin)\b", lower)
    ):
        return {"name": "list_realtime_models", "args": {}}

    if re.search(
        r"\b(?:list|show|get)\b.*\b(?:realtime|real[-\s]?time)\b.*\blogs?\b", lower
    ) or (
        re.search(r"\b(?:realtime|real[-\s]?time)\s+logs?\b", lower)
        and not re.search(r"\b(?:start|open|run|launch|begin)\b", lower)
    ):
        return {"name": "list_realtime_logs", "args": {}}

    if re.search(
        r"\b(?:realtime|real[-\s]?time|stream(?:ing)?|camera|webcam|device)\b", lower
    ):
        start_stream_hint = (
            re.search(r"\b(?:start|open|run|launch|begin|check|test|detect)\b", lower)
            or ("mediapipe" in lower)
            or ("yolo11" in lower)
        )
        if start_stream_hint:
            model_name = ""
            if "mediapipe face" in lower or "face landmark" in lower:
                model_name = "mediapipe_face"
            elif "mediapipe hands" in lower:
                model_name = "mediapipe_hands"
            elif "mediapipe pose" in lower:
                model_name = "mediapipe_pose"
            elif "yolo11x" in lower:
                model_name = "yolo11x"
            elif "yolo11n" in lower:
                model_name = "yolo11n"
            elif "yolo11" in lower:
                model_name = "yolo11n"
            camera_source = ""
            stream_match = re.search(
                r"\b(?:rtsp|rtsps|rtp|udp|srt|tcp)://[^\s\"'<>]+",
                text,
                flags=re.IGNORECASE,
            )
            if stream_match:
                camera_source = _strip_trailing_punctuation(stream_match.group(0))
            cam_match = re.search(
                r"\bcamera\s+(\d+)\b",
                lower,
            )
            if cam_match:
                camera_source = cam_match.group(1)
            elif "webcam" in lower:
                camera_source = "0"
            viewer_type = (
                "pyqt" if ("pyqt" in lower or "canvas" in lower) else "threejs"
            )
            rtsp_transport = "auto"
            if "rtsp" in lower or "rtsps" in lower:
                if re.search(
                    r"\b(?:rtsp(?:\s+over)?\s+tcp|tcp\s+rtsp|using\s+tcp)\b", lower
                ):
                    rtsp_transport = "tcp"
                elif re.search(
                    r"\b(?:rtsp(?:\s+over)?\s+udp|udp\s+rtsp|using\s+udp)\b", lower
                ):
                    rtsp_transport = "udp"
            classify_eye_blinks = bool(
                ("blink" in lower or "eye blink" in lower)
                and model_name == "mediapipe_face"
            )
            save_detection_segments = bool(
                re.search(
                    r"\b(?:save|record|capture|write)\b.*\b(?:segment|segments|clip|clips|mp4)\b",
                    lower,
                )
            )
            detection_segment_targets = []
            if re.search(r"\banimal|animals\b", lower):
                detection_segment_targets.append("animal")
            if re.search(r"\bcar|cars|vehicle|vehicles\b", lower):
                detection_segment_targets.append("car")
            if re.search(r"\bperson|people|human|humans|pedestrian\b", lower):
                detection_segment_targets.append("person")
            if save_detection_segments and not detection_segment_targets:
                detection_segment_targets = ["animal", "car", "person"]
            return {
                "name": "start_realtime_stream",
                "args": {
                    "camera_source": camera_source,
                    "model_name": model_name,
                    "viewer_type": viewer_type,
                    "rtsp_transport": rtsp_transport,
                    "classify_eye_blinks": classify_eye_blinks,
                    "save_detection_segments": save_detection_segments,
                    "detection_segment_targets": detection_segment_targets,
                },
            }

    return None


def _parse_navigation_and_open_command(
    text: str, lower: str
) -> Optional[Dict[str, Any]]:
    track_match = re.search(
        r"(?:track|predict)(?:\s+from\s+current)?\s+"
        r"(?:to|until)?\s*frame\s+(\d+)",
        lower,
    )
    if track_match:
        return {
            "name": "track_next_frames",
            "args": {"to_frame": int(track_match.group(1))},
        }

    frame_match = re.search(
        r"(?:go\s+to|jump\s+to|set)\s+frame\s+(\d+)",
        lower,
    )
    if frame_match:
        return {
            "name": "set_frame",
            "args": {"frame_index": int(frame_match.group(1))},
        }

    sim2real_studio_match = re.match(
        r"\s*(?:open|launch|show|start)\s+(?:the\s+)?(?:annolid\s+)?"
        r"(?:sim2real|sim[\s-]+to[\s-]+real)(?:\s+studio)?\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if sim2real_studio_match:
        return {"name": "open_sim2real_studio", "args": {}}

    threejs_example_match = re.match(
        r"\s*(?:open|load|show)\s+(?:the\s+)?(?:threejs|three\.js|3d)"
        r"(?:\s+viewer)?\s+(?:an?\s+)?(?:examples?)\b"
        r"(?:\s+(?:called|named))?(?:\s+(?P<example>[^\n]+?))?\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if threejs_example_match:
        example_raw = _strip_wrapping_quotes(
            _strip_trailing_punctuation(threejs_example_match.group("example") or "")
        )
        example_id = _normalize_threejs_example_id(example_raw) or "two_mice_html"
        return {
            "name": "open_threejs_example",
            "args": {"example_id": example_id},
        }

    open_threejs_match = re.match(
        r"\s*(?:open|load|show)\s+(?:the\s+)?(?:threejs|three\.js|3d)"
        r"(?:\s+viewer)?(?:\s+(?P<target>[^\n]+?))?\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if open_threejs_match and not re.search(
        r"\b(?:sim2real|sim[\s-]+to[\s-]+real|simulat\w*|synthetic|dataset|train\w*|pose|keypoint|body\s+parts?)\b",
        lower,
    ):
        target_raw = _strip_wrapping_quotes(
            _strip_trailing_punctuation(open_threejs_match.group("target") or "")
        )
        target_raw = re.sub(
            r"^(?:html?|url|file|page)\s+",
            "",
            target_raw,
            flags=re.IGNORECASE,
        ).strip()
        if not target_raw:
            return {
                "name": "open_threejs_example",
                "args": {"example_id": "two_mice_html"},
            }
        return {"name": "open_threejs", "args": {"path_or_url": target_raw}}

    browser_http_match = re.match(
        r"\s*(?:open|load|show)\s+(?:this\s+)?(?P<url>https?://[^\s<>\"]+)\s+"
        r"(?:in\s+(?:the\s+)?)?browser\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if browser_http_match:
        url_text = str(browser_http_match.group("url") or "").strip().rstrip(").,;!?")
        return {"name": "open_in_browser", "args": {"url": url_text}}

    browser_domain_match = re.match(
        r"\s*(?:open|load|show)\s+(?:this\s+)?"
        r"(?P<url>(?:www\.)?[a-z0-9][a-z0-9\-]{0,62}"
        r"(?:\.[a-z0-9][a-z0-9\-]{0,62})+(?::\d+)?(?:/[^\s<>\"]*)?)\s+"
        r"(?:in\s+(?:the\s+)?)?browser\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if browser_domain_match:
        url_text = str(browser_domain_match.group("url") or "").strip().rstrip(").,;!?")
        normalized = (
            url_text
            if url_text.lower().startswith(("http://", "https://"))
            else f"https://{url_text}"
        )
        return {"name": "open_in_browser", "args": {"url": normalized}}

    explicit_url_open = re.match(
        r"\s*(?:open|load|show)\s+(?:this\s+)?(?P<url>https?://[^\s<>\"]+)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    bare_url = re.match(
        r"\s*(?P<url>https?://[^\s<>\"]+)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    url_match = explicit_url_open or bare_url
    if url_match:
        url_text = str(url_match.group("url") or "").strip().rstrip(").,;!?")
        if re.search(r"\.pdf(?:\b|[?#])", url_text, flags=re.IGNORECASE):
            return {"name": "open_pdf", "args": {"path": url_text}}
        return {"name": "open_url", "args": {"url": url_text}}

    domain_pattern = (
        r"(?P<url>(?:www\.)?[a-z0-9][a-z0-9\-]{0,62}"
        r"(?:\.[a-z0-9][a-z0-9\-]{0,62})+(?::\d+)?(?:/[^\s<>\"]*)?)"
    )
    explicit_domain_open = re.match(
        r"\s*(?:open|load|show)\s+(?:this\s+)?" + domain_pattern + r"\s*$",
        text,
        flags=re.IGNORECASE,
    )
    bare_domain = re.match(
        r"\s*" + domain_pattern + r"\s*$",
        text,
        flags=re.IGNORECASE,
    )
    domain_match = explicit_domain_open or bare_domain
    if domain_match:
        url_text = str(domain_match.group("url") or "").strip().rstrip(").,;!?")
        local_candidate = Path(url_text).expanduser()
        if (
            url_text
            and not url_text.lower().startswith(("www.", "http://", "https://"))
            and local_candidate.exists()
            and local_candidate.is_file()
        ):
            return {
                "name": "open_url",
                "args": {"url": str(local_candidate.resolve())},
            }
        if re.search(
            r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv|pdf|png|jpe?g|gif|tiff?|bmp)\b",
            url_text,
            flags=re.IGNORECASE,
        ) and not url_text.lower().startswith(("www.", "http://", "https://")):
            pass
        else:
            normalized = (
                url_text
                if url_text.lower().startswith(("http://", "https://"))
                else f"https://{url_text}"
            )
            if re.search(r"\.pdf(?:\b|[?#])", normalized, flags=re.IGNORECASE):
                return {"name": "open_pdf", "args": {"path": normalized}}
            return {"name": "open_url", "args": {"url": normalized}}

    open_pdf_hint = bool(
        re.search(r"\b(?:open|load)\s+(?:a|the|this)?\s*pdf\b", lower)
        or "gui_open_pdf(" in lower
    )
    open_url_hint = re.search(
        r"\b(?:open|load|show)\s+(?:this\s+)?(?:url|link|website|web\s+page)\b",
        lower,
    )
    url_in_text = re.search(r"https?://[^\s<>\"]+", text, flags=re.IGNORECASE)
    domain_in_text = re.search(
        r"\b(?:www\.)?[a-z0-9][a-z0-9\-]{0,62}"
        r"(?:\.[a-z0-9][a-z0-9\-]{0,62})+(?::\d+)?(?:/[^\s<>\"]*)?",
        text,
        flags=re.IGNORECASE,
    )
    if open_url_hint and (url_in_text or domain_in_text):
        raw_url = url_in_text.group(0) if url_in_text else domain_in_text.group(0)
        url_text = str(raw_url or "").strip().rstrip(").,;!?")
        if not url_text.lower().startswith(("http://", "https://")):
            url_text = f"https://{url_text}"
        if re.search(r"\.pdf(?:\b|[?#])", url_text, flags=re.IGNORECASE):
            return {"name": "open_pdf", "args": {"path": url_text}}
        return {"name": "open_url", "args": {"url": url_text}}
    open_pdf_path_hint = re.match(
        r"\s*(?:open|load)\s+[^\n]+?\.pdf\b",
        text,
        flags=re.IGNORECASE,
    )
    if (
        open_pdf_hint
        or open_pdf_path_hint
        or re.fullmatch(
            r"(?:pdf\s+)?[^\n]+?\.pdf",
            text,
            flags=re.IGNORECASE,
        )
    ):
        return {"name": "open_pdf", "args": {"path": text}}

    open_video_hint = (
        "open video" in lower
        or "load video" in lower
        or "open this video" in lower
        or "open the video" in lower
        or "gui_open_video(" in lower
    )
    open_path_hint = re.match(
        r"\s*(?:open|load)\s+[^\n]+?\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
        text,
        flags=re.IGNORECASE,
    )
    if (
        open_video_hint
        or open_path_hint
        or re.fullmatch(
            r"(?:video\s+)?[^\n]+?\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)",
            text,
            flags=re.IGNORECASE,
        )
    ):
        return {"name": "open_video", "args": {"path": text}}

    open_local_html_hint = re.match(
        r"\s*(?:open|load|show)\s+[^\n]+?\.(?:html?|xhtml?)\b",
        text,
        flags=re.IGNORECASE,
    )
    if open_local_html_hint or re.fullmatch(
        r"[^\n]+?\.(?:html?|xhtml?)",
        text,
        flags=re.IGNORECASE,
    ):
        return {"name": "open_url", "args": {"url": text}}
    open_local_markdown_hint = re.match(
        r"\s*(?:open|load|show)\s+[^\n]+?\.(?:md|markdown|mdown|mkdn)\b",
        text,
        flags=re.IGNORECASE,
    )
    if open_local_markdown_hint:
        return {"name": "open_url", "args": {"url": text}}
    return None


def _parse_fs_shell_update_vcs_command(
    text: str, lower: str
) -> Optional[Dict[str, Any]]:
    list_dir_match = re.match(
        r"\s*(?:list\s+directory|ls|dir)\s+(?P<path>[^\n]+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if list_dir_match:
        return {
            "name": "list_dir",
            "args": {
                "path": _strip_wrapping_quotes(list_dir_match.group("path").strip())
            },
        }

    read_file_match = re.match(
        r"\s*(?:read\s+file|cat)\s+(?P<path>[^\n]+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if read_file_match:
        return {
            "name": "read_file",
            "args": {
                "path": _strip_wrapping_quotes(read_file_match.group("path").strip())
            },
        }

    exec_start_match = re.match(
        r"\s*(?:start|run|open|launch)\s+(?:a\s+)?(?:shell|bash|terminal)\s+"
        r"(?:session\s+)?(?:for\s+)?(?P<cmd>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    ) or re.match(
        r"\s*(?:run|start)\s+(?:in\s+)?background\s*[: ]\s*(?P<cmd>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if exec_start_match:
        return {
            "name": "exec_start",
            "args": {
                "command": exec_start_match.group("cmd").strip(),
                "background": True,
            },
        }

    if re.search(r"\b(?:list|show)\b[\s\S]*\bsessions\b", lower) or re.search(
        r"\bsessions\b\s+(?:list|show)\b", lower
    ):
        return {"name": "exec_process", "args": {"action": "list"}}

    sid_match = re.search(r"\b(sh_[a-z0-9]{6,64})\b", lower, flags=re.IGNORECASE)
    session_id = sid_match.group(1) if sid_match else ""
    if session_id and re.search(r"\b(?:poll|check|status)\b[\s\S]*\bsession\b", lower):
        return {
            "name": "exec_process",
            "args": {"action": "poll", "session_id": session_id, "wait_ms": 1500},
        }
    if (
        session_id
        and "session" in lower
        and re.search(r"\b(?:log|logs|tail|output)\b", lower)
    ):
        tail_match = re.search(r"\b(?:last|tail)\s+(\d+)\s+lines?\b", lower)
        return {
            "name": "exec_process",
            "args": {
                "action": "log",
                "session_id": session_id,
                "tail_lines": int(tail_match.group(1)) if tail_match else 200,
            },
        }
    if session_id and re.search(
        r"\b(?:kill|stop|terminate|cancel)\b[\s\S]*\bsession\b", lower
    ):
        return {
            "name": "exec_process",
            "args": {"action": "kill", "session_id": session_id},
        }

    write_match = re.match(
        r"\s*(?:write|send|type|submit)\s+(?:to\s+)?session\s+"
        r"(?P<sid>sh_[a-z0-9]{6,64})\s*(?::|\s)\s*(?P<txt>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if write_match:
        action = (
            "submit"
            if re.match(r"^\s*submit\b", text, flags=re.IGNORECASE)
            else "write"
        )
        return {
            "name": "exec_process",
            "args": {
                "action": action,
                "session_id": write_match.group("sid").strip(),
                "text": write_match.group("txt").strip(),
                "submit": action == "submit",
            },
        }

    exec_match = re.match(
        r"\s*(?:(?:run\s+command|exec)\s+|!\s*)(?P<cmd>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if exec_match:
        return {
            "name": "exec_command",
            "args": {"command": exec_match.group("cmd").strip()},
        }

    annolid_update_match = re.search(
        r"\bannolid(?:-bot)?\b[\s\S]*\b(?:self[-\s]?update|upgrade|update)\b",
        lower,
    ) or re.search(
        r"\b(?:self[-\s]?update|upgrade|update)\b[\s\S]*\bannolid(?:-bot)?\b",
        lower,
    )
    explicit_annolid_run = re.match(
        r"\s*(?:/)?(?:run\s+)?annolid(?:-run|\s+run)\s+",
        text,
        flags=re.IGNORECASE,
    )
    if annolid_update_match and not explicit_annolid_run:
        channel = "stable"
        channel_arg_match = re.search(
            r"--channel\s+(stable|beta|dev)\b",
            lower,
        )
        channel_text_match = re.search(
            r"\b(?:channel\s+(stable|beta|dev)|(stable|beta|dev)\s+channel)\b",
            lower,
        )
        if channel_arg_match:
            channel = str(channel_arg_match.group(1) or "stable").strip().lower()
        elif channel_text_match:
            channel = (
                str(
                    channel_text_match.group(1)
                    or channel_text_match.group(2)
                    or "stable"
                )
                .strip()
                .lower()
            )
        if channel not in {"stable", "beta", "dev"}:
            channel = "stable"

        execute_update = bool(
            re.search(
                r"\b(?:update\s+now|run\s+update|apply\s+update|execute\s+update)\b",
                lower,
            )
            or re.search(r"\bgit\s+pull\b", lower)
            or re.search(r"\bpip\s+install\s+-e\b", lower)
            or re.search(r"\bupgrade\b", lower)
            or "--execute" in lower
        )
        run_post_check = not bool(
            re.search(
                r"\b(?:skip|without|no)\s+(?:post[-\s]?)?check(?:s)?\b",
                lower,
            )
            or "--skip-post-check" in lower
        )
        require_signature = bool(
            re.search(r"\b(?:signed|signature)\b", lower)
            or "--require-signature" in lower
        )
        return {
            "name": "self_update",
            "args": {
                "channel": channel,
                "execute": execute_update,
                "run_post_check": run_post_check,
                "require_signature": require_signature,
                "operator_consent": "approved_by_user" if execute_update else "",
            },
        }

    annolid_run_match = re.match(
        r"\s*(?:/)?(?:run\s+)?annolid(?:-run|\s+run)\s+(?P<cmd>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if annolid_run_match:
        return {
            "name": "annolid_run",
            "args": {
                "command": annolid_run_match.group("cmd").strip(),
                "allow_mutation": False,
            },
        }

    annolid_help_match = re.match(
        r"\s*(?:/)?help\s+(?:for\s+)?annolid(?:-run|\s+run)(?:\s+(?P<cmd>.+?))?\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if annolid_help_match:
        topic = str(annolid_help_match.group("cmd") or "").strip()
        return {
            "name": "annolid_run",
            "args": {
                "command": f"help {topic}".strip(),
                "allow_mutation": False,
            },
        }

    # Git/GitHub quick-action aliases: map natural language into dedicated
    # VCS tools first (avoid relying on generic shell-exec availability).
    if re.search(r"\bgit\s+status\b", lower) or re.search(
        r"\bcheck\b[\s\S]*\bgit\b[\s\S]*\bchanges?\b", lower
    ):
        return {"name": "git_status", "args": {"short": True}}
    if re.search(
        r"\b(?:check|show|list)\b[\s\S]*\bunstaged\b[\s\S]*\bchanges?\b", lower
    ):
        return {"name": "git_diff", "args": {"cached": False}}
    if re.search(r"\bstaged\b[\s\S]*\bchanges?\b", lower) or re.search(
        r"\bgit\s+diff\s+--cached\b", lower
    ):
        return {"name": "git_diff", "args": {"cached": True}}
    if re.search(r"\bgit\s+diff\b", lower):
        return {"name": "git_diff", "args": {}}
    if re.search(r"\bgit\s+log\b", lower) or re.search(
        r"\brecent\b[\s\S]*\bcommits?\b", lower
    ):
        return {"name": "git_log", "args": {"max_count": 20, "oneline": True}}
    if re.search(r"\bgh\s+pr\s+status\b", lower) or re.search(
        r"\bgithub\b[\s\S]*\bpr\b[\s\S]*\bstatus\b", lower
    ):
        return {"name": "github_pr_status", "args": {}}
    if re.search(r"\bgh\s+pr\s+checks\b", lower) or re.search(
        r"\bgithub\b[\s\S]*\bpr\b[\s\S]*\bchecks?\b", lower
    ):
        return {"name": "github_pr_checks", "args": {}}

    return None
