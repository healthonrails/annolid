from __future__ import annotations

import re
from typing import Any, Dict, Optional

from annolid.core.agent.gui_backend.command_registry import (
    parse_direct_slash_command,
)
from annolid.core.agent.gui_backend.commands_extractors import (
    _ACTIVE_FILE_HINTS as _ACTIVE_FILE_HINTS,
    _THREEJS_EXAMPLE_ALIASES as _THREEJS_EXAMPLE_ALIASES,
    _extract_behavior_context_args,
    _extract_behavior_labels_clause,
    _extract_bibtex_payload,
    _extract_frame_range,
    _extract_frames_per_grid,
    _extract_image_path_candidate,
    _extract_sample_frame_count,
    _extract_segment_seconds,
    _extract_time_range_seconds,
    _extract_tutorial_level,
    _looks_like_path,
    _mentions_defined_behavior_list,
    _split_behavior_labels,
    _strip_behavior_labels_clause,
    _strip_trailing_punctuation,
    _strip_wrapping_quotes,
    _trim_video_path_to_extension,
)
from annolid.core.agent.gui_backend.commands_system_parsers import (
    _parse_fs_shell_update_vcs_command,
    _parse_navigation_and_open_command,
    _parse_realtime_stream_command,
    _parse_schedule_dream_cron_command,
)
from annolid.core.agent.web_intents import LIVE_WEB_INTENT_HINTS

_DIRECT_GUI_REFUSAL_HINTS = (
    "cannot directly access",
    "can't directly access",
    "cannot access your local file system",
    "can't access your local file system",
    "i cannot open applications",
    "i can't open applications",
    "don't have access to shell execution tools",
    "do not have access to shell execution tools",
    "don't have access to git commands",
    "do not have access to git commands",
    "no git tools are currently available",
    "don't have file rename capabilities available",
    "do not have file rename capabilities available",
    "don't have file operation capabilities available",
    "do not have file operation capabilities available",
    "don't have shell capabilities available",
    "do not have shell capabilities available",
)


def _parse_image_model_tutorial_rename_command(
    text: str, lower: str
) -> Optional[Dict[str, Any]]:
    image_path = _extract_image_path_candidate(text)
    if image_path and re.search(
        r"\b(?:describe|caption|explain|analy[sz]e|inspect|find|look\s+at)\b",
        lower,
    ):
        prompt_without_path = text.replace(image_path, " ").strip()
        prompt_without_path = re.sub(
            r"\s+", " ", prompt_without_path, flags=re.MULTILINE
        ).strip()
        return {
            "name": "describe_image",
            "args": {
                "path": image_path,
                "prompt": prompt_without_path or "Describe this image.",
            },
        }

    model_match = re.search(
        r"(?:set|switch)\s+(?:chat\s+)?model\s+"
        r"([a-z0-9][a-z0-9_-]{1,31})\s*[:/]\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if model_match:
        return {
            "name": "set_chat_model",
            "args": {
                "provider": model_match.group(1).strip().lower(),
                "model": model_match.group(2).strip().strip("."),
            },
        }

    tutorial_match = re.search(
        r"\b(?:create|generate|make|write|build)\b[\s\S]*?\b(?:on[-\s]?demand\s+)?"
        r"(?:tutorial|guide|walkthrough|how[-\s]?to)\b(?:\s+(?:for|on|about))?\s*(?P<topic>.+)?$",
        text,
        flags=re.IGNORECASE,
    )
    annolid_howto_match = re.search(
        r"\bhow\s+(?:do|can)\s+(?:i|we)\s+use\s+annolid\b(?:\s+(?:for|to))?\s*(?P<topic>.+)?$",
        text,
        flags=re.IGNORECASE,
    )
    tutorial_source = tutorial_match or annolid_howto_match
    if tutorial_source:
        raw_topic = str((tutorial_source.groupdict().get("topic") or "")).strip(" .")
        topic = _strip_wrapping_quotes(_strip_trailing_punctuation(raw_topic))
        if not topic:
            topic = "getting started"
        return {
            "name": "generate_annolid_tutorial",
            "args": {
                "topic": topic,
                "level": _extract_tutorial_level(text),
                "save_to_file": bool(
                    re.search(r"\b(?:save|export|write)\b", lower)
                    and re.search(r"\b(?:file|markdown|md)\b", lower)
                ),
                "include_code_refs": bool(
                    re.search(r"\b(?:code|api|implementation|source)\b", lower)
                ),
            },
        }

    rename_with_title_match = re.match(
        r"\s*rename\s+(?P<src>.+?)\s+with\s+title\s+(?P<dst>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    rename_to_match = re.match(
        r"\s*rename\s+(?P<src>.+?)\s+(?:to|as|->)\s+(?P<dst>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    move_to_match = re.match(
        r"\s*move\s+(?P<src>.+?)\s+(?:to|as|->)\s+(?P<dst>.+?)\s*$",
        text,
        flags=re.IGNORECASE,
    )
    rename_match = rename_with_title_match or rename_to_match or move_to_match
    if rename_match:
        src_raw = _strip_wrapping_quotes(
            _strip_trailing_punctuation(rename_match.group("src") or "")
        )
        dst_raw = _strip_wrapping_quotes(
            _strip_trailing_punctuation(rename_match.group("dst") or "")
        )
        if src_raw.lower().startswith("file "):
            src_raw = src_raw[5:].strip()
        if src_raw.lower().startswith("pdf "):
            src_raw = src_raw[4:].strip()

        if not dst_raw:
            return {}

        src_lower = src_raw.lower()
        use_active = src_lower in _ACTIVE_FILE_HINTS or src_lower.startswith("this ")
        source_path = "" if use_active else src_raw
        args: Dict[str, Any] = {
            "source_path": source_path,
            "use_active_file": bool(use_active),
            "overwrite": ("overwrite" in lower or "replace" in lower),
        }
        if _looks_like_path(dst_raw):
            args["new_path"] = dst_raw
            args["new_name"] = ""
        else:
            args["new_name"] = dst_raw
            args["new_path"] = ""
        return {"name": "rename_file", "args": args}

    return None


def _parse_citation_command(text: str, lower: str) -> Optional[Dict[str, Any]]:
    add_bibtex_match = re.search(
        r"\b(?:add|save|store|insert|append|import)\b[\s\S]*@[a-zA-Z][a-zA-Z0-9_-]*\s*[\{\(]",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if add_bibtex_match:
        bib_file_match = re.search(
            r"\b(?:to|into|in)\s+([^\n]+?\.bib)\b",
            text,
            flags=re.IGNORECASE,
        )
        return {
            "name": "add_citation_raw",
            "args": {
                "bibtex": _extract_bibtex_payload(text),
                "bib_file": (
                    _strip_wrapping_quotes(bib_file_match.group(1).strip())
                    if bib_file_match
                    else ""
                ),
            },
        }

    list_citation_match = re.search(
        r"\b(?:list|show|display)\b.*\b(?:citations?|bib(?:tex)?\s+entries?)\b",
        lower,
    )
    if list_citation_match:
        bib_file_match = re.search(
            r"\bfrom\s+([^\n]+?\.bib)\b",
            text,
            flags=re.IGNORECASE,
        )
        query_match = re.search(
            r"\b(?:for|matching|about)\s+([^\n]+)$",
            text,
            flags=re.IGNORECASE,
        )
        return {
            "name": "list_citations",
            "args": {
                "bib_file": (
                    _strip_wrapping_quotes(bib_file_match.group(1).strip())
                    if bib_file_match
                    else ""
                ),
                "query": (
                    _strip_wrapping_quotes(query_match.group(1).strip())
                    if query_match
                    else ""
                ),
            },
        }

    verify_citation_match = re.search(
        r"\b(?:verify|validate|check)\b.*\b(?:citations?|bib(?:tex)?\s+entries?)\b",
        lower,
    )
    if verify_citation_match:
        bib_file_match = re.search(
            r"\bfrom\s+([^\n]+?\.bib)\b",
            text,
            flags=re.IGNORECASE,
        )
        limit_match = re.search(
            r"\b(?:limit|top|first)\s+(\d{1,4})\b",
            text,
            flags=re.IGNORECASE,
        )
        return {
            "name": "verify_citations",
            "args": {
                "bib_file": (
                    _strip_wrapping_quotes(bib_file_match.group(1).strip())
                    if bib_file_match
                    else ""
                ),
                "limit": int(limit_match.group(1)) if limit_match else 200,
            },
        }

    save_citation_match = re.search(
        r"\b(?:save|add|store|export)\b.*\b(?:citation|cite|bib(?:tex)?\b)\b",
        lower,
    )
    if save_citation_match:
        key_match = re.search(
            r"\b(?:as|key)\s+([a-z0-9][a-z0-9:_\-./]{1,127})\b",
            text,
            flags=re.IGNORECASE,
        )
        bib_file_match = re.search(
            r"\bto\s+([^\n]+?\.bib)\b",
            text,
            flags=re.IGNORECASE,
        )
        source = "auto"
        if re.search(r"\b(?:from|in)\s+(?:the\s+)?pdf\b", lower):
            source = "pdf"
        elif re.search(r"\b(?:from|in)\s+(?:the\s+)?web\b", lower) or re.search(
            r"\b(?:from|in)\s+(?:the\s+)?browser\b", lower
        ):
            source = "web"
        return {
            "name": "save_citation",
            "args": {
                "key": (key_match.group(1).strip() if key_match else ""),
                "bib_file": (
                    _strip_wrapping_quotes(bib_file_match.group(1).strip())
                    if bib_file_match
                    else ""
                ),
                "source": source,
                "validate_before_save": not bool(
                    re.search(
                        r"\b(?:without|skip|no)\s+(?:online\s+)?validation\b",
                        lower,
                    )
                ),
                "strict_validation": bool(
                    re.search(r"\bstrict(?:\s+validation)?\b", lower)
                ),
                "verify_after_save": bool(
                    re.search(r"\bverify(?:\s+after\s+save)?\b", lower)
                    or re.search(r"\bverification\b", lower)
                    or re.search(r"\bintegrity\s+report\b", lower)
                ),
            },
        }

    return None


def _parse_video_behavior_command(text: str, lower: str) -> Optional[Dict[str, Any]]:
    workflow_match = re.search(
        r"\b(segment|track)\b\s+(?P<prompt>.+?)\s+(?:in|on)\s+(?P<path>.+)",
        text,
        flags=re.IGNORECASE,
    )
    if workflow_match:
        mode = workflow_match.group(1).strip().lower()
        text_prompt = workflow_match.group("prompt").strip().strip("\"'")
        path_text = workflow_match.group("path").strip()
        if path_text.lower().startswith("video "):
            path_text = path_text[6:].strip()
        has_video_hint = bool(
            re.search(
                r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
                path_text,
                flags=re.IGNORECASE,
            )
            or "video" in path_text.lower()
        )
        if text_prompt and path_text and has_video_hint:
            to_frame_match = re.search(
                r"\bto\s+frame\s+(\d+)\b",
                text,
                flags=re.IGNORECASE,
            )
            return {
                "name": "segment_track_video",
                "args": {
                    "path": path_text,
                    "text_prompt": text_prompt,
                    "mode": "track" if mode == "track" else "segment",
                    "use_countgd": "countgd" in lower,
                    "to_frame": (
                        int(to_frame_match.group(1))
                        if to_frame_match is not None
                        else None
                    ),
                },
            }

    segment_label_match = re.search(
        r"\b(?:segment|track)\b\s+(?P<path>.+?)\s+\bwith\s+labels?\b\s+(?P<labels>.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if segment_label_match:
        path_text = segment_label_match.group("path").strip()
        labels_text = segment_label_match.group("labels").strip()
        if path_text.lower().startswith("video "):
            path_text = path_text[6:].strip()
        if re.search(
            r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
            path_text,
            flags=re.IGNORECASE,
        ):
            labels = _split_behavior_labels(labels_text)
            segment_seconds = _extract_segment_seconds(text)
            frames_per_grid = _extract_frames_per_grid(text)
            return {
                "name": "label_behavior_segments",
                "args": {
                    "path": path_text,
                    "behavior_labels": labels,
                    "use_defined_behavior_list": _mentions_defined_behavior_list(text),
                    "segment_mode": "uniform",
                    "segment_seconds": segment_seconds,
                    "sample_frames_per_segment": frames_per_grid,
                    "overwrite_existing": False,
                    **_extract_behavior_context_args(text),
                },
            }

    label_match = re.search(
        r"\blabel(?:\s+(?P<subject_hint>[A-Za-z][A-Za-z0-9_-]{1,32}))?"
        r"\s+behaviors?\b.*?\b(?:in|for)\b\s+(?P<path>.+)",
        text,
        flags=re.IGNORECASE,
    )
    if label_match:
        path_text = label_match.group("path").strip()
        labels: list[str] = []
        with_labels_match = re.search(
            r"^(?P<path>.+?)\s+\bwith\s+labels?\b\s+(?P<labels>.+)$",
            path_text,
            flags=re.IGNORECASE,
        )
        if with_labels_match:
            path_text = with_labels_match.group("path").strip()
            labels_text = with_labels_match.group("labels").strip()
            labels = _split_behavior_labels(labels_text)
        if not labels:
            labels = _extract_behavior_labels_clause(
                path_text
            ) or _extract_behavior_labels_clause(text)
        path_text = _strip_behavior_labels_clause(path_text)
        path_text = _trim_video_path_to_extension(path_text)
        if path_text.lower().startswith("video "):
            path_text = path_text[6:].strip()
        if re.search(
            r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
            path_text,
            flags=re.IGNORECASE,
        ):
            mode = "timeline" if "timeline" in lower else "uniform"
            overwrite = "overwrite" in lower or "replace" in lower
            segment_seconds = _extract_segment_seconds(text)
            frames_per_grid = _extract_frames_per_grid(text)
            return {
                "name": "label_behavior_segments",
                "args": {
                    "path": path_text,
                    "behavior_labels": labels if labels else None,
                    "use_defined_behavior_list": _mentions_defined_behavior_list(text),
                    "segment_mode": mode,
                    "segment_seconds": segment_seconds,
                    "sample_frames_per_segment": frames_per_grid,
                    "overwrite_existing": overwrite,
                    **_extract_behavior_context_args(text),
                },
            }

    describe_behavior_match = re.search(
        r"\bdescribe\b(?:\s+(?P<subject_hint>[A-Za-z][A-Za-z0-9_-]{1,32}))?"
        r"\s+(?:behavior|behaviour)s?(?:\s+timeline)?\b(?:\s+(?:in|for|of|on)\s+(?P<path>.+))?",
        text,
        flags=re.IGNORECASE,
    )
    if describe_behavior_match:
        raw_path = str(describe_behavior_match.group("path") or "").strip()
        path_text = _trim_video_path_to_extension(raw_path) if raw_path else ""
        if path_text.lower().startswith("video "):
            path_text = path_text[6:].strip()
        has_video_ext = bool(
            path_text
            and re.search(
                r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv|webm)\b",
                path_text,
                flags=re.IGNORECASE,
            )
        )
        mentions_current_video = bool(
            re.search(r"\b(?:current|active|this|loaded)\s+video\b", lower)
        )
        if has_video_ext or mentions_current_video:
            step_seconds_raw = _extract_segment_seconds(text)
            every_match = re.search(
                r"\bevery\s+(?P<step>\d+)\s*(?:s|sec|secs|second|seconds)\b",
                text,
                flags=re.IGNORECASE,
            )
            step_seconds = (
                max(1, int(every_match.group("step")))
                if every_match is not None
                else (
                    max(1, int(round(step_seconds_raw)))
                    if step_seconds_raw is not None and "timeline" in lower
                    else 1
                )
            )
            is_timeline = bool("timeline" in lower or every_match is not None)
            start_sec, end_sec = _extract_time_range_seconds(text)
            start_frame, end_frame = _extract_frame_range(text)
            sample_count = _extract_sample_frame_count(text)
            context_args = _extract_behavior_context_args(text)
            subject_hint = str(
                describe_behavior_match.group("subject_hint") or ""
            ).strip()
            if (
                subject_hint
                and subject_hint.lower()
                not in {"the", "a", "an", "this", "animal", "video"}
                and not context_args.get("subject_term")
            ):
                context_args["subject_term"] = subject_hint.lower()
            return {
                "name": "describe_video_behavior",
                "args": {
                    "path": path_text if has_video_ext else "",
                    "mode": "timeline" if is_timeline else "summary",
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "sample_count": sample_count or 5,
                    "step_seconds": step_seconds,
                    "overwrite_existing": bool(
                        "overwrite" in lower
                        or "regenerate" in lower
                        or "replace" in lower
                    ),
                    **context_args,
                },
            }

    process_match = re.search(
        r"\b(?:process|analy[sz]e|run)\b.*?\bvideo\b.*?\bbehaviors?\b.*?\b(?:in|for|on)\b\s+(?P<path>.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if process_match:
        path_text = _trim_video_path_to_extension(process_match.group("path").strip())
        if path_text.lower().startswith("video "):
            path_text = path_text[6:].strip()
        if re.search(
            r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
            path_text,
            flags=re.IGNORECASE,
        ):
            labels = _extract_behavior_labels_clause(text)
            segment_seconds = _extract_segment_seconds(text)
            frames_per_grid = _extract_frames_per_grid(text)
            mode = "timeline" if "timeline" in lower else "uniform"
            return {
                "name": "process_video_behaviors",
                "args": {
                    "path": path_text,
                    "text_prompt": "animal",
                    "behavior_labels": labels if labels else None,
                    "use_defined_behavior_list": _mentions_defined_behavior_list(text),
                    "segment_mode": mode,
                    "segment_seconds": segment_seconds,
                    "sample_frames_per_segment": frames_per_grid,
                    "run_tracking": True,
                    "run_behavior_labeling": True,
                    "overwrite_existing": ("overwrite" in lower or "replace" in lower),
                    **_extract_behavior_context_args(text),
                },
            }

    behavior_catalog_list_match = re.search(
        r"\b(?:list|show|display)\b\s+(?:the\s+)?(?:behavior|behaviour)s?\b"
        r"|\b(?:behavior|behaviour)s?\s+list\b",
        lower,
    )
    if behavior_catalog_list_match:
        return {"name": "behavior_catalog", "args": {"action": "list"}}

    behavior_catalog_save_match = re.search(
        r"\b(?:save|persist|store)\b\s+(?:the\s+)?(?:behavior|behaviour)\s+"
        r"(?:catalog|list|schema)\b",
        lower,
    )
    if behavior_catalog_save_match:
        return {"name": "behavior_catalog", "args": {"action": "save"}}

    behavior_catalog_delete_match = re.search(
        r"\b(?:delete|remove)\b\s+(?:the\s+)?(?:behavior|behaviour)\s+"
        r"(?P<code>[a-z0-9][a-z0-9._-]*)",
        lower,
    )
    if behavior_catalog_delete_match:
        return {
            "name": "behavior_catalog",
            "args": {
                "action": "delete",
                "code": behavior_catalog_delete_match.group("code").strip(),
            },
        }

    behavior_catalog_update_match = re.search(
        r"\bupdate\b\s+(?:the\s+)?(?:behavior|behaviour)\s+"
        r"(?P<code>[a-z0-9][a-z0-9._-]*)",
        lower,
    )
    if behavior_catalog_update_match:
        return {
            "name": "behavior_catalog",
            "args": {
                "action": "update",
                "code": behavior_catalog_update_match.group("code").strip(),
            },
        }

    behavior_catalog_create_match = re.search(
        r"\b(?:create|add|new)\b\s+(?:a\s+)?(?:behavior|behaviour)\s+"
        r"(?P<code>[a-z0-9][a-z0-9._-]*)",
        lower,
    )
    if behavior_catalog_create_match:
        return {
            "name": "behavior_catalog",
            "args": {
                "action": "create",
                "code": behavior_catalog_create_match.group("code").strip(),
            },
        }

    return None


def _parse_pdf_and_clawhub_command(text: str, lower: str) -> Optional[Dict[str, Any]]:
    _ = text
    list_pdfs_match = re.search(
        r"\b(?:list|show|find|search)\b\s+(?:all\s+)?(?:the\s+)?(?:local\s+)?pdfs?\b",
        lower,
    )
    if list_pdfs_match:
        query_match = re.search(
            r"\b(?:by|for|containing|named)\s+(?P<query>.+)$",
            lower,
        )
        return {
            "name": "list_pdfs",
            "args": {
                "query": query_match.group("query").strip() if query_match else None
            },
        }

    summarize_pdf_match = re.search(
        r"^\s*(?:please\s+)?"
        r"(?:summarize|summarise|summarization|summarisation|summarzie|summary|tldr|tl;dr|overview|explain|review|critique|analyze|analyse)\b"
        r"[\s\S]*\b(?:paper|pdf|document)\b",
        lower,
    )
    if summarize_pdf_match:
        # Keep this direct command narrowly scoped; source-page extraction/explanation
        # prompts are handled better by the normal tool loop + PDF fallback path.
        if "source:" in lower:
            return {}
        return {"name": "pdf_summarize", "args": {}}

    clawhub_install_match = re.search(
        r"\b(?:install|add)\s+(?:the\s+)?(?:skill\s+)?(?P<slug>[a-z0-9][a-z0-9._-]{0,127})\s+"
        r"(?:from\s+)?clawhub\b",
        lower,
    )
    if clawhub_install_match:
        return {
            "name": "clawhub_install_skill",
            "args": {"slug": clawhub_install_match.group("slug").strip()},
        }

    clawhub_search_match = re.search(
        r"\b(?:search|find|discover)\b.*\bskills?\b.*\b(?:on|in|from)\s+clawhub\b",
        lower,
    ) or re.search(
        r"\b(?:search|find|discover)\s+clawhub\s+(?:skills?\s+)?(?:for\s+)?(?P<q>.+)$",
        lower,
    )
    if clawhub_search_match:
        query = ""
        if clawhub_search_match.groupdict().get("q"):
            query = str(clawhub_search_match.group("q") or "").strip(" .")
        else:
            query_match = re.search(
                r"\b(?:for|about)\s+(?P<query>.+?)\s+(?:on|in|from)\s+clawhub\b",
                lower,
            )
            if query_match:
                query = str(query_match.group("query") or "").strip(" .")
            else:
                trailing_query_match = re.search(
                    r"\b(?:on|in|from)\s+clawhub\b\s+(?:for|about)\s+(?P<query>.+)$",
                    lower,
                )
                if trailing_query_match:
                    query = str(trailing_query_match.group("query") or "").strip(" .")
        if not query:
            query = "annolid"
        return {
            "name": "clawhub_search_skills",
            "args": {"query": query, "limit": 5},
        }

    return None


_DIRECT_GUI_COMMAND_PARSERS = (
    _parse_image_model_tutorial_rename_command,
    _parse_citation_command,
    _parse_video_behavior_command,
    _parse_pdf_and_clawhub_command,
    _parse_schedule_dream_cron_command,
    _parse_realtime_stream_command,
    _parse_navigation_and_open_command,
    _parse_fs_shell_update_vcs_command,
)


def parse_direct_gui_command(prompt: str) -> Dict[str, Any]:
    text = str(prompt or "").strip()
    if not text:
        return {}
    slash_command = parse_direct_slash_command(text)
    if slash_command:
        return slash_command
    lower = text.lower()
    for parser in _DIRECT_GUI_COMMAND_PARSERS:
        parsed = parser(text, lower)
        if parsed is not None:
            return parsed
    return {}


def looks_like_local_access_refusal(text: str) -> bool:
    value = str(text or "").lower()
    if not value:
        return False
    return any(hint in value for hint in _DIRECT_GUI_REFUSAL_HINTS)


def prompt_may_need_tools(prompt: str) -> bool:
    text = str(prompt or "").lower()
    if not text:
        return False
    hints = (
        "tool",
        "search",
        "list",
        "calendar",
        "meeting",
        "appointment",
        "event",
        "schedule",
        "cron",
        "automation",
        "task",
        "job",
        "ls",
        "dir",
        "cat",
        "exec",
        "shell",
        "git",
        "github",
        "gh",
        "commit",
        "diff",
        "staged",
        "unstaged",
        "pr",
        "session",
        "command",
        "pwd",
        "open",
        "email",
        "mail",
        "snapshot",
        "mjpeg",
        "rtsp",
        "rtp",
        "threejs",
        "three.js",
        "3d",
        "sim2real",
        "sim-to-real",
        "synthetic",
        "simulat",
        "pose",
        "keypoint",
        "body part",
        "dataset",
        "train",
        "fine-tune",
        "colab",
        "download",
        "fetch",
        "extract",
        "text around",
        "around where",
        "discussed",
        "mentioned",
        "phrase",
        "context",
        "source:",
        "video",
        "image",
        "picture",
        "photo",
        "draw",
        "illustrat",
        "generate",
        "render",
        "canvas",
        "dreamlite",
        "explainer",
        "frame",
        "track",
        "tracking stats",
        "tracking statistics",
        "abnormal segment",
        "abnormal segments",
        "manual frame",
        "manual frames",
        "bad shape",
        "bad shapes",
        "unresolved bad shapes",
        "segment",
        "swarm",
        "subagent",
        "agent",
        "delegate",
        "codex",
        "antigravity",
        "agy",
        "claude code",
        "gemini cli",
        "opencode",
        "coding session",
        "roundtable",
        "discuss",
        "debate",
        "brainstorm",
        "consensus",
        "roadmap",
        "priorities",
        "pitches",
        "feature",
        "proposal",
        "prompt",
        "label",
        "workspace",
        "file",
        "citation",
        "bib",
        "paper",
        "gui_",
        "use ",
        *LIVE_WEB_INTENT_HINTS,
    )
    return any(token in text for token in hints)
