"""Pure text, path, time-range, behavior-clause, and alias extractors for direct GUI commands."""

from __future__ import annotations

import re
from typing import Any, Dict

__all__ = [
    "_ACTIVE_FILE_HINTS",
    "_THREEJS_EXAMPLE_ALIASES",
    "_extract_behavior_context_args",
    "_extract_behavior_definitions_fallback",
    "_extract_behavior_labels_clause",
    "_extract_behavior_subject_term",
    "_extract_bibtex_payload",
    "_extract_context_value",
    "_extract_email_address",
    "_extract_focus_points_fallback",
    "_extract_frame_range",
    "_extract_frames_per_grid",
    "_extract_image_path_candidate",
    "_extract_instance_count",
    "_extract_sample_frame_count",
    "_extract_segment_seconds",
    "_extract_time_range_seconds",
    "_extract_tutorial_level",
    "_looks_like_path",
    "_mentions_defined_behavior_list",
    "_normalize_threejs_example_id",
    "_parse_interval_seconds",
    "_parse_time_token_to_seconds",
    "_split_behavior_labels",
    "_strip_behavior_labels_clause",
    "_strip_trailing_punctuation",
    "_strip_wrapping_quotes",
    "_trim_video_path_to_extension",
]


_ACTIVE_FILE_HINTS = {
    "this file",
    "this pdf",
    "active file",
    "active pdf",
    "current file",
    "current pdf",
    "opened file",
    "opened pdf",
    "open file",
    "open pdf",
    "document",
    "this document",
    "current document",
}

_THREEJS_EXAMPLE_ALIASES = {
    "helix": "helix_points_csv",
    "helix_points_csv": "helix_points_csv",
    "wave": "wave_surface_obj",
    "wave_surface": "wave_surface_obj",
    "wave_surface_obj": "wave_surface_obj",
    "sphere": "sphere_points_ply",
    "sphere_points_ply": "sphere_points_ply",
    "torus": "torus_knot_stl",
    "torus_knot": "torus_knot_stl",
    "torus_knot_stl": "torus_knot_stl",
    "stl": "torus_knot_stl",
    "brain": "brain_viewer_html",
    "brain_viewer": "brain_viewer_html",
    "brain_viewer_html": "brain_viewer_html",
    "two_mice": "two_mice_html",
    "two_mice_html": "two_mice_html",
    "fly_brain": "fly_brain_mouse_html",
    "fly_brain_mouse": "fly_brain_mouse_html",
    "fly_brain_mouse_html": "fly_brain_mouse_html",
}


def _strip_wrapping_quotes(text: str) -> str:
    value = str(text or "").strip()
    if len(value) >= 2 and (
        (value[0] == "'" and value[-1] == "'")
        or (value[0] == '"' and value[-1] == '"')
        or (value[0] == "`" and value[-1] == "`")
    ):
        return value[1:-1].strip()
    return value


def _strip_trailing_punctuation(text: str) -> str:
    return str(text or "").strip().rstrip(").,;!?")


def _looks_like_path(value: str) -> bool:
    token = str(value or "").strip()
    if not token:
        return False
    if token.startswith(("~", "/", "./", "../")):
        return True
    if "\\" in token or "/" in token:
        return True
    if re.match(r"^[a-zA-Z]:\\", token):
        return True
    return False


def _extract_image_path_candidate(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    quoted = re.search(
        r"['\"](?P<path>[^'\"]+\.(?:png|jpe?g|gif|tiff?|bmp|webp))['\"]",
        raw,
        flags=re.IGNORECASE,
    )
    if quoted:
        return _strip_trailing_punctuation(str(quoted.group("path") or "").strip())
    absolute = re.search(
        r"(?P<path>(?:~|/|[A-Za-z]:[\\/])\S*?\.(?:png|jpe?g|gif|tiff?|bmp|webp))",
        raw,
        flags=re.IGNORECASE,
    )
    if absolute:
        return _strip_trailing_punctuation(str(absolute.group("path") or "").strip())
    relative = re.search(
        r"(?P<path>\S*?\.(?:png|jpe?g|gif|tiff?|bmp|webp))",
        raw,
        flags=re.IGNORECASE,
    )
    if relative:
        return _strip_trailing_punctuation(str(relative.group("path") or "").strip())
    return ""


def _extract_bibtex_payload(text: str) -> str:
    raw = str(text or "")
    if not raw.strip():
        return ""
    code_blocks = re.findall(
        r"```(?:\s*(?:bibtex|bib|tex))?\s*([\s\S]*?)```",
        raw,
        flags=re.IGNORECASE,
    )
    entry_re = re.compile(r"@[a-zA-Z][a-zA-Z0-9_-]*\s*[\{\(]")
    candidates = [blk.strip() for blk in code_blocks if entry_re.search(blk or "")]
    if candidates:
        return "\n\n".join(candidates).strip()
    marker = entry_re.search(raw)
    if marker:
        return raw[marker.start() :].strip()
    return raw.strip()


def _parse_time_token_to_seconds(token: str) -> float | None:
    raw = str(token or "").strip()
    if not raw:
        return None
    hms_match = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?", raw)
    if hms_match is not None:
        h = int(hms_match.group(1))
        m = int(hms_match.group(2))
        s = int(hms_match.group(3))
        frac = float(f"0.{hms_match.group(4)}") if hms_match.group(4) else 0.0
        return float(h * 3600 + m * 60 + s) + frac
    ms_match = re.fullmatch(r"(\d{1,2}):(\d{2})(?:\.(\d+))?", raw)
    if ms_match is not None:
        m = int(ms_match.group(1))
        s = int(ms_match.group(2))
        frac = float(f"0.{ms_match.group(3)}") if ms_match.group(3) else 0.0
        return float(m * 60 + s) + frac
    sec_match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?", raw, re.I
    )
    if sec_match is not None:
        return float(sec_match.group(1))
    return None


def _extract_time_range_seconds(text: str) -> tuple[float | None, float | None]:
    raw = str(text or "")
    if not raw:
        return None, None
    range_match = re.search(
        r"\bfrom\s+(?P<start>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)?)"
        r"\s+(?:to|-|–)\s+"
        r"(?P<end>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)?)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if range_match is None:
        return None, None
    start_s = _parse_time_token_to_seconds(range_match.group("start"))
    end_s = _parse_time_token_to_seconds(range_match.group("end"))
    return start_s, end_s


def _extract_frame_range(text: str) -> tuple[int | None, int | None]:
    raw = str(text or "")
    if not raw:
        return None, None
    match = re.search(
        r"\bframes?\s+(?P<start>\d+)\s*(?:to|-|–)\s*(?P<end>\d+)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None, None
    return int(match.group("start")), int(match.group("end"))


def _extract_sample_frame_count(text: str) -> int | None:
    raw = str(text or "")
    if not raw:
        return None
    match = re.search(
        r"\bsample\s+(?P<count>\d+)\s+frames?\b",
        raw,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    count = int(match.group("count"))
    return count if count > 0 else None


def _extract_segment_seconds(text: str) -> float | None:
    raw = str(text or "")
    if not raw:
        return None
    match = re.search(
        r"\b(?P<value>\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    try:
        value = float(match.group("value"))
    except Exception:
        return None
    if value <= 0.0:
        return None
    return value


def _extract_frames_per_grid(text: str) -> int | None:
    raw = str(text or "")
    if not raw:
        return None
    patterns = (
        r"(?<!\w)[\"'`]?(?P<value>\d+)[\"'`]?\s+frames?\s+per\s+grid(?:\s+frame)?\b",
        r"\bframes?\s+per\s+grid(?:\s+frame)?\s*(?:=|:)?\s*[\"'`]?(?P<value>\d+)[\"'`]?\b",
        r"\bgrid(?:\s+frame)?\s+frames?\s*(?:=|:)?\s*[\"'`]?(?P<value>\d+)[\"'`]?\b",
        r"\bsample\s+[\"'`]?(?P<value>\d+)[\"'`]?\s+frames?\s+per\s+segment\b",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match is None:
            continue
        try:
            value = int(match.group("value"))
        except Exception:
            return None
        return value if value > 0 else None
    return None


def _mentions_defined_behavior_list(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "defined list",
        "behavior list",
        "behaviour list",
        "from flags",
        "from the flags",
        "from schema",
        "from the schema",
    )
    return any(hint in lowered for hint in hints)


def _extract_instance_count(text: str) -> int | None:
    raw = str(text or "")
    if not raw:
        return None
    patterns = (
        r"\binstances?\s*(?::|=)\s*(\d+)\b",
        r"\b(\d+)\s+(?:instances?|subjects?|animals?|mice|mice\s+instances?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match is None:
            continue
        try:
            count = int(match.group(1))
        except Exception:
            continue
        if count > 0:
            return count
    return None


def _extract_context_value(text: str, keys: list[str]) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    key_expr = "|".join(re.escape(k) for k in keys)
    stop_tokens = (
        r"video(?:\s+description)?",
        r"instances?",
        r"experiment(?:s|al)?(?:\s+context)?",
        r"(?:behavior|behaviour)\s+definitions?",
        r"definitions?",
        r"focus(?:\s+points?)?",
        r"segment(?:_|\s+)?mode",
        r"segment(?:_|\s+)?seconds?",
        r"segment(?:_|\s+)?frames?",
        r"sample(?:_|\s+)?frames?",
        r"max(?:_|\s+)?segments?",
        r"subject",
        r"overwrite(?:_|\s+)?existing",
        r"llm(?:_|\s+)?profile",
        r"llm(?:_|\s+)?provider",
        r"llm(?:_|\s+)?model",
    )
    stop_expr = "|".join(stop_tokens)
    pattern = (
        rf"(?:^|[\s,;])(?:{key_expr})\s*(?::|=)\s*(?P<value>.+?)"
        rf"(?=(?:[\s,;]+(?:{stop_expr})\s*(?::|=))|$)"
    )
    match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        return ""
    return _strip_wrapping_quotes(
        _strip_trailing_punctuation(str(match.group("value") or "").strip())
    )


def _extract_behavior_definitions_fallback(text: str) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    patterns = (
        r"\b(?:behavior|behaviour)\s+[a-z0-9 _-]{1,40}\s+(?:is|means|defined\s+as|includes?|counts?\s+of)\b[^.;\n]*",
        r"\baggression\s+bout\b[^.;\n]*(?:defined\s+as|means|includes?|counts?\s+of)\b[^.;\n]*",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match is None:
            continue
        value = _strip_wrapping_quotes(_strip_trailing_punctuation(match.group(0)))
        if value:
            return value
    return ""


def _extract_focus_points_fallback(text: str) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    focus_match = re.search(
        r"\bfocus\s+on\s+(?P<value>[^.;\n]+)",
        raw,
        flags=re.IGNORECASE,
    )
    if focus_match is not None:
        value = _strip_wrapping_quotes(
            _strip_trailing_punctuation(str(focus_match.group("value") or "").strip())
        )
        if value:
            return value
    action_match = re.search(
        r"\b(?:count|track|identify|monitor)\b[^.;\n]*(?:bouts?|initiator|responder|fight|aggression|slap|run\s+away)[^.;\n]*",
        raw,
        flags=re.IGNORECASE,
    )
    if action_match is not None:
        value = _strip_wrapping_quotes(
            _strip_trailing_punctuation(action_match.group(0))
        )
        if value:
            return value
    return ""


def _extract_behavior_context_args(text: str) -> Dict[str, Any]:
    subject_term = _extract_behavior_subject_term(text)
    video_description = _extract_context_value(
        text,
        keys=["video description", "video context", "video"],
    )
    experiment_context = _extract_context_value(
        text,
        keys=["experiment context", "experiment", "experiments"],
    )
    behavior_definitions = _extract_context_value(
        text,
        keys=["behavior definitions", "behaviour definitions", "definitions"],
    )
    focus_points = _extract_context_value(
        text,
        keys=["focus points", "focus", "things to focus", "focus on"],
    )
    if not behavior_definitions:
        behavior_definitions = _extract_behavior_definitions_fallback(text)
    if not focus_points:
        focus_points = _extract_focus_points_fallback(text)
    payload: Dict[str, Any] = {}
    if subject_term:
        payload["subject_term"] = subject_term
    if video_description:
        payload["video_description"] = video_description
    instance_count = _extract_instance_count(text)
    if instance_count is not None:
        payload["instance_count"] = instance_count
    if experiment_context:
        payload["experiment_context"] = experiment_context
    if behavior_definitions:
        payload["behavior_definitions"] = behavior_definitions
    if focus_points:
        payload["focus_points"] = focus_points
    return payload


def _extract_behavior_subject_term(text: str) -> str:
    raw = str(text or "")
    if not raw:
        return ""

    def _clean(value: str) -> str:
        cleaned = _strip_wrapping_quotes(
            _strip_trailing_punctuation(str(value or "").strip())
        )
        cleaned = re.split(
            r"\b(?:with\s+labels?|labels?|every|timeline|uniform|"
            r"from\s+defined\s+list|from\s+schema|video(?:\s+description)?|"
            r"instances?|experiment(?:s|al)?(?:\s+context)?|"
            r"(?:behavior|behaviour)\s+definitions?|definitions?|"
            r"focus(?:\s+points?)?)\b",
            cleaned,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" :;,.")
        if not cleaned:
            return ""
        if cleaned.lower() in {"agent", "subject", "subject 1", "video", "behavior"}:
            return ""
        return cleaned

    explicit = re.search(
        r"\b(?:subject\s+term|subject|organism|species|animal)"
        r"\s*(?::|=|\bis\b)\s*(?P<value>[A-Za-z][A-Za-z0-9 _-]{0,48})",
        raw,
        flags=re.IGNORECASE,
    )
    if explicit is not None:
        value = _clean(explicit.group("value"))
        if value:
            return value

    pre_behavior = re.search(
        r"\blabel\s+(?P<value>[A-Za-z][A-Za-z0-9_-]{1,32})"
        r"\s+(?:behaviors?|behaviours?)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if pre_behavior is not None:
        value = _clean(pre_behavior.group("value"))
        if value:
            return value

    behavior_of = re.search(
        r"\b(?:behaviors?|behaviours?)\s+of\s+(?:the\s+)?"
        r"(?P<value>[A-Za-z][A-Za-z0-9_-]{1,32})\b",
        raw,
        flags=re.IGNORECASE,
    )
    if behavior_of is not None:
        value = _clean(behavior_of.group("value"))
        if value:
            return value

    return ""


def _split_behavior_labels(text: str) -> list[str]:
    labels_text = str(text or "").strip()
    labels_text = _strip_wrapping_quotes(labels_text)
    labels_text = labels_text.strip("[](){}")
    labels_text = re.split(
        r"\b(?:every|timeline|uniform|overwrite|replace|"
        r"from\s+defined\s+list|from\s+schema|from\s+flags|"
        r"subject\s+term|subject|organism|species|animal|"
        r"video(?:\s+description)?|instances?|"
        r"experiment(?:s|al)?(?:\s+context)?|"
        r"(?:behavior|behaviour)\s+definitions?|definitions?|"
        r"focus(?:\s+points?)?)\b",
        labels_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return [
        p.strip().strip("\"'`").strip(" [](){}.")
        for p in re.split(r",|;|\band\b", labels_text, flags=re.IGNORECASE)
        if p.strip().strip("\"'`").strip(" [](){}.")
    ]


def _extract_behavior_labels_clause(text: str) -> list[str]:
    raw = str(text or "")
    if not raw:
        return []
    defined_match = re.search(
        r"\bfrom\s+(?:the\s+)?defined\s+(?:behavior\s+)?list\s*"
        r"(?P<labels>\[[^\]]+\]|\([^)]+\)|\{[^}]+\})",
        raw,
        flags=re.IGNORECASE,
    )
    if defined_match is not None:
        labels_text = str(defined_match.group("labels") or "").strip()
        labels = _split_behavior_labels(labels_text)
        if labels:
            return labels
    match = re.search(
        r"\b(?:(?:with\s+labels?|labels?)\s*(?:(?::|=)\s*)?|"
        r"behaviors?(?:\s+list)?\s*(?::|=)\s*)"
        r"(?P<labels>.+)$",
        raw,
        flags=re.IGNORECASE,
    )
    if match is None:
        return []
    labels_text = str(match.group("labels") or "").strip()
    if not labels_text:
        return []
    labels_text = re.split(
        r"\b(?:every|timeline|uniform|overwrite|replace|"
        r"from\s+defined\s+list|from\s+schema|from\s+flags|"
        r"subject\s+term|subject|organism|species|animal)\b",
        labels_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return _split_behavior_labels(labels_text)


def _strip_behavior_labels_clause(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(
        r"\s+\bfrom\s+(?:the\s+)?defined\s+(?:behavior\s+)?list\s*"
        r"(?:\[[^\]]+\]|\([^)]+\)|\{[^}]+\})",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+\b(?:(?:with\s+labels?|labels?)\s*(?:(?::|=)\s*)?|"
        r"behaviors?(?:\s+list)?\s*(?::|=)\s*).+$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return str(cleaned or "").strip()


def _trim_video_path_to_extension(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    ext_match = re.search(
        r"\.(?:mp4|avi|mov|mkv|m4v|wmv|flv)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if ext_match is None:
        return raw
    return raw[: ext_match.end()].strip().rstrip(").,;!?")


def _normalize_threejs_example_id(value: str) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if normalized in _THREEJS_EXAMPLE_ALIASES:
        return _THREEJS_EXAMPLE_ALIASES[normalized]
    if "fly" in raw and ("brain" in raw or "mouse" in raw or "mice" in raw):
        return "fly_brain_mouse_html"
    if "two" in raw and "mice" in raw:
        return "two_mice_html"
    if "brain" in raw:
        return "brain_viewer_html"
    if "helix" in raw:
        return "helix_points_csv"
    if "wave" in raw:
        return "wave_surface_obj"
    if "sphere" in raw:
        return "sphere_points_ply"
    if "torus" in raw or "stl" in raw:
        return "torus_knot_stl"
    return ""


def _extract_email_address(text: str) -> str:
    match = re.search(
        r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b",
        str(text or ""),
    )
    if not match:
        return ""
    return str(match.group(0) or "").strip()


def _parse_interval_seconds(
    raw_value: str,
    raw_unit: str,
) -> float:
    value = float(raw_value or 0)
    if value <= 0:
        return 0.0
    unit = str(raw_unit or "").strip().lower()
    if unit.startswith(("hour", "hr")):
        return value * 3600.0
    if unit.startswith(("minute", "min")):
        return value * 60.0
    return value


def _extract_tutorial_level(text: str) -> str:
    lower = str(text or "").lower()
    if re.search(r"\b(?:beginner|basic|intro|introduction)\b", lower):
        return "beginner"
    if re.search(r"\b(?:advanced|expert|deep\s*dive)\b", lower):
        return "advanced"
    return "intermediate"
