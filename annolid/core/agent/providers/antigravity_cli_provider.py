from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event as ThreadEvent, Lock
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.llm_provider_catalog import (
    DEFAULT_ANTIGRAVITY_CLI,
    resolve_antigravity_cli_executable,
)
from annolid.utils.llm_settings import normalize_reasoning_effort
from annolid.utils.logger import logger

from .base import LLMProvider, LLMResponse, error_response_from_exception
from .codex_cli_provider import _communicate_with_cancel, _terminate_process_tree

DEFAULT_ANTIGRAVITY_CLI_MODEL = "gemini-4-neon-xhigh"
DEFAULT_ANTIGRAVITY_CLI_REASONING_EFFORT = "xhigh"
MAX_ANTIGRAVITY_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_ANTIGRAVITY_IMAGE_BYTES = 20 * 1024 * 1024
_ANNOLID_DIR = Path.home() / ".annolid"
_ANTIGRAVITY_CLI_SESSION_FILE = _ANNOLID_DIR / "antigravity_cli_sessions.json"
_INITIAL_ANNOLID_DIR = _ANNOLID_DIR
_INITIAL_ANTIGRAVITY_CLI_SESSION_FILE = _ANTIGRAVITY_CLI_SESSION_FILE
_ANTIGRAVITY_CLI_SESSION_LOCK = Lock()

_STEP_DOWN_EFFORT_MAP: Dict[str, str] = {
    "max": "xhigh",
    "xhigh": "high",
    "high": "medium",
    "medium": "low",
}

_MEDIA_GEN_HINT_RE = re.compile(
    r"\b(?:generate|create|draw|render|make|paint|illustrate|design|sketch)\b.{0,40}\b(?:image|picture|photo|illustration|diagram|figure|artwork|poster|sprite|icon|video)\b",
    re.IGNORECASE,
)

_MEDIA_FILE_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
    }
)

_MODEL_PREFIXES: Tuple[str, ...] = (
    "antigravity_cli/",
    "antigravity-cli/",
    "antigravity/",
    "agy/",
    "gemini/",
)

_EFFORT_SUFFIXES: Tuple[str, ...] = (
    "-low",
    "-medium",
    "-high",
    "-xhigh",
    "-max",
)

_EFFORT_SLUG_MODELS: Dict[str, Tuple[str, ...]] = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-argon": ("medium", "high"),
    "claude-opus-5-5": ("low", "medium", "high"),
    "claude-sonnet-5-5": ("low", "medium", "high"),
}

_DATA_URL_IMAGE_RE = re.compile(
    r"^data:image/([a-zA-Z0-9.+-]+);base64,(.+)$",
    re.DOTALL,
)

_ALLOWED_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)


def _is_allowed_local_image_path(
    path: Path,
    *,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    if not resolved.is_file():
        return False
    if resolved.suffix.lower() not in _ALLOWED_IMAGE_EXTENSIONS:
        return False
    if allowed_read_roots:
        roots = [
            Path(root).expanduser().resolve()
            for root in allowed_read_roots
            if str(root or "").strip()
        ]
        if roots and not any(
            resolved == root or root in resolved.parents for root in roots
        ):
            return False
    return True


def _normalize_agy_effort(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if raw == "max":
        return "max"
    norm = normalize_reasoning_effort(raw)
    if norm in {"low", "medium", "high", "xhigh"}:
        return norm
    return ""


def normalize_antigravity_model_and_effort(
    model: str,
    reasoning_effort: str = "",
) -> Tuple[str, str]:
    """Return (agy_model_slug, agy_effort_flag) for Antigravity CLI."""
    text = str(model or "").strip()
    lowered = text.lower()
    for prefix in _MODEL_PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            lowered = text.lower()
            break

    effort = _normalize_agy_effort(reasoning_effort)
    if not text:
        if effort in {"low", "medium", "high", "xhigh", "max"}:
            return f"gemini-4-neon-{effort}", ""
        return DEFAULT_ANTIGRAVITY_CLI_MODEL, ""

    # If the model slug already embeds an effort suffix or is an orchestrator,
    # avoid passing a separate --effort flag that agy would reject.
    if lowered.endswith(_EFFORT_SUFFIXES) or "orchestrator" in lowered:
        return text, ""

    supported_efforts = _EFFORT_SLUG_MODELS.get(lowered)
    if supported_efforts is not None:
        if effort in supported_efforts:
            return f"{lowered}-{effort}", ""
        # Default to the highest effort tier if caller left effort unspecified
        # on a base model name like "gemini-4-neon".
        fallback_effort = (
            "xhigh" if "xhigh" in supported_efforts else supported_efforts[-1]
        )
        return f"{lowered}-{fallback_effort}", ""

    return text, effort


def step_down_antigravity_model(model: str) -> str:
    """Return a faster one-tier-lower Antigravity model slug for timeout retries."""
    slug, effort = normalize_antigravity_model_and_effort(model, "")
    lowered = slug.lower()
    for suffix, next_tier in (
        ("-xhigh", "-high"),
        ("-max", "-high"),
        ("-high", "-medium"),
        ("-medium", "-low"),
    ):
        if lowered.endswith(suffix):
            base = lowered[: -len(suffix)]
            supported = _EFFORT_SLUG_MODELS.get(base)
            target_tier = next_tier.lstrip("-")
            if supported is None or target_tier in supported:
                return slug[: -len(suffix)] + next_tier
    if effort and effort in _STEP_DOWN_EFFORT_MAP:
        return slug
    return slug


def _session_file_path() -> Path:
    if _ANTIGRAVITY_CLI_SESSION_FILE != _INITIAL_ANTIGRAVITY_CLI_SESSION_FILE:
        return Path(_ANTIGRAVITY_CLI_SESSION_FILE)
    if _ANNOLID_DIR != _INITIAL_ANNOLID_DIR:
        return Path(_ANNOLID_DIR) / "antigravity_cli_sessions.json"
    return Path.home() / ".annolid" / "antigravity_cli_sessions.json"


def _session_map_key(*, session_id: str, model: str, workdir: str) -> str:
    return f"{session_id}::{Path(workdir).expanduser().resolve()}::{model}"


def _read_session_map_unlocked() -> Dict[str, str]:
    session_file = _session_file_path()
    try:
        raw = session_file.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in data.items()
        if str(k or "").strip() and str(v or "").strip()
    }


def _load_antigravity_conversation_id(
    *, session_id: str, model: str, workdir: str
) -> str:
    if not session_id:
        return ""
    with _ANTIGRAVITY_CLI_SESSION_LOCK:
        data = _read_session_map_unlocked()
    return str(
        data.get(_session_map_key(session_id=session_id, model=model, workdir=workdir))
        or ""
    ).strip()


def _save_antigravity_conversation_id(
    *, session_id: str, model: str, workdir: str, conversation_id: str
) -> None:
    if not session_id or not conversation_id:
        return
    with _ANTIGRAVITY_CLI_SESSION_LOCK:
        data = _read_session_map_unlocked()
        data[_session_map_key(session_id=session_id, model=model, workdir=workdir)] = (
            conversation_id
        )
        atomic_write_json(
            _session_file_path(),
            data,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            mode=0o600,
        )


def _delete_antigravity_conversation_id(
    *, session_id: str, model: str, workdir: str
) -> None:
    if not session_id:
        return
    with _ANTIGRAVITY_CLI_SESSION_LOCK:
        data = _read_session_map_unlocked()
        key = _session_map_key(session_id=session_id, model=model, workdir=workdir)
        if key in data:
            data.pop(key, None)
            atomic_write_json(
                _session_file_path(),
                data,
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                mode=0o600,
            )


def _collect_media_paths_from_obj(obj: Any) -> List[str]:
    """Recursively collect existing or plausible media file paths from stream-json payloads."""
    found: List[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            text = node.strip().strip(".,;:!?)")
            if text.startswith("file://"):
                text = text[7:]
            if text and Path(text).suffix.lower() in _MEDIA_FILE_EXTS:
                found.append(text)
            return
        if isinstance(node, Mapping):
            for val in node.values():
                _walk(val)
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(obj)
    return found


def _antigravity_brain_roots() -> List[Path]:
    """Return both Antigravity CLI and desktop brain root directories."""
    home = Path.home()
    return [
        (home / ".gemini" / "antigravity-cli" / "brain").expanduser(),
        (home / ".gemini" / "antigravity" / "brain").expanduser(),
    ]


def _discover_brain_media_artifacts(
    conversation_id: str,
    *,
    started_at: float,
) -> List[str]:
    """Find newly created image/video artifacts inside Antigravity's conversation brain dir."""
    conv = str(conversation_id or "").strip()
    if not conv or "/" in conv or "\\" in conv or ".." in conv:
        return []
    discovered: List[Tuple[float, str]] = []
    seen_paths: set[str] = set()
    for brain_root in _antigravity_brain_roots():
        brain_dir = brain_root / conv
        try:
            if not brain_dir.is_dir():
                continue
            for entry in brain_dir.iterdir():
                if entry.name.startswith("."):
                    continue
                candidates: List[Path] = []
                if entry.is_file():
                    candidates.append(entry)
                elif entry.is_dir():
                    try:
                        candidates.extend(p for p in entry.iterdir() if p.is_file())
                    except OSError:
                        continue
                for file_path in candidates:
                    if file_path.suffix.lower() not in _MEDIA_FILE_EXTS:
                        continue
                    try:
                        st = file_path.stat()
                        mtime = float(st.st_mtime)
                        size = int(st.st_size)
                    except OSError:
                        continue
                    if size <= 0 or mtime < float(started_at) - 2.0:
                        continue
                    resolved_str = str(file_path.resolve())
                    if resolved_str not in seen_paths:
                        seen_paths.add(resolved_str)
                        discovered.append((mtime, resolved_str))
        except OSError:
            continue
    discovered.sort(key=lambda pair: pair[0])
    return [path for _mtime, path in discovered]


def _poll_antigravity_transcript(
    *,
    conversation_id: str,
    state: Dict[str, Any],
    on_thinking: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> None:
    """Tail agy's transcript.jsonl for live thinking text and tool progress."""
    conv = str(conversation_id or "").strip()
    if not conv or "/" in conv or "\\" in conv or ".." in conv:
        return
    transcript_path: Optional[Path] = None
    for brain_root in _antigravity_brain_roots():
        cand = brain_root / conv / ".system_generated" / "logs" / "transcript.jsonl"
        if cand.is_file():
            transcript_path = cand
            break
    if transcript_path is None:
        return
    offset = int(state.get("transcript_offset") or 0)
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
            if offset > 0:
                fh.seek(offset)
            raw_new = fh.read(262144)
            new_offset = fh.tell()
    except OSError:
        return
    if not raw_new:
        return
    # Only advance past complete newline-terminated JSONL lines.
    last_nl = raw_new.rfind("\n")
    if last_nl < 0:
        return
    complete_chunk = raw_new[: last_nl + 1]
    consumed_bytes = len(complete_chunk.encode("utf-8", errors="replace"))
    state["transcript_offset"] = min(new_offset, offset + consumed_bytes)

    seen_thinking = state.setdefault("transcript_seen_thinking", set())
    for raw_line in complete_chunk.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, Mapping):
            continue
        thinking = str(row.get("thinking") or "").strip()
        if thinking and thinking not in seen_thinking:
            seen_thinking.add(thinking)
            prefix = "\n\n" if state["thinking_chunks"] else ""
            piece = prefix + thinking
            state["thinking_chunks"].append(piece)
            if callable(on_thinking):
                on_thinking(piece)
        tool_calls = row.get("tool_calls")
        if isinstance(tool_calls, list) and callable(on_progress):
            for tc in tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                t_name = str(tc.get("name") or "").strip().lower()
                if not t_name:
                    continue
                if t_name == "generate_image":
                    msg = "Antigravity CLI: generating image…"
                elif t_name == "invoke_subagent":
                    args = tc.get("args")
                    sub_type = ""
                    if isinstance(args, Mapping):
                        sub_type = (
                            str(args.get("TypeName") or "").strip().strip('"').lower()
                        )
                    if sub_type == "image-generator":
                        msg = "Antigravity CLI: generating image…"
                    else:
                        msg = f"Antigravity CLI: running {sub_type or 'subagent'}…"
                else:
                    msg = f"Antigravity CLI: {t_name.replace('_', ' ')}…"
                if state.get("last_progress") != msg:
                    state["last_progress"] = msg
                    on_progress(msg)


def _extract_antigravity_thinking(obj: Mapping[str, Any]) -> str:
    thinking_raw = (
        obj.get("thinking")
        or obj.get("reasoning")
        or obj.get("reasoning_content")
        or obj.get("thoughts")
        or ""
    )
    if isinstance(thinking_raw, list):
        return "\n\n".join(
            str(item.get("text") if isinstance(item, Mapping) else item or "").strip()
            for item in thinking_raw
            if str(
                item.get("text") if isinstance(item, Mapping) else item or ""
            ).strip()
        ).strip()
    return str(thinking_raw or "").strip()


@dataclass(frozen=True)
class AntigravityCLIResolved:
    model: str
    cli_path: str
    workdir: str
    reasoning_effort: str = ""
    session_id: str = ""
    sandbox: str = "read-only"
    configured_reasoning_effort: str = ""


def resolve_antigravity_cli(config: Any) -> AntigravityCLIResolved:
    params = dict(getattr(config, "params", {}) or {})
    raw_model = str(getattr(config, "model", "") or "").strip()
    raw_effort = str(params.get("reasoning_effort") or "").strip()
    configured_effort = _normalize_agy_effort(raw_effort)
    model, effort = normalize_antigravity_model_and_effort(raw_model, raw_effort)
    cli_path = str(params.get("cli_path") or "").strip() or DEFAULT_ANTIGRAVITY_CLI
    workdir = str(params.get("workdir") or "").strip() or os.getcwd()
    session_id = str(params.get("session_id") or "").strip()
    sandbox = str(params.get("sandbox") or "read-only").strip().lower()
    if sandbox not in {"read-only", "workspace-write"}:
        sandbox = "read-only"
    return AntigravityCLIResolved(
        model=model,
        cli_path=cli_path,
        workdir=workdir,
        reasoning_effort=effort,
        session_id=session_id,
        sandbox=sandbox,
        configured_reasoning_effort=configured_effort,
    )


def _extract_images_from_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    temp_dir: Path,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> List[str]:
    """Collect local image paths from messages, materializing inline data URIs if needed."""
    paths: List[str] = []
    seen: set[str] = set()
    data_idx = 0

    def _add_path(raw_path: Any) -> None:
        text = str(raw_path or "").strip()
        if not text:
            return
        if text.startswith("file://"):
            text = text[7:]
        resolved = Path(text).expanduser()
        if _is_allowed_local_image_path(
            resolved, allowed_read_roots=allowed_read_roots
        ):
            norm = str(resolved.resolve())
            if norm not in seen:
                seen.add(norm)
                paths.append(norm)

    def _add_image_ref(raw_ref: Any) -> None:
        ref = raw_ref.get("url") if isinstance(raw_ref, Mapping) else raw_ref
        if not isinstance(ref, str):
            return
        text = ref.strip()
        if not text:
            return
        if text.startswith("data:image/"):
            _materialize_data_uri(text)
        else:
            _add_path(text)

    def _materialize_data_uri(uri: str) -> None:
        nonlocal data_idx
        match = _DATA_URL_IMAGE_RE.match(str(uri or "").strip())
        if not match:
            return
        subtype = match.group(1).lower().split(";")[0]
        ext = "jpg" if subtype in {"jpeg", "jpg"} else subtype
        if ext not in {"png", "jpg", "webp", "gif", "bmp"}:
            ext = "png"
        try:
            raw_bytes = base64.b64decode(match.group(2), validate=False)
        except Exception:
            return
        if not raw_bytes or len(raw_bytes) > MAX_ANTIGRAVITY_IMAGE_BYTES:
            return
        data_idx += 1
        out_path = temp_dir / f"attachment_{data_idx}.{ext}"
        out_path.write_bytes(raw_bytes)
        norm = str(out_path.resolve())
        if norm not in seen:
            seen.add(norm)
            paths.append(norm)

    # Scan only the latest user turn so older images do not bloat every turn.
    for msg in reversed(list(messages)):
        role = str(msg.get("role") or "").strip().lower()
        if role != "user":
            continue
        for img in msg.get("images") or []:
            if isinstance(img, str):
                _add_image_ref(img)
        if isinstance(msg.get("image_path"), str):
            _add_path(msg.get("image_path"))
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").strip().lower()
                if btype == "image_path":
                    _add_path(block.get("image_path") or block.get("path"))
                elif btype == "image_url":
                    _add_image_ref(block.get("image_url"))
                elif btype == "input_image":
                    _add_image_ref(
                        block.get("image_url")
                        or block.get("image_path")
                        or block.get("path")
                        or block.get("url")
                    )
        break

    return paths


def _render_agy_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    image_paths: Sequence[str] = (),
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    sections: List[str] = []
    system_parts: List[str] = []
    transcript_parts: List[str] = []

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        text_chunks: List[str] = []
        if isinstance(content, str):
            if content.strip():
                text_chunks.append(content.strip())
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping):
                    btype = str(block.get("type") or "").strip().lower()
                    if btype in {"text", "input_text", "output_text"}:
                        txt = str(block.get("text") or "").strip()
                        if txt:
                            text_chunks.append(txt)
                elif isinstance(block, str) and block.strip():
                    text_chunks.append(block.strip())
        combined = "\n".join(text_chunks).strip()
        if not combined:
            continue
        if role == "system":
            system_parts.append(combined)
        elif role == "assistant":
            transcript_parts.append(f"Assistant:\n{combined}")
        else:
            transcript_parts.append(f"User:\n{combined}")

    if system_parts:
        sections.append("System instructions:\n" + "\n\n".join(system_parts))

    if image_paths:
        img_lines = "\n".join(f"- {p}" for p in image_paths)
        sections.append(
            "Attached image file(s) — you MUST inspect every listed image with "
            f"`read_file` before answering:\n{img_lines}"
        )

    if len(transcript_parts) == 1 and transcript_parts[0].startswith("User:\n"):
        sections.append(transcript_parts[0][len("User:\n") :])
    elif transcript_parts:
        sections.append("\n\n".join(transcript_parts))

    if tools:
        tool_names = [
            str(
                (t.get("function") or {}).get("name")
                if isinstance(t.get("function"), Mapping)
                else t.get("name") or ""
            ).strip()
            for t in tools
        ]
        tool_names = [name for name in tool_names if name]
        if tool_names:
            sections.append(
                "Note: Respond directly in text/JSON without invoking external Annolid GUI tools."
            )

    return "\n\n".join(s for s in sections if s).strip()


def parse_antigravity_cli_json_envelope(stdout: str) -> Dict[str, Any]:
    """Parse the JSON envelope emitted by `agy -p ... --output-format json|stream-json`."""
    raw = str(stdout or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping):
            if parsed.get("event") == "result" and isinstance(
                parsed.get("result"), Mapping
            ):
                return dict(parsed["result"])
            return dict(parsed)
    except json.JSONDecodeError:
        pass

    # Fall back to scanning NDJSON / warning-prefixed lines in reverse.
    fallback_text_parts: List[str] = []
    fallback_thinking_parts: List[str] = []
    fallback_conv_id = ""
    for line in raw.splitlines():
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping):
            continue
        ev_name = str(parsed.get("event") or "").strip().lower()
        if ev_name == "init":
            fallback_conv_id = (
                str(parsed.get("conversation_id") or "").strip() or fallback_conv_id
            )
        elif ev_name == "step_update":
            step = parsed.get("step_update")
            if isinstance(step, Mapping):
                fallback_conv_id = (
                    str(step.get("conversation_id") or "").strip() or fallback_conv_id
                )
                t_delta = str(
                    step.get("thinking_delta")
                    or step.get("thought_delta")
                    or step.get("reasoning_delta")
                    or ""
                )
                if t_delta:
                    fallback_thinking_parts.append(t_delta)
                txt_delta = str(step.get("text_delta") or "")
                if txt_delta:
                    fallback_text_parts.append(txt_delta)

    for line in reversed(raw.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping):
            continue
        if parsed.get("event") == "result" and isinstance(
            parsed.get("result"), Mapping
        ):
            out = dict(parsed["result"])
            if fallback_thinking_parts and not _extract_antigravity_thinking(out):
                out["thinking"] = "".join(fallback_thinking_parts)
            return out
        if "status" in parsed or "response" in parsed or "error" in parsed:
            return dict(parsed)

    if fallback_text_parts:
        out = {
            "status": "SUCCESS",
            "response": "".join(fallback_text_parts),
            "conversation_id": fallback_conv_id,
        }
        if fallback_thinking_parts:
            out["thinking"] = "".join(fallback_thinking_parts)
        return out
    return {}


def _handle_antigravity_stream_line(
    raw_line: str,
    *,
    state: Dict[str, Any],
    on_text: Optional[Callable[[str], None]] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    on_artifact: Optional[Callable[[str], None]] = None,
) -> None:
    """Process one NDJSON line from ``agy --output-format stream-json`` live."""
    line = str(raw_line or "").strip()
    if not line.startswith("{"):
        return
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(payload, Mapping):
        return

    ev_name = str(payload.get("event") or "").strip().lower()
    if ev_name == "init":
        conv_id = str(payload.get("conversation_id") or "").strip()
        if conv_id:
            state["conversation_id"] = conv_id
        return

    if ev_name == "step_update":
        step = payload.get("step_update")
        if not isinstance(step, Mapping):
            return
        conv_id = str(step.get("conversation_id") or "").strip()
        if conv_id:
            state["conversation_id"] = conv_id
        step_type = str(step.get("step_type") or "").strip().lower()

        thinking_delta = str(
            step.get("thinking_delta")
            or step.get("thought_delta")
            or step.get("reasoning_delta")
            or ""
        )
        if not thinking_delta and step_type in {"thinking", "thought", "reasoning"}:
            thinking_delta = str(step.get("text_delta") or step.get("text") or "")
        if thinking_delta:
            state["thinking_chunks"].append(thinking_delta)
            if callable(on_thinking):
                on_thinking(thinking_delta)

        if step_type not in {"thinking", "thought", "reasoning"}:
            text_delta = str(step.get("text_delta") or "")
            if text_delta:
                state["text_chunks"].append(text_delta)
                if callable(on_text):
                    on_text(text_delta)

        if step_type and step_type not in {
            "user_input",
            "agent_response",
            "thinking",
            "thought",
            "reasoning",
        }:
            tool_label = (
                str(step.get("tool_name") or step.get("name") or step_type)
                .strip()
                .replace("_", " ")
            )
            step_state = str(step.get("state") or "").strip().lower()
            if callable(on_progress) and step_state in {"", "active", "running"}:
                progress_msg = f"Antigravity CLI: {tool_label}…"
                if state.get("last_progress") != progress_msg:
                    state["last_progress"] = progress_msg
                    on_progress(progress_msg)
            for candidate in _collect_media_paths_from_obj(step):
                if candidate not in state["artifacts"]:
                    state["artifacts"].append(candidate)
                    if callable(on_artifact):
                        on_artifact(candidate)
        return

    if ev_name == "result":
        res = payload.get("result")
        if isinstance(res, Mapping):
            conv_id = str(res.get("conversation_id") or "").strip()
            if conv_id:
                state["conversation_id"] = conv_id
            state["result_envelope"] = dict(res)


def run_antigravity_cli_prompt(
    *,
    prompt: str,
    model: str = DEFAULT_ANTIGRAVITY_CLI_MODEL,
    reasoning_effort: str = "",
    cli_path: str = DEFAULT_ANTIGRAVITY_CLI,
    workdir: str = "",
    sandbox: str = "",
    image_paths: Sequence[str] = (),
    json_schema: Optional[Mapping[str, Any] | str] = None,
    timeout_seconds: float = 300.0,
    cancel_event: Optional[ThreadEvent] = None,
    extra_dirs: Sequence[str] = (),
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    conversation_id: str = "",
    on_text: Optional[Callable[[str], None]] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    on_artifact: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run a single headless `agy -p` turn using the user's signed-in Antigravity account."""
    resolved_cli = resolve_antigravity_cli_executable(cli_path)
    if not resolved_cli:
        raise FileNotFoundError(
            "Antigravity CLI (`agy`) executable was not found. "
            "Install it with `curl -fsSL https://antigravity.google/cli/install.sh | bash` "
            "and sign in once with `agy`."
        )

    agy_model, agy_effort = normalize_antigravity_model_and_effort(
        model, reasoning_effort
    )
    resolved_workdir = str(Path(workdir or os.getcwd()).expanduser().resolve())
    use_stream_json = bool(
        callable(on_text)
        or callable(on_thinking)
        or callable(on_progress)
        or callable(on_artifact)
    )
    output_format = "stream-json" if use_stream_json else "json"

    cmd: List[str] = [
        resolved_cli,
        "-p",
        str(prompt or ""),
        "--model",
        agy_model,
        "--output-format",
        output_format,
        "--disable-slash-commands",
    ]
    if str(conversation_id or "").strip():
        cmd.extend(["--conversation", str(conversation_id).strip()])
    if str(sandbox or "").strip().lower() == "read-only":
        cmd.append("--sandbox")
    if agy_effort:
        cmd.extend(["--effort", agy_effort])

    added_dirs: set[str] = {resolved_workdir}
    for path_item in list(image_paths):
        raw_p = str(path_item or "").strip()
        if not raw_p:
            continue
        p_obj = Path(raw_p).expanduser()
        if not _is_allowed_local_image_path(
            p_obj, allowed_read_roots=allowed_read_roots
        ):
            continue
        dir_str = str(p_obj.resolve().parent)
        if dir_str and dir_str not in added_dirs:
            added_dirs.add(dir_str)
            cmd.extend(["--add-dir", dir_str])
    for path_item in list(extra_dirs):
        raw_p = str(path_item or "").strip()
        if not raw_p:
            continue
        p_obj = Path(raw_p).expanduser().resolve()
        dir_str = str(p_obj if p_obj.is_dir() else p_obj.parent)
        if dir_str and dir_str not in added_dirs:
            added_dirs.add(dir_str)
            cmd.extend(["--add-dir", dir_str])

    if json_schema is not None:
        schema_text = (
            json_schema
            if isinstance(json_schema, str)
            else json.dumps(dict(json_schema), ensure_ascii=False)
        )
        cmd.extend(["--json-schema", schema_text])

    effective_timeout = max(30.0, float(timeout_seconds or 300.0))
    # Give agy slightly less than proc_timeout so it flushes its final JSON cleanly
    # before Python enforces subprocess termination.
    cli_print_timeout = max(20, int(effective_timeout - 10.0))
    cmd.extend(["--print-timeout", f"{cli_print_timeout}s"])
    proc_timeout = effective_timeout + 5.0

    turn_started_at = time.time()
    stream_state: Dict[str, Any] = {
        "conversation_id": str(conversation_id or "").strip(),
        "text_chunks": [],
        "thinking_chunks": [],
        "artifacts": [],
        "result_envelope": None,
        "last_progress": "",
    }

    def _on_line(raw_line: str) -> None:
        _handle_antigravity_stream_line(
            raw_line,
            state=stream_state,
            on_text=on_text,
            on_thinking=on_thinking,
            on_progress=on_progress,
            on_artifact=on_artifact,
        )

    def _on_tick() -> None:
        conv_now = str(stream_state.get("conversation_id") or "").strip()
        if not conv_now:
            return
        _poll_antigravity_transcript(
            conversation_id=conv_now,
            state=stream_state,
            on_thinking=on_thinking,
            on_progress=on_progress,
        )
        for brain_media in _discover_brain_media_artifacts(
            conv_now, started_at=turn_started_at
        ):
            if brain_media not in stream_state["artifacts"]:
                stream_state["artifacts"].append(brain_media)
                if callable(on_artifact):
                    on_artifact(brain_media)

    popen_kwargs: Dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    timed_out_exc: Optional[subprocess.TimeoutExpired] = None
    if cancel_event is None and not use_stream_json:
        completed = subprocess.run(  # noqa: S603 - pinned resolved executable, shell=False
            cmd,
            text=True,
            capture_output=True,
            timeout=proc_timeout,
            check=False,
            cwd=resolved_workdir,
        )
    else:
        proc = subprocess.Popen(  # noqa: S603 - pinned resolved executable, shell=False
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=resolved_workdir,
            **popen_kwargs,
        )
        try:
            stdout_s, stderr_s = _communicate_with_cancel(
                proc,
                prompt="",
                timeout_seconds=proc_timeout,
                cancel_event=cancel_event,
                agent_label="Antigravity CLI",
                on_stdout_line=_on_line if use_stream_json else None,
                on_tick=_on_tick if use_stream_json else None,
            )
            completed = subprocess.CompletedProcess(
                cmd, proc.returncode, stdout=stdout_s, stderr=stderr_s
            )
        except subprocess.TimeoutExpired as exc:
            timed_out_exc = exc
            if proc.poll() is None:
                _terminate_process_tree(proc, force=True)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            completed = subprocess.CompletedProcess(
                cmd,
                -1,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or ""),
            )
        except Exception:
            if proc.poll() is None:
                _terminate_process_tree(proc, force=True)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            raise

    stdout_capped = str(completed.stdout or "")[:MAX_ANTIGRAVITY_OUTPUT_BYTES]
    stderr_capped = str(completed.stderr or "")[:65536]
    envelope = (
        dict(stream_state["result_envelope"])
        if isinstance(stream_state.get("result_envelope"), Mapping)
        else parse_antigravity_cli_json_envelope(stdout_capped)
    )

    status = str(envelope.get("status") or "").strip().upper()
    structured = envelope.get("structured_output")
    response_text = str(
        envelope.get("response") or "".join(stream_state["text_chunks"]) or ""
    ).strip()
    resolved_conv_id = str(
        envelope.get("conversation_id") or stream_state.get("conversation_id") or ""
    ).strip()
    if resolved_conv_id and use_stream_json:
        _poll_antigravity_transcript(
            conversation_id=resolved_conv_id,
            state=stream_state,
            on_thinking=on_thinking,
            on_progress=on_progress,
        )
    thinking_text = (
        _extract_antigravity_thinking(envelope)
        or "".join(stream_state["thinking_chunks"]).strip()
    )
    error_text = str(envelope.get("error") or "").strip()
    usage = (
        dict(envelope.get("usage"))
        if isinstance(envelope.get("usage"), Mapping)
        else {}
    )

    artifact_paths: List[str] = list(stream_state["artifacts"])
    for brain_media in _discover_brain_media_artifacts(
        resolved_conv_id, started_at=turn_started_at
    ):
        if brain_media not in artifact_paths:
            artifact_paths.append(brain_media)
            if callable(on_artifact):
                on_artifact(brain_media)

    existing_artifacts: List[str] = []
    for path_str in artifact_paths:
        try:
            p_obj = Path(path_str)
            if p_obj.is_file() and p_obj.stat().st_size > 0:
                existing_artifacts.append(path_str)
        except OSError:
            continue

    if structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        text = response_text

    if timed_out_exc is None and (
        (status == "SUCCESS" and text)
        or (completed.returncode == 0 and text and status != "ERROR")
    ):
        return {
            "text": text,
            "thinking": thinking_text,
            "structured_output": structured,
            "model": agy_model,
            "effort": agy_effort,
            "usage": usage,
            "conversation_id": resolved_conv_id,
            "duration_seconds": float(envelope.get("duration_seconds") or 0.0),
            "artifact_paths": existing_artifacts,
            "streamed_text": bool(stream_state["text_chunks"]),
            "streamed_thinking": bool(stream_state["thinking_chunks"]),
            "raw": envelope,
        }

    # If a generated image/video was already saved to disk during this turn before a
    # follow-up refinement timed out (e.g. v2 regeneration hitting --print-timeout),
    # recover and return the completed artifact instead of discarding it!
    is_timeout_failure = bool(
        timed_out_exc is not None
        or status == "TIMEOUT"
        or "timeout" in error_text.lower()
        or "timed out" in error_text.lower()
        or "context canceled" in stderr_capped.lower()
    )
    if is_timeout_failure and existing_artifacts:
        latest_art = existing_artifacts[-1]
        recovered_text = (
            f"Generated image saved at `{latest_art}`.\n\n"
            "(A follow-up refinement step timed out, so Annolid loaded the completed output onto the canvas.)"
        )
        return {
            "text": recovered_text,
            "thinking": thinking_text,
            "structured_output": None,
            "model": agy_model,
            "effort": agy_effort,
            "usage": usage,
            "conversation_id": resolved_conv_id,
            "duration_seconds": float(envelope.get("duration_seconds") or 0.0),
            "artifact_paths": existing_artifacts,
            "streamed_text": False,
            "streamed_thinking": bool(stream_state["thinking_chunks"]),
            "recovered_on_timeout": True,
            "raw": envelope,
        }

    if timed_out_exc is not None:
        raise timed_out_exc

    detail = error_text or stderr_capped.strip() or stdout_capped.strip()
    if "authentication required" in detail.lower():
        detail = (
            "Antigravity CLI is not authenticated. Run `agy` once in a terminal "
            "to sign in with your Google Antigravity account. "
            f"Original error: {detail}"
        )
    raise RuntimeError(
        detail
        or f"Antigravity CLI (`agy`) exited with status {completed.returncode} (model={agy_model})."
    )


class AntigravityCLIProvider(LLMProvider):
    """LLM/VLM provider backed by the signed-in Google Antigravity CLI (`agy`).

    Uses the user's existing Antigravity account and quota without requiring a
    separate Gemini API key.
    """

    def __init__(
        self,
        *,
        resolved: AntigravityCLIResolved,
        runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self._resolved = resolved
        self._runner = runner or run_antigravity_cli_prompt

    def get_default_model(self) -> str:
        return self._resolved.model

    async def chat(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: Optional[float] = 0.7,
        timeout_seconds: Optional[float] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[ThreadEvent] = None,
        json_schema: Optional[Mapping[str, Any] | str] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        on_artifact: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        del max_tokens, temperature
        cli_path = str(self._resolved.cli_path or DEFAULT_ANTIGRAVITY_CLI).strip()
        resolved_cli = resolve_antigravity_cli_executable(cli_path)
        if not resolved_cli:
            return LLMResponse(
                content=(
                    "Antigravity CLI provider requires the `agy` executable. "
                    "Install it via `curl -fsSL https://antigravity.google/cli/install.sh | bash` "
                    "and sign in once with `agy`."
                ),
                finish_reason="error",
                error_kind="configuration",
                error_should_retry=False,
            )

        selected_model = str(
            model or self._resolved.model or DEFAULT_ANTIGRAVITY_CLI_MODEL
        )
        effective_effort = (
            self._resolved.configured_reasoning_effort
            or self._resolved.reasoning_effort
            if model
            else self._resolved.reasoning_effort
        )
        timeout_s = float(timeout_seconds) if timeout_seconds else 300.0
        session_id = str(self._resolved.session_id or "").strip()
        using_default_runner = self._runner is run_antigravity_cli_prompt
        runtime_loop = asyncio.get_running_loop()

        def _deliver_token(chunk: str) -> None:
            if callable(on_token) and chunk:
                try:
                    on_token(chunk)
                except Exception as exc:
                    logger.debug("Antigravity CLI on_token callback failed: %s", exc)

        def _on_live_text(delta: str) -> None:
            if callable(on_token) and delta:
                runtime_loop.call_soon_threadsafe(_deliver_token, delta)

        def _on_live_thinking(delta: str) -> None:
            if callable(on_token) and delta:
                runtime_loop.call_soon_threadsafe(
                    _deliver_token, f"<think>{delta}</think>"
                )

        def _on_live_progress(msg: str) -> None:
            if callable(on_progress) and msg:
                try:
                    on_progress(msg)
                except Exception as exc:
                    logger.debug("Antigravity CLI progress callback failed: %s", exc)

        def _on_live_artifact(path: str) -> None:
            if callable(on_artifact) and path:
                try:
                    on_artifact(path)
                except Exception as exc:
                    logger.debug("Antigravity CLI artifact callback failed: %s", exc)

        with tempfile.TemporaryDirectory(prefix="annolid-agy-cli-") as tmpdir:
            image_paths = _extract_images_from_messages(messages, temp_dir=Path(tmpdir))
            saved_conv_id = (
                _load_antigravity_conversation_id(
                    session_id=session_id,
                    model=selected_model,
                    workdir=self._resolved.workdir,
                )
                if using_default_runner and session_id
                else ""
            )
            prompt_messages: Sequence[Mapping[str, Any]] = messages
            if saved_conv_id:
                latest_user = next(
                    (
                        m
                        for m in reversed(messages)
                        if str(m.get("role") or "").strip().lower() == "user"
                    ),
                    None,
                )
                if latest_user is not None:
                    prompt_messages = [latest_user]

            prompt = _render_agy_prompt(
                prompt_messages,
                image_paths=image_paths,
                tools=tools,
            )
            if session_id and _MEDIA_GEN_HINT_RE.search(prompt):
                timeout_s = max(timeout_s, 420.0)
                prompt = (
                    f"{prompt}\n\n"
                    "[Annolid Canvas Note: Generate the requested image/video directly in a "
                    "single pass with `generate_image` (do not inspect workspace directories "
                    "or run multi-pass regenerations unless generation fails) and include the "
                    "exact absolute file path in your reply so Annolid can display it on the "
                    "canvas immediately.]"
                )

            def _build_runner_kwargs(*, conv_id: str) -> Dict[str, Any]:
                kwargs: Dict[str, Any] = {
                    "prompt": prompt,
                    "model": selected_model,
                    "reasoning_effort": effective_effort,
                    "cli_path": resolved_cli,
                    "workdir": self._resolved.workdir,
                    "sandbox": self._resolved.sandbox,
                    "image_paths": image_paths,
                    "json_schema": json_schema,
                    "timeout_seconds": timeout_s,
                }
                if cancel_event is not None:
                    kwargs["cancel_event"] = cancel_event
                if using_default_runner:
                    if conv_id:
                        kwargs["conversation_id"] = conv_id
                    if callable(on_token):
                        kwargs["on_text"] = _on_live_text
                        kwargs["on_thinking"] = _on_live_thinking
                    if callable(on_progress):
                        kwargs["on_progress"] = _on_live_progress
                    if callable(on_artifact):
                        kwargs["on_artifact"] = _on_live_artifact
                return kwargs

            try:
                try:
                    result = await asyncio.to_thread(
                        self._runner, **_build_runner_kwargs(conv_id=saved_conv_id)
                    )
                except Exception:
                    if not saved_conv_id:
                        raise
                    # Stale or expired conversation ID: clear and retry once fresh.
                    _delete_antigravity_conversation_id(
                        session_id=session_id,
                        model=selected_model,
                        workdir=self._resolved.workdir,
                    )
                    prompt = _render_agy_prompt(
                        messages,
                        image_paths=image_paths,
                        tools=tools,
                    )
                    result = await asyncio.to_thread(
                        self._runner, **_build_runner_kwargs(conv_id="")
                    )
            except subprocess.TimeoutExpired:
                return LLMResponse(
                    content=f"Antigravity CLI request timed out after {timeout_s:.0f}s.",
                    finish_reason="error",
                    error_kind="timeout",
                    error_should_retry=True,
                )
            except Exception as exc:
                logger.debug("Antigravity CLI provider call failed: %s", exc)
                return error_response_from_exception(
                    exc,
                    prefix=f"Error calling antigravity_cli:{selected_model}",
                )

        if callable(on_token):
            # Yield one loop turn so call_soon_threadsafe stream callbacks drain first.
            await asyncio.sleep(0)

        conv_out = str((result or {}).get("conversation_id") or "").strip()
        if using_default_runner and session_id and conv_out:
            _save_antigravity_conversation_id(
                session_id=session_id,
                model=selected_model,
                workdir=self._resolved.workdir,
                conversation_id=conv_out,
            )

        content = str((result or {}).get("text") or "")
        thinking = str((result or {}).get("thinking") or "").strip()
        usage = dict((result or {}).get("usage") or {})
        streamed_thinking = bool((result or {}).get("streamed_thinking", False))
        streamed_text = bool((result or {}).get("streamed_text", False))
        if on_token is not None and thinking and not streamed_thinking:
            on_token(f"<think>{thinking}</think>")
        if on_token is not None and content and not streamed_text:
            on_token(content)
        for art in list((result or {}).get("artifact_paths") or ()):
            _on_live_artifact(str(art))
        return LLMResponse(
            content=content,
            finish_reason="stop",
            usage=usage,
            reasoning_content=thinking or None,
        )


__all__ = [
    "AntigravityCLIProvider",
    "AntigravityCLIResolved",
    "DEFAULT_ANTIGRAVITY_CLI",
    "DEFAULT_ANTIGRAVITY_CLI_MODEL",
    "DEFAULT_ANTIGRAVITY_CLI_REASONING_EFFORT",
    "normalize_antigravity_model_and_effort",
    "parse_antigravity_cli_json_envelope",
    "resolve_antigravity_cli",
    "resolve_antigravity_cli_executable",
    "run_antigravity_cli_prompt",
    "step_down_antigravity_model",
]
