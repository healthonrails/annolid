from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Event as ThreadEvent
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.llm_provider_catalog import (
    DEFAULT_ANTIGRAVITY_CLI,
    resolve_antigravity_cli_executable,
)
from annolid.utils.llm_settings import normalize_reasoning_effort
from annolid.utils.logger import logger

from .base import LLMProvider, LLMResponse, error_response_from_exception
from .codex_cli_provider import _communicate_with_cancel

DEFAULT_ANTIGRAVITY_CLI_MODEL = "gemini-4-neon-xhigh"
DEFAULT_ANTIGRAVITY_CLI_REASONING_EFFORT = "xhigh"
MAX_ANTIGRAVITY_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_ANTIGRAVITY_IMAGE_BYTES = 20 * 1024 * 1024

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
    """Parse the JSON envelope emitted by `agy -p ... --output-format json`."""
    raw = str(stdout or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping):
            return dict(parsed)
    except json.JSONDecodeError:
        pass

    # Fall back to scanning lines in reverse (handles warnings before JSON).
    for line in reversed(raw.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            continue
    return {}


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
    timeout_seconds: float = 240.0,
    cancel_event: Optional[ThreadEvent] = None,
    extra_dirs: Sequence[str] = (),
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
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

    cmd: List[str] = [
        resolved_cli,
        "-p",
        str(prompt or ""),
        "--model",
        agy_model,
        "--output-format",
        "json",
        "--disable-slash-commands",
    ]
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

    effective_timeout = max(30.0, float(timeout_seconds or 240.0))
    cmd.extend(["--print-timeout", f"{int(effective_timeout)}s"])

    proc_timeout = effective_timeout + 20.0
    if cancel_event is None:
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
        )
        try:
            stdout_s, stderr_s = _communicate_with_cancel(
                proc,
                prompt="",
                timeout_seconds=proc_timeout,
                cancel_event=cancel_event,
            )
        except Exception:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=1.0)
            raise
        completed = subprocess.CompletedProcess(
            cmd, proc.returncode, stdout=stdout_s, stderr=stderr_s
        )

    stdout_capped = str(completed.stdout or "")[:MAX_ANTIGRAVITY_OUTPUT_BYTES]
    stderr_capped = str(completed.stderr or "")[:65536]
    envelope = parse_antigravity_cli_json_envelope(stdout_capped)

    status = str(envelope.get("status") or "").strip().upper()
    structured = envelope.get("structured_output")
    response_text = str(envelope.get("response") or "").strip()
    thinking_raw = (
        envelope.get("thinking")
        or envelope.get("reasoning")
        or envelope.get("reasoning_content")
        or envelope.get("thoughts")
        or ""
    )
    if isinstance(thinking_raw, list):
        thinking_text = "\n\n".join(
            str(item.get("text") if isinstance(item, Mapping) else item or "").strip()
            for item in thinking_raw
            if str(
                item.get("text") if isinstance(item, Mapping) else item or ""
            ).strip()
        ).strip()
    else:
        thinking_text = str(thinking_raw or "").strip()
    error_text = str(envelope.get("error") or "").strip()
    usage = (
        dict(envelope.get("usage"))
        if isinstance(envelope.get("usage"), Mapping)
        else {}
    )

    if structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        text = response_text

    if status == "SUCCESS" and text:
        return {
            "text": text,
            "thinking": thinking_text,
            "structured_output": structured,
            "model": agy_model,
            "effort": agy_effort,
            "usage": usage,
            "conversation_id": str(envelope.get("conversation_id") or ""),
            "duration_seconds": float(envelope.get("duration_seconds") or 0.0),
            "raw": envelope,
        }

    if completed.returncode == 0 and text and status != "ERROR":
        return {
            "text": text,
            "thinking": thinking_text,
            "structured_output": structured,
            "model": agy_model,
            "effort": agy_effort,
            "usage": usage,
            "conversation_id": str(envelope.get("conversation_id") or ""),
            "duration_seconds": float(envelope.get("duration_seconds") or 0.0),
            "raw": envelope,
        }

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
        timeout_s = float(timeout_seconds) if timeout_seconds else 240.0

        with tempfile.TemporaryDirectory(prefix="annolid-agy-cli-") as tmpdir:
            image_paths = _extract_images_from_messages(messages, temp_dir=Path(tmpdir))
            prompt = _render_agy_prompt(
                messages,
                image_paths=image_paths,
                tools=tools,
            )
            try:
                runner_kwargs: Dict[str, Any] = {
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
                    runner_kwargs["cancel_event"] = cancel_event
                result = await asyncio.to_thread(self._runner, **runner_kwargs)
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

        content = str((result or {}).get("text") or "")
        thinking = str((result or {}).get("thinking") or "").strip()
        usage = dict((result or {}).get("usage") or {})
        if on_token is not None and thinking:
            on_token(f"<think>{thinking}</think>")
        if on_token is not None and content:
            on_token(content)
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
]
