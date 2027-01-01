from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event as ThreadEvent, Lock, Thread
from typing import Any, Callable, Dict, List, Optional, Sequence

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

from .base import LLMProvider, LLMResponse, error_response_from_exception

DEFAULT_CODEX_CLI = "codex"
DEFAULT_CODEX_CLI_MODEL = "codex-cli/gpt-5.3-codex"
DEFAULT_CODEX_CLI_SANDBOX = "read-only"
_ALLOWED_CODEX_CLI_SANDBOXES = {"read-only", "workspace-write"}
_ANNOLID_DIR = Path.home() / ".annolid"
_CODEX_CLI_SESSION_FILE = _ANNOLID_DIR / "codex_cli_sessions.json"
_INITIAL_ANNOLID_DIR = _ANNOLID_DIR
_INITIAL_CODEX_CLI_SESSION_FILE = _CODEX_CLI_SESSION_FILE
_CODEX_CLI_SESSION_LOCK = Lock()


def _session_file_path() -> Path:
    if _CODEX_CLI_SESSION_FILE != _INITIAL_CODEX_CLI_SESSION_FILE:
        return Path(_CODEX_CLI_SESSION_FILE)
    if _ANNOLID_DIR != _INITIAL_ANNOLID_DIR:
        return Path(_ANNOLID_DIR) / "codex_cli_sessions.json"
    return Path.home() / ".annolid" / "codex_cli_sessions.json"


@dataclass(frozen=True)
class CodexCLIResolved:
    model: str
    cli_path: str
    workdir: str
    session_id: str
    runtime: str
    sandbox: str


def resolve_codex_cli(config: Any) -> CodexCLIResolved:
    params = dict(getattr(config, "params", {}) or {})
    model = str(getattr(config, "model", "") or "").strip() or DEFAULT_CODEX_CLI_MODEL
    cli_path = str(params.get("cli_path") or "").strip() or DEFAULT_CODEX_CLI
    workdir = str(params.get("workdir") or "").strip() or os.getcwd()
    session_id = str(params.get("session_id") or "").strip()
    runtime = str(params.get("runtime") or "").strip().lower()
    sandbox = _normalize_sandbox(params.get("sandbox"))
    return CodexCLIResolved(
        model=model,
        cli_path=cli_path,
        workdir=workdir,
        session_id=session_id,
        runtime=runtime,
        sandbox=sandbox,
    )


class CodexCLIProvider(LLMProvider):
    """Conservative text-only Codex CLI runtime for fallback/local execution."""

    def __init__(
        self,
        *,
        resolved: CodexCLIResolved,
        runner: Optional[Callable[..., str]] = None,
    ) -> None:
        self._resolved = resolved
        self._runner = runner or _run_codex_cli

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
    ) -> LLMResponse:
        del max_tokens, temperature
        cli_path = str(self._resolved.cli_path or DEFAULT_CODEX_CLI).strip()
        resolved_cli_path = shutil.which(cli_path)
        if not resolved_cli_path:
            return LLMResponse(
                content=(
                    "Codex CLI provider requires the `codex` executable. "
                    "Install Codex and ensure `codex` is available on PATH."
                ),
                finish_reason="error",
                error_kind="configuration",
                error_should_retry=False,
            )

        prompt = _render_prompt(
            messages,
            tools=tools,
            sandbox=self._resolved.sandbox,
        )
        timeout_s = float(timeout_seconds) if timeout_seconds else 180.0
        reasoning_parts: List[str] = []
        runtime_loop = asyncio.get_running_loop()

        def _deliver_token(chunk: str) -> None:
            if callable(on_token) and chunk:
                try:
                    on_token(chunk)
                except Exception as exc:
                    logger.debug("Codex CLI on_token callback failed: %s", exc)

        def _on_thinking(delta: str) -> None:
            piece = str(delta or "")
            if not piece:
                return
            reasoning_parts.append(piece)
            if callable(on_token):
                runtime_loop.call_soon_threadsafe(
                    _deliver_token, f"<think>{piece}</think>"
                )

        try:
            runner_kwargs: Dict[str, Any] = {
                # Pin the executable found during validation instead of resolving
                # PATH a second time in the subprocess call.
                "cli_path": resolved_cli_path,
                "prompt": prompt,
                "model": _strip_model_prefix(model or self._resolved.model),
                "workdir": self._resolved.workdir,
                "timeout_seconds": timeout_s,
                "images": _extract_latest_user_images(messages),
                "session_id": self._resolved.session_id,
                "runtime": self._resolved.runtime,
                "sandbox": self._resolved.sandbox,
            }
            if cancel_event is not None:
                runner_kwargs["cancel_event"] = cancel_event
            if self._runner is _run_codex_cli:
                runner_kwargs["on_thinking"] = _on_thinking
            content = await asyncio.to_thread(self._runner, **runner_kwargs)
        except subprocess.TimeoutExpired:
            return LLMResponse(
                content=f"Codex CLI request timed out after {timeout_s:.0f}s.",
                finish_reason="error",
                error_kind="timeout",
                error_should_retry=True,
            )
        except Exception as exc:
            return error_response_from_exception(
                exc,
                prefix=f"Error calling codex_cli:{model or self._resolved.model}",
            )

        if on_token is not None and content:
            on_token(content)
        reasoning_text = "".join(reasoning_parts).strip() or None
        return LLMResponse(
            content=content,
            finish_reason="stop",
            reasoning_content=reasoning_text,
        )


def _run_codex_cli(
    *,
    cli_path: str,
    prompt: str,
    model: str,
    workdir: str,
    timeout_seconds: float,
    images: Sequence[str],
    session_id: str,
    runtime: str,
    sandbox: str = DEFAULT_CODEX_CLI_SANDBOX,
    cancel_event: Optional[ThreadEvent] = None,
    on_thinking: Optional[Callable[[str], None]] = None,
) -> str:
    sandbox = _normalize_sandbox(sandbox)
    with tempfile.TemporaryDirectory(prefix="annolid-codex-cli-") as tmpdir:
        output_path = Path(tmpdir) / "last_message.txt"
        mapped_thread_id = _load_codex_thread_id(
            session_id=session_id,
            model=model,
            workdir=workdir,
        )
        seen_reasoning_items: Dict[str, str] = {}

        def _handle_stdout_line(raw_line: str) -> None:
            if not callable(on_thinking):
                return
            delta = _extract_codex_cli_reasoning_delta(
                raw_line,
                seen_item_texts=seen_reasoning_items,
            )
            if delta:
                on_thinking(delta)

        completed = _invoke_codex_cli(
            cli_path=cli_path,
            prompt=prompt,
            model=model,
            workdir=workdir,
            timeout_seconds=timeout_seconds,
            images=images,
            output_path=output_path,
            thread_id=mapped_thread_id,
            runtime=runtime,
            session_id=session_id,
            sandbox=sandbox,
            cancel_event=cancel_event,
            on_stdout_line=_handle_stdout_line if callable(on_thinking) else None,
        )
        if completed.returncode != 0 and mapped_thread_id:
            _delete_codex_thread_id(
                session_id=session_id,
                model=model,
                workdir=workdir,
            )
            seen_reasoning_items.clear()
            completed = _invoke_codex_cli(
                cli_path=cli_path,
                prompt=prompt,
                model=model,
                workdir=workdir,
                timeout_seconds=timeout_seconds,
                images=images,
                output_path=output_path,
                thread_id="",
                runtime=runtime,
                session_id=session_id,
                sandbox=sandbox,
                cancel_event=cancel_event,
                on_stdout_line=_handle_stdout_line if callable(on_thinking) else None,
            )
        output_text = ""
        if output_path.exists():
            output_text = output_path.read_text(encoding="utf-8").strip()
        thread_id = _parse_thread_id(completed.stdout)
        if session_id and thread_id:
            _save_codex_thread_id(
                session_id=session_id,
                model=model,
                workdir=workdir,
                thread_id=thread_id,
            )
        if completed.returncode != 0:
            detail = output_text or completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                detail or f"Codex CLI exited with code {completed.returncode}."
            )
        if output_text:
            return output_text
        fallback = completed.stdout.strip()
        if fallback:
            return fallback
        raise RuntimeError("Codex CLI returned an empty response.")


def _terminate_process_tree(
    proc: subprocess.Popen[Any], *, force: bool = False
) -> None:
    """Terminate a child process and its POSIX process group when started in a new session."""
    if os.name == "posix":
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(proc.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        if force:
            proc.kill()
        else:
            proc.terminate()
    except OSError:
        pass


def _build_codex_subprocess_env(*, runtime: str, session_id: str) -> Dict[str, str]:
    from annolid.core.agent.tools.shell_guard import build_sanitized_env

    env = build_sanitized_env(base_env=os.environ)
    for key, val in os.environ.items():
        upper = key.upper()
        if (
            upper in {"OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID"}
            or upper.startswith("CODEX_")
            or upper.startswith("AZURE_OPENAI_")
        ):
            env[key] = val
    if runtime == "acp":
        env["ANNOLID_AGENT_RUNTIME"] = "acp"
        env["ANNOLID_SHELL"] = "acp"
        env["OPENCLAW_SHELL"] = "acp"
        if session_id:
            env["ANNOLID_ACP_SESSION_ID"] = session_id
    return env


def _invoke_codex_cli(
    *,
    cli_path: str,
    prompt: str,
    model: str,
    workdir: str,
    timeout_seconds: float,
    images: Sequence[str],
    output_path: Path,
    thread_id: str,
    runtime: str,
    session_id: str,
    sandbox: str,
    cancel_event: Optional[ThreadEvent],
    on_stdout_line: Optional[Callable[[str], None]] = None,
) -> subprocess.CompletedProcess[str]:
    env = _build_codex_subprocess_env(runtime=runtime, session_id=session_id)
    if thread_id:
        cmd = [
            cli_path,
            "exec",
            "resume",
            thread_id,
            "-",
            "--model",
            model,
            "--skip-git-repo-check",
            "--sandbox",
            sandbox,
            "--json",
            "--color",
            "never",
            "--output-last-message",
            str(output_path),
        ]
    else:
        cmd = [
            cli_path,
            "exec",
            "-",
            "--model",
            model,
            "--skip-git-repo-check",
            "--sandbox",
            sandbox,
            "--json",
            "--color",
            "never",
            "--output-last-message",
            str(output_path),
        ]
    for image_path in images:
        cmd.extend(["--image", image_path])
    popen_kwargs: Dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(  # noqa: S603 - executable is resolved with shutil.which
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=workdir,
        env=env,
        **popen_kwargs,
    )
    try:
        stdout, stderr = _communicate_with_cancel(
            proc,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
            agent_label="Codex CLI",
            on_stdout_line=on_stdout_line,
        )
    except Exception:
        if proc.poll() is None:
            _terminate_process_tree(proc, force=True)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        raise
    return subprocess.CompletedProcess(
        cmd, proc.returncode, stdout=stdout, stderr=stderr
    )


def _drain_text_stream_capped(
    stream: Any,
    *,
    max_chars: int,
    out_parts: List[str],
    overflow_counter: List[int],
    on_line: Optional[Callable[[str], None]] = None,
) -> None:
    """Drain a text pipe to EOF while retaining at most ``max_chars`` in memory."""
    if stream is None:
        return
    kept = 0
    chunk_size = 4096 if callable(on_line) else 16384
    line_buf = ""
    try:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            if callable(on_line):
                line_buf += chunk
                while "\n" in line_buf:
                    line, line_buf = line_buf.split("\n", 1)
                    try:
                        on_line(line)
                    except Exception as exc:
                        logger.debug("Codex CLI stdout line callback failed: %s", exc)
            remaining = max_chars - kept
            if remaining > 0:
                piece = chunk[:remaining]
                out_parts.append(piece)
                kept += len(piece)
                if len(chunk) > remaining:
                    overflow_counter[0] += len(chunk) - remaining
            else:
                overflow_counter[0] += len(chunk)
        if callable(on_line) and line_buf.strip():
            try:
                on_line(line_buf)
            except Exception as exc:
                logger.debug("Codex CLI stdout tail callback failed: %s", exc)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _communicate_with_cancel(
    proc: subprocess.Popen[str],
    *,
    prompt: str,
    timeout_seconds: float,
    cancel_event: Optional[ThreadEvent],
    agent_label: str = "Codex CLI",
    max_stdout_chars: int = 2 * 1024 * 1024,
    max_stderr_chars: int = 256 * 1024,
    on_stdout_line: Optional[Callable[[str], None]] = None,
    on_tick: Optional[Callable[[], None]] = None,
) -> tuple[str, str]:
    """Stream-drain stdout/stderr with hard memory caps, cancel support, and process-group cleanup."""
    stdout_parts: List[str] = []
    stderr_parts: List[str] = []
    stdout_overflow = [0]
    stderr_overflow = [0]

    stdout_thread = Thread(
        target=_drain_text_stream_capped,
        kwargs={
            "stream": proc.stdout,
            "max_chars": max(1024, int(max_stdout_chars)),
            "out_parts": stdout_parts,
            "overflow_counter": stdout_overflow,
            "on_line": on_stdout_line,
        },
        daemon=True,
    )
    stderr_thread = Thread(
        target=_drain_text_stream_capped,
        kwargs={
            "stream": proc.stderr,
            "max_chars": max(1024, int(max_stderr_chars)),
            "out_parts": stderr_parts,
            "overflow_counter": stderr_overflow,
        },
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()

    stdin_thread: Optional[Thread] = None
    if proc.stdin is not None:

        def _write_stdin() -> None:
            try:
                if prompt:
                    proc.stdin.write(prompt)  # type: ignore[union-attr]
                    proc.stdin.flush()  # type: ignore[union-attr]
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()  # type: ignore[union-attr]
                except OSError:
                    pass

        stdin_thread = Thread(target=_write_stdin, daemon=True)
        stdin_thread.start()

    def _collect_streams() -> tuple[str, str]:
        stdout_thread.join(timeout=2.0)
        stderr_thread.join(timeout=2.0)
        if stdin_thread is not None:
            stdin_thread.join(timeout=0.5)
        out_str = "".join(stdout_parts)
        err_str = "".join(stderr_parts)
        if stdout_overflow[0] > 0:
            out_str += (
                f"\n...[stdout capped at {max_stdout_chars} chars; "
                f"discarded {stdout_overflow[0]} extra chars]"
            )
        if stderr_overflow[0] > 0:
            err_str += (
                f"\n...[stderr capped at {max_stderr_chars} chars; "
                f"discarded {stderr_overflow[0]} extra chars]"
            )
        return out_str, err_str

    deadline_ts = (
        (time.monotonic() + float(timeout_seconds)) if timeout_seconds > 0 else None
    )
    last_tick_at = 0.0
    while True:
        now_mono = time.monotonic()
        if callable(on_tick) and (now_mono - last_tick_at) >= 0.5:
            last_tick_at = now_mono
            try:
                on_tick()
            except Exception as exc:
                logger.debug("%s on_tick callback failed: %s", agent_label, exc)
        if cancel_event is not None and cancel_event.is_set():
            _terminate_process_tree(proc, force=False)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                _terminate_process_tree(proc, force=True)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            _collect_streams()
            raise RuntimeError(f"{agent_label} request cancelled.")
        slice_timeout = 0.05
        if deadline_ts is not None:
            remaining = deadline_ts - time.monotonic()
            if remaining <= 0:
                _terminate_process_tree(proc, force=True)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                out_str, err_str = _collect_streams()
                raise subprocess.TimeoutExpired(
                    proc.args, timeout_seconds, out_str, err_str
                )
            slice_timeout = min(slice_timeout, max(0.01, remaining))
        try:
            proc.wait(timeout=slice_timeout)
            return _collect_streams()
        except subprocess.TimeoutExpired:
            continue


def _strip_model_prefix(model: str) -> str:
    raw = str(model or "").strip()
    lowered = raw.lower()
    for prefix in ("codex-cli/", "codex_cli/"):
        if lowered.startswith(prefix):
            return raw[len(prefix) :]
    return raw


def _normalize_sandbox(value: Any) -> str:
    raw = str(value or "").strip().lower().replace("_", "-")
    if raw in {"readonly", "read"}:
        raw = "read-only"
    if raw in {"write", "workspace"}:
        raw = "workspace-write"
    if raw not in _ALLOWED_CODEX_CLI_SANDBOXES:
        return DEFAULT_CODEX_CLI_SANDBOX
    return raw


def _render_prompt(
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    sandbox: str = DEFAULT_CODEX_CLI_SANDBOX,
) -> str:
    sandbox = _normalize_sandbox(sandbox)
    sections: List[str] = [
        "You are running inside Annolid's Codex CLI runtime.",
        "Respond with the final answer only.",
    ]
    if sandbox == "workspace-write":
        sections.append(
            "You may inspect and edit files in the configured workspace when the user asks for coding changes."
        )
        sections.append(
            "Preserve Annolid data integrity: keep changes scoped, avoid secrets, and report validation actually run."
        )
    else:
        sections.append(
            "Do not run shell commands, edit files, or depend on external tools in this mode."
        )
    if tools:
        sections.append(
            "Annolid tools are unavailable in this runtime; answer from the provided context only."
        )

    for message in messages:
        role = str(message.get("role") or "user").strip().upper()
        text = _message_text(message.get("content"))
        if not text:
            continue
        sections.append(f"{role}:\n{text}")
    return "\n\n".join(sections).strip()


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            if item_type in {"text", "input_text", "output_text"}:
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return ""


def _extract_latest_user_images(messages: Sequence[Dict[str, Any]]) -> List[str]:
    for message in reversed(messages):
        if str(message.get("role") or "").strip().lower() != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            return []
        images: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            image_path = str(item.get("image_path") or "").strip()
            if image_path and os.path.exists(image_path):
                images.append(image_path)
        return images
    return []


def _session_map_key(*, session_id: str, model: str, workdir: str) -> str:
    return f"{session_id}::{Path(workdir).resolve()}::{model}"


def _load_codex_thread_id(*, session_id: str, model: str, workdir: str) -> str:
    if not session_id:
        return ""
    data = _read_session_map()
    value = data.get(
        _session_map_key(session_id=session_id, model=model, workdir=workdir)
    )
    return str(value or "").strip()


def _save_codex_thread_id(
    *, session_id: str, model: str, workdir: str, thread_id: str
) -> None:
    if not session_id or not thread_id:
        return
    with _CODEX_CLI_SESSION_LOCK:
        data = _read_session_map_unlocked()
        data[_session_map_key(session_id=session_id, model=model, workdir=workdir)] = (
            thread_id
        )
        _write_session_map_unlocked(data)


def _delete_codex_thread_id(*, session_id: str, model: str, workdir: str) -> None:
    if not session_id:
        return
    with _CODEX_CLI_SESSION_LOCK:
        data = _read_session_map_unlocked()
        data.pop(
            _session_map_key(session_id=session_id, model=model, workdir=workdir), None
        )
        _write_session_map_unlocked(data)


def _read_session_map() -> Dict[str, str]:
    with _CODEX_CLI_SESSION_LOCK:
        return _read_session_map_unlocked()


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
    out: Dict[str, str] = {}
    for key, value in data.items():
        text_key = str(key or "").strip()
        text_value = str(value or "").strip()
        if text_key and text_value:
            out[text_key] = text_value
    return out


def _write_session_map_unlocked(data: Dict[str, str]) -> None:
    session_file = _session_file_path()
    atomic_write_json(
        session_file,
        data,
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        mode=0o600,
    )


def _extract_codex_cli_reasoning_delta(
    raw_line: str,
    *,
    seen_item_texts: Dict[str, str],
) -> str:
    """Extract incremental reasoning text from a single ``codex exec --json`` line."""
    line = str(raw_line or "").strip()
    if not line.startswith("{"):
        return ""
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""

    ev_type = str(payload.get("type") or "").strip().lower()
    if ev_type in {
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning.delta",
        "reasoning.delta",
    }:
        return str(payload.get("delta") or payload.get("text") or "")

    if ev_type in {"item.added", "item.updated", "item.completed"}:
        item = payload.get("item")
        if not isinstance(item, dict):
            return ""
        item_type = str(item.get("type") or "").strip().lower()
        if item_type not in {"reasoning", "thinking"}:
            return ""
        text = str(item.get("text") or "")
        if not text:
            summary = item.get("summary")
            if isinstance(summary, str):
                text = summary
            elif isinstance(summary, list):
                parts: List[str] = []
                for part in summary:
                    if isinstance(part, str) and part:
                        parts.append(part)
                    elif isinstance(part, dict):
                        val = str(part.get("text") or part.get("summary") or "")
                        if val:
                            parts.append(val)
                text = "\n".join(parts)
        if not text:
            return ""
        item_id = str(item.get("id") or f"item_{len(seen_item_texts)}")
        prev = seen_item_texts.get(item_id, "")
        if text == prev:
            return ""
        seen_item_texts[item_id] = text
        if prev and text.startswith(prev):
            return text[len(prev) :]
        prefix = (
            "\n\n"
            if (seen_item_texts and prev == "" and len(seen_item_texts) > 1)
            else ""
        )
        return prefix + text

    return ""


def _parse_thread_id(stdout: str) -> str:
    for raw_line in str(stdout or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            logger.debug("Ignoring malformed Codex CLI session event.")
            continue
        if str(payload.get("type") or "").strip() != "thread.started":
            continue
        thread_id = str(payload.get("thread_id") or "").strip()
        if thread_id:
            return thread_id
    return ""
