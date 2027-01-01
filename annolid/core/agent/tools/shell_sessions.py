from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import logging
import os
import signal
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from annolid.core.agent.observability import emit_governance_event

from .function_base import FunctionTool
from .shell_guard import (
    DEFAULT_DENY_PATTERNS,
    build_sanitized_env,
    contains_unsafe_network_or_file_target,
    matches_deny_pattern,
    normalize_for_deny_scan,
)

logger = logging.getLogger(__name__)


@dataclass
class _ShellSession:
    session_id: str
    command: str
    cwd: str
    created_at: float
    process: asyncio.subprocess.Process
    status: str = "running"
    return_code: Optional[int] = None
    ended_at: Optional[float] = None
    output_lines: List[str] = field(default_factory=list)
    reader_tasks: List[asyncio.Task[Any]] = field(default_factory=list)
    waiter_task: Optional[asyncio.Task[Any]] = None
    timed_out: bool = False
    restrict_to_workspace: bool = False
    workspace_root: Optional[str] = None
    stdin_buffer: str = ""
    owner: str = "exec_start"


class ShellSessionManager:
    """In-memory shell session registry for background process control."""

    _READ_CHUNK_BYTES = 8192
    _MAX_LINE_CHARS = 16384
    _MAX_STDIN_BUFFER_CHARS = 65536

    def __init__(
        self, *, ttl_seconds: int = 3600, max_output_lines: int = 4000
    ) -> None:
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.max_output_lines = max(200, int(max_output_lines))
        self._sessions: Dict[str, _ShellSession] = {}
        self._lock = asyncio.Lock()
        self._deny_patterns: List[str] = list(DEFAULT_DENY_PATTERNS)

    @staticmethod
    def _normalize_for_deny_scan(command: str) -> str:
        return normalize_for_deny_scan(command)

    @staticmethod
    def _build_sanitized_env(workspace_root: Path | None = None) -> Dict[str, str]:
        return build_sanitized_env(workspace_root)

    def _guard_private_url_target(self, text: str) -> str | None:
        blocked, error = contains_unsafe_network_or_file_target(text)
        if not blocked:
            return None
        suffix = f": {error}" if error else ""
        return f"private_or_internal_url_target{suffix}"

    def _guard_command(self, command: str) -> str | None:
        raw_cmd = str(command or "").strip()
        cmd = raw_cmd.lower()
        normalized_cmd = self._normalize_for_deny_scan(raw_cmd).lower()
        if not cmd:
            return "empty_command"
        private_url_error = self._guard_private_url_target(raw_cmd)
        if private_url_error:
            return private_url_error
        if matches_deny_pattern(
            raw_cmd,
            self._deny_patterns,
            normalized_command=normalized_cmd,
        ):
            return "dangerous_command"
        return None

    async def _append_output(self, session_id: str, line: str) -> None:
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return
            sess.output_lines.append(str(line or ""))
            if len(sess.output_lines) > self.max_output_lines:
                overflow = len(sess.output_lines) - self.max_output_lines
                del sess.output_lines[:overflow]

    async def _emit_bounded_line(
        self,
        session_id: str,
        text: str,
        *,
        prefix: str = "",
    ) -> None:
        line_text = text.rstrip("\r")
        limit = self._MAX_LINE_CHARS
        while len(line_text) > limit:
            part = line_text[:limit]
            line_text = line_text[limit:]
            await self._append_output(session_id, f"{prefix}{part}" if prefix else part)
        await self._append_output(
            session_id, f"{prefix}{line_text}" if prefix else line_text
        )

    async def _read_stream(
        self,
        session_id: str,
        stream: Optional[asyncio.StreamReader],
        *,
        prefix: str = "",
    ) -> None:
        if stream is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        limit = self._MAX_LINE_CHARS
        try:
            while True:
                chunk = await stream.read(self._READ_CHUNK_BYTES)
                if not chunk:
                    break
                pending += decoder.decode(chunk, final=False)
                while "\n" in pending:
                    line_text, pending = pending.split("\n", 1)
                    await self._emit_bounded_line(session_id, line_text, prefix=prefix)
                while len(pending) >= limit:
                    part = pending[:limit]
                    pending = pending[limit:]
                    await self._append_output(
                        session_id, f"{prefix}{part}" if prefix else part
                    )
            pending += decoder.decode(b"", final=True)
            if pending:
                await self._emit_bounded_line(session_id, pending, prefix=prefix)
        except Exception as exc:
            await self._append_output(session_id, f"[stream-error] {exc}")

    async def _wait_for_exit(
        self, session_id: str, process: asyncio.subprocess.Process, timeout_s: float
    ) -> None:
        try:
            if timeout_s > 0:
                rc = await asyncio.wait_for(process.wait(), timeout=timeout_s)
            else:
                rc = await process.wait()
            async with self._lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return
                if sess.status == "killed":
                    sess.return_code = int(rc or 0)
                    sess.ended_at = time.time()
                    return
                sess.return_code = int(rc or 0)
                sess.status = "completed" if int(rc or 0) == 0 else "failed"
                sess.ended_at = time.time()
        except asyncio.TimeoutError:
            self._kill_process_group(process, session_id=session_id)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(process.wait(), timeout=2.0)
            async with self._lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return
                sess.timed_out = True
                sess.status = "timeout"
                sess.return_code = -9
                sess.ended_at = time.time()
        finally:
            async with self._lock:
                sess = self._sessions.get(session_id)
                if sess is not None:
                    tasks = list(sess.reader_tasks)
                else:
                    tasks = []
            for t in tasks:
                with contextlib.suppress(Exception):
                    await t

    async def start(
        self,
        *,
        command: str,
        cwd: str,
        timeout_s: float = 0.0,
        env: Optional[Dict[str, str]] = None,
        restrict_to_workspace: bool = False,
        workspace_root: Optional[str] = None,
        owner: str = "exec_start",
    ) -> _ShellSession:
        blocked = self._guard_command(command)
        if blocked:
            raise ValueError(blocked)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )
        session_id = f"sh_{uuid.uuid4().hex[:12]}"
        now = time.time()
        session = _ShellSession(
            session_id=session_id,
            command=command,
            cwd=cwd,
            created_at=now,
            process=proc,
            restrict_to_workspace=bool(restrict_to_workspace),
            workspace_root=(
                str(Path(workspace_root).expanduser().resolve())
                if workspace_root
                else None
            ),
            owner=str(owner or "exec_start").strip().lower() or "exec_start",
        )
        stdout_task = asyncio.create_task(self._read_stream(session_id, proc.stdout))
        stderr_task = asyncio.create_task(
            self._read_stream(session_id, proc.stderr, prefix="STDERR: ")
        )
        session.reader_tasks = [stdout_task, stderr_task]
        session.waiter_task = asyncio.create_task(
            self._wait_for_exit(session_id, proc, float(timeout_s))
        )
        async with self._lock:
            self._sessions[session_id] = session
        emit_governance_event(
            event_type="shell",
            action="start",
            outcome="ok",
            actor="operator",
            details={
                "session_id": session_id,
                "cwd": cwd,
                "timeout_s": float(timeout_s),
            },
        )
        return session

    async def cleanup_expired(self) -> int:
        now = time.time()
        removed = 0
        async with self._lock:
            stale_ids = []
            for sid, sess in self._sessions.items():
                if sess.status == "running":
                    continue
                ended_at = float(sess.ended_at or sess.created_at)
                if now - ended_at >= self.ttl_seconds:
                    stale_ids.append(sid)
            for sid in stale_ids:
                self._sessions.pop(sid, None)
                removed += 1
        return removed

    async def list_sessions(
        self, *, allowed_owners: Optional[Sequence[str]] = None
    ) -> List[Dict[str, Any]]:
        await self.cleanup_expired()
        owner_filter = (
            frozenset(str(o).strip().lower() for o in allowed_owners if str(o).strip())
            if allowed_owners is not None
            else None
        )
        async with self._lock:
            rows = []
            for sid, sess in self._sessions.items():
                if owner_filter is not None and sess.owner not in owner_filter:
                    continue
                rows.append(
                    {
                        "session_id": sid,
                        "status": sess.status,
                        "return_code": sess.return_code,
                        "created_at": sess.created_at,
                        "ended_at": sess.ended_at,
                        "command": sess.command,
                        "cwd": sess.cwd,
                        "output_lines": len(sess.output_lines),
                        "owner": sess.owner,
                    }
                )
            return sorted(rows, key=lambda r: float(r["created_at"]), reverse=True)

    async def get_session_owner(self, session_id: str) -> Optional[str]:
        async with self._lock:
            sess = self._sessions.get(session_id)
            return sess.owner if sess is not None else None

    async def poll(self, session_id: str, *, wait_ms: int = 0) -> Dict[str, Any]:
        await self.cleanup_expired()
        async with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            return {"ok": False, "error": "session_not_found", "session_id": session_id}
        wait_s = max(0.0, float(wait_ms) / 1000.0)
        if wait_s > 0 and sess.waiter_task is not None and not sess.waiter_task.done():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(sess.waiter_task), timeout=wait_s)
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return {
                    "ok": False,
                    "error": "session_expired",
                    "session_id": session_id,
                }
            return {
                "ok": True,
                "session_id": session_id,
                "status": sess.status,
                "running": sess.status == "running",
                "return_code": sess.return_code,
                "timed_out": bool(sess.timed_out),
                "created_at": sess.created_at,
                "ended_at": sess.ended_at,
            }

    async def log(self, session_id: str, *, tail_lines: int = 200) -> Dict[str, Any]:
        await self.cleanup_expired()
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return {
                    "ok": False,
                    "error": "session_not_found",
                    "session_id": session_id,
                }
            tail = max(1, int(tail_lines))
            lines = list(sess.output_lines[-tail:])
            return {
                "ok": True,
                "session_id": session_id,
                "status": sess.status,
                "tail_lines": tail,
                "lines": lines,
                "text": "\n".join(lines),
            }

    def _guard_stdin_text(
        self,
        text: str,
        *,
        sess: _ShellSession,
    ) -> str | None:
        private_url_error = self._guard_private_url_target(text)
        if private_url_error:
            return private_url_error
        normalized_payload = self._normalize_for_deny_scan(text).lower()
        if matches_deny_pattern(
            text,
            self._deny_patterns,
            normalized_command=normalized_payload,
        ):
            return "Command input blocked by safety guard (dangerous pattern detected)"
        if sess.restrict_to_workspace:
            from .shell import ExecTool

            ws_root = sess.workspace_root or sess.cwd
            workspace_guard = ExecTool(
                working_dir=ws_root,
                restrict_to_workspace=True,
            )._guard_command(text, sess.cwd)
            if workspace_guard:
                return workspace_guard
        return None

    async def write(
        self,
        session_id: str,
        *,
        text: str,
        submit: bool = False,
    ) -> Dict[str, Any]:
        incoming = str(text or "")
        if submit:
            incoming += "\n"
        to_send = ""
        async with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return {
                    "ok": False,
                    "error": "session_not_found",
                    "session_id": session_id,
                }
            if sess.status != "running":
                return {
                    "ok": False,
                    "error": "session_not_running",
                    "session_id": session_id,
                    "status": sess.status,
                }
            if sess.process.stdin is None:
                return {
                    "ok": False,
                    "error": "stdin_unavailable",
                    "session_id": session_id,
                }
            combined = sess.stdin_buffer + incoming
            if len(combined) > self._MAX_STDIN_BUFFER_CHARS:
                sess.stdin_buffer = ""
                return {
                    "ok": False,
                    "error": "Command input blocked by safety guard (stdin buffer limit exceeded)",
                    "session_id": session_id,
                }
            guard_err = self._guard_stdin_text(combined, sess=sess)
            if guard_err:
                sess.stdin_buffer = ""
                return {
                    "ok": False,
                    "error": guard_err,
                    "session_id": session_id,
                }
            # Buffer partial input until a newline/carriage-return arrives so
            # split payloads (e.g. "rm " + "-rf /\n") are validated in full
            # before any bytes reach the child process stdin.
            last_nl = max(combined.rfind("\n"), combined.rfind("\r"))
            if last_nl == -1:
                sess.stdin_buffer = combined
                return {
                    "ok": True,
                    "session_id": session_id,
                    "bytes": 0,
                    "buffered": True,
                }
            to_send = combined[: last_nl + 1]
            sess.stdin_buffer = combined[last_nl + 1 :]
        try:
            encoded = to_send.encode("utf-8")
            sess.process.stdin.write(encoded)
            await sess.process.stdin.drain()
            return {
                "ok": True,
                "session_id": session_id,
                "bytes": len(encoded),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "session_id": session_id}

    def terminate_all_sync(self) -> int:
        """Synchronously kill any still-running subprocesses owned by this manager."""
        killed = 0
        now = time.time()
        for sid, sess in list(self._sessions.items()):
            if sess.status == "running" or sess.process.returncode is None:
                self._kill_process_group(sess.process, session_id=sid)
                sess.status = "killed"
                sess.return_code = (
                    int(sess.process.returncode)
                    if sess.process.returncode is not None
                    else -9
                )
                sess.ended_at = now
                killed += 1
            for task in list(sess.reader_tasks):
                with contextlib.suppress(Exception):
                    if not task.done():
                        task.cancel()
            if sess.waiter_task is not None:
                with contextlib.suppress(Exception):
                    if not sess.waiter_task.done():
                        sess.waiter_task.cancel()
        self._sessions.clear()
        return killed

    @staticmethod
    def _kill_process_group(
        process: asyncio.subprocess.Process,
        *,
        session_id: str,
        sig: int | None = None,
    ) -> None:
        if os.name != "nt" and getattr(process, "pid", None):
            target_sig = signal.SIGKILL if sig is None else sig
            try:
                os.killpg(int(process.pid), target_sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            if sig == getattr(signal, "SIGTERM", None):
                process.terminate()
            else:
                process.kill()
        except (OSError, RuntimeError):
            logger.debug(
                "Failed to signal shell session %s",
                session_id,
                exc_info=True,
            )

    async def kill(self, session_id: str) -> Dict[str, Any]:
        async with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            return {"ok": False, "error": "session_not_found", "session_id": session_id}
        if sess.status != "running":
            return {
                "ok": True,
                "session_id": session_id,
                "status": sess.status,
                "already_stopped": True,
            }
        try:
            self._kill_process_group(
                sess.process,
                session_id=session_id,
                sig=getattr(signal, "SIGTERM", None),
            )
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(sess.process.wait(), timeout=1.5)
            if sess.process.returncode is None:
                self._kill_process_group(sess.process, session_id=session_id)
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(sess.process.wait(), timeout=2.0)
            async with self._lock:
                live = self._sessions.get(session_id)
                if live is not None:
                    live.status = "killed"
                    live.return_code = (
                        int(sess.process.returncode)
                        if sess.process.returncode is not None
                        else -9
                    )
                    live.ended_at = time.time()
            emit_governance_event(
                event_type="shell",
                action="kill",
                outcome="ok",
                actor="operator",
                details={"session_id": session_id},
            )
            return {"ok": True, "session_id": session_id, "status": "killed"}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "session_id": session_id}


_SESSION_MANAGER: Optional[ShellSessionManager] = None
_SESSION_MANAGER_LOOP_ID: Optional[int] = None
_MANAGERS_BY_LOOP: Dict[
    int, tuple[weakref.ref[asyncio.AbstractEventLoop], ShellSessionManager]
] = {}


def _reap_dead_loop_managers() -> None:
    for loop_key, (loop_ref, mgr) in list(_MANAGERS_BY_LOOP.items()):
        loop_obj = loop_ref()
        if loop_obj is None or loop_obj.is_closed():
            _MANAGERS_BY_LOOP.pop(loop_key, None)
            with contextlib.suppress(Exception):
                mgr.terminate_all_sync()


def get_shell_session_manager() -> ShellSessionManager:
    global _SESSION_MANAGER, _SESSION_MANAGER_LOOP_ID
    _reap_dead_loop_managers()
    running_loop: Optional[asyncio.AbstractEventLoop]
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None

    if running_loop is None:
        if _SESSION_MANAGER is None:
            _SESSION_MANAGER = ShellSessionManager()
            _SESSION_MANAGER_LOOP_ID = None
        return _SESSION_MANAGER

    loop_id = id(running_loop)
    existing = _MANAGERS_BY_LOOP.get(loop_id)
    if existing is not None:
        loop_ref, mgr = existing
        if loop_ref() is running_loop and not running_loop.is_closed():
            _SESSION_MANAGER = mgr
            _SESSION_MANAGER_LOOP_ID = loop_id
            return mgr
        _MANAGERS_BY_LOOP.pop(loop_id, None)
        with contextlib.suppress(Exception):
            mgr.terminate_all_sync()

    # If a previous standalone/non-tracked manager was active for another loop,
    # terminate any orphaned processes when swapping the global reference.
    if (
        _SESSION_MANAGER is not None
        and _SESSION_MANAGER_LOOP_ID is not None
        and _SESSION_MANAGER_LOOP_ID != loop_id
        and _SESSION_MANAGER_LOOP_ID not in _MANAGERS_BY_LOOP
    ):
        with contextlib.suppress(Exception):
            _SESSION_MANAGER.terminate_all_sync()

    mgr = ShellSessionManager()
    _MANAGERS_BY_LOOP[loop_id] = (weakref.ref(running_loop), mgr)
    _SESSION_MANAGER = mgr
    _SESSION_MANAGER_LOOP_ID = loop_id
    return mgr


class ExecStartTool(FunctionTool):
    def __init__(
        self,
        *,
        allowed_dir: Path | str | None = None,
        restrict_to_workspace: bool = False,
    ) -> None:
        self._allowed_dir = (
            Path(allowed_dir).expanduser().resolve()
            if allowed_dir is not None
            else None
        )
        self._restrict_to_workspace = bool(restrict_to_workspace)

    @property
    def name(self) -> str:
        return "exec_start"

    @property
    def description(self) -> str:
        return (
            "Start a shell command as a managed session. Supports background mode "
            "with session_id for later poll/log/write/kill operations."
        )

    @property
    def parameters(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_dir": {"type": "string"},
                "background": {"type": "boolean"},
                "timeout_s": {"type": "number", "minimum": 0.0, "maximum": 86400.0},
                "pty": {"type": "boolean"},
            },
            "required": ["command"],
        }

    async def execute(
        self,
        command: str,
        working_dir: str = "",
        background: bool = True,
        timeout_s: float = 0.0,
        pty: bool = False,
    ) -> str:
        manager = get_shell_session_manager()
        cmd = str(command or "").strip()
        if not cmd:
            return json.dumps(
                {"ok": False, "error": "empty_command"},
                ensure_ascii=False,
            )
        raw_cwd = str(working_dir or "").strip()
        if raw_cwd:
            cand = Path(raw_cwd).expanduser()
            if not cand.is_absolute() and self._allowed_dir is not None:
                cwd_path = (self._allowed_dir / cand).resolve()
            else:
                cwd_path = cand.resolve()
        elif self._allowed_dir is not None:
            cwd_path = self._allowed_dir
        else:
            cwd_path = Path.cwd().resolve()
        if self._restrict_to_workspace and self._allowed_dir is not None:
            if cwd_path != self._allowed_dir and not cwd_path.is_relative_to(
                self._allowed_dir
            ):
                return json.dumps(
                    {
                        "ok": False,
                        "error": "working_dir_outside_workspace",
                        "working_dir": str(cwd_path),
                    },
                    ensure_ascii=False,
                )
            from .shell import ExecTool

            workspace_guard = ExecTool(
                working_dir=str(self._allowed_dir),
                restrict_to_workspace=True,
            )._guard_command(cmd, str(cwd_path))
            if workspace_guard:
                return json.dumps(
                    {"ok": False, "error": workspace_guard},
                    ensure_ascii=False,
                )
        if not cwd_path.exists() or not cwd_path.is_dir():
            return json.dumps(
                {
                    "ok": False,
                    "error": "invalid_working_dir",
                    "working_dir": str(cwd_path),
                },
                ensure_ascii=False,
            )
        if self._restrict_to_workspace and self._allowed_dir is not None:
            env = build_sanitized_env(self._allowed_dir)
        else:
            env = build_sanitized_env(None)
        try:
            session = await manager.start(
                command=cmd,
                cwd=str(cwd_path),
                timeout_s=max(0.0, float(timeout_s)),
                env=env,
                restrict_to_workspace=self._restrict_to_workspace,
                workspace_root=(
                    str(self._allowed_dir) if self._allowed_dir is not None else None
                ),
                owner="exec_start",
            )
        except ValueError as exc:
            return json.dumps(
                {"ok": False, "error": str(exc)},
                ensure_ascii=False,
            )
        payload: Dict[str, Any] = {
            "ok": True,
            "session_id": session.session_id,
            "background": bool(background),
            "pty_requested": bool(pty),
            "pty_supported": False,
            "cwd": str(cwd_path),
        }
        if not background:
            # Wait for completion and return output in one response; terminate on cancel.
            try:
                while True:
                    polled = await manager.poll(session.session_id, wait_ms=50)
                    if not bool(polled.get("ok", False)):
                        break
                    if not bool(polled.get("running", False)):
                        break
            except asyncio.CancelledError:
                await manager.kill(session.session_id)
                raise
            log = await manager.log(session.session_id, tail_lines=400)
            polled = await manager.poll(session.session_id)
            payload.update(
                {
                    "status": polled.get("status"),
                    "return_code": polled.get("return_code"),
                    "output": log.get("text", ""),
                }
            )
        return json.dumps(payload, ensure_ascii=False)


class ExecProcessTool(FunctionTool):
    def __init__(
        self,
        *,
        tool_name: str = "exec_process",
        allow_write: bool = True,
        allowed_owners: Sequence[str] | None = None,
    ) -> None:
        self._tool_name = str(tool_name or "exec_process").strip() or "exec_process"
        self._allow_write = bool(allow_write)
        self._allowed_owners = (
            frozenset(
                str(owner).strip().lower()
                for owner in allowed_owners
                if str(owner).strip()
            )
            if allowed_owners is not None
            else None
        )

    @property
    def name(self) -> str:
        if self._tool_name == "exec_process":
            return "exec_process"
        if self._tool_name == "annolid_job_process":
            return "annolid_job_process"
        return self._tool_name

    @property
    def description(self) -> str:
        if not self._allow_write:
            return (
                "Inspect and stop managed background training/evaluation sessions: "
                "list, poll, log, and kill (interactive stdin writes disabled)."
            )
        return "Manage shell execution sessions: list, poll, log, write, and kill."

    @property
    def parameters(self) -> Dict[str, Any]:
        actions = (
            ["list", "poll", "log", "write", "submit", "kill"]
            if self._allow_write
            else ["list", "poll", "log", "kill"]
        )
        props: Dict[str, Any] = {
            "action": {
                "type": "string",
                "enum": actions,
            },
            "session_id": {"type": "string"},
            "wait_ms": {"type": "integer", "minimum": 0, "maximum": 60000},
            "tail_lines": {"type": "integer", "minimum": 1, "maximum": 2000},
        }
        if self._allow_write:
            props["text"] = {"type": "string"}
            props["submit"] = {"type": "boolean"}
        return {
            "type": "object",
            "properties": props,
            "required": ["action"],
        }

    async def execute(
        self,
        action: str,
        session_id: str = "",
        wait_ms: int = 0,
        tail_lines: int = 200,
        text: str = "",
        submit: bool = False,
    ) -> str:
        manager = get_shell_session_manager()
        act = str(action or "").strip().lower()
        if not self._allow_write and act in {"write", "submit"}:
            return json.dumps(
                {
                    "ok": False,
                    "error": "write_disabled_in_workspace_mode",
                    "action": act,
                },
                ensure_ascii=False,
            )
        if act == "list":
            rows = await manager.list_sessions(allowed_owners=self._allowed_owners)
            return json.dumps({"ok": True, "sessions": rows}, ensure_ascii=False)
        sid = str(session_id or "").strip()
        if self._allowed_owners is not None and act in {
            "poll",
            "log",
            "write",
            "submit",
            "kill",
        }:
            owner = await manager.get_session_owner(sid)
            if owner is None:
                return json.dumps(
                    {"ok": False, "error": "session_not_found", "session_id": sid},
                    ensure_ascii=False,
                )
            if owner not in self._allowed_owners:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "session_not_accessible",
                        "session_id": sid,
                    },
                    ensure_ascii=False,
                )
        if act == "poll":
            payload = await manager.poll(
                sid,
                wait_ms=max(0, int(wait_ms)),
            )
            return json.dumps(payload, ensure_ascii=False)
        if act == "log":
            payload = await manager.log(
                sid,
                tail_lines=max(1, int(tail_lines)),
            )
            return json.dumps(payload, ensure_ascii=False)
        if act == "write":
            payload = await manager.write(
                sid,
                text=str(text or ""),
                submit=bool(submit),
            )
            return json.dumps(payload, ensure_ascii=False)
        if act == "submit":
            payload = await manager.write(
                sid,
                text=str(text or ""),
                submit=True,
            )
            return json.dumps(payload, ensure_ascii=False)
        if act == "kill":
            payload = await manager.kill(sid)
            return json.dumps(payload, ensure_ascii=False)
        return json.dumps({"ok": False, "error": "unsupported_action"})


__all__ = [
    "ShellSessionManager",
    "get_shell_session_manager",
    "ExecStartTool",
    "ExecProcessTool",
]
