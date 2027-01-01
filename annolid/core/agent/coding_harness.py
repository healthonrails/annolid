from __future__ import annotations

import asyncio
import inspect
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Event as ThreadEvent, Lock as ThreadLock
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from annolid.core.agent.external_agents import (
    canonicalize_external_agent_name,
    default_model_for_external_agent,
    delete_external_session_id,
    pick_default_external_agent,
    run_external_agent_turn,
)
from annolid.core.agent.providers.codex_cli_provider import DEFAULT_CODEX_CLI_SANDBOX
from annolid.core.agent.session_manager import AgentSessionManager
from annolid.utils.llm_settings import default_settings

HarnessAnnounceCallback = Callable[[str, str, str, str, str], Awaitable[None] | None]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_MAX_ACTIVE_CODING_SESSIONS = 16
_ACTIVE_CODING_LOCK = ThreadLock()
_ACTIVE_CODING_SESSIONS: Dict[
    str, tuple["CodingHarnessManager", "CodingHarnessSession"]
] = {}


def list_active_coding_sessions() -> List[Dict[str, Any]]:
    """Return a snapshot of active/running external coding agent sessions."""
    with _ACTIVE_CODING_LOCK:
        items = list(_ACTIVE_CODING_SESSIONS.items())
    rows: List[Dict[str, Any]] = []
    for sid, (_mgr, meta) in items:
        if meta.status not in {"running", "queued"} and meta.pending_messages <= 0:
            continue
        rows.append(
            {
                "session_id": sid,
                "label": meta.label,
                "provider": meta.provider,
                "status": meta.status,
                "sandbox": meta.sandbox,
                "workspace": meta.workspace,
                "turn_count": meta.turn_count,
                "pending_messages": meta.pending_messages,
                "updated_at": meta.updated_at,
            }
        )
    return rows


def cancel_active_coding_session(session_id: Optional[str] = None) -> List[str]:
    """Cooperatively signal cancellation for one or all active coding harness sessions."""
    target = str(session_id or "").strip()
    with _ACTIVE_CODING_LOCK:
        items = list(_ACTIVE_CODING_SESSIONS.items())
    cancelled: List[str] = []
    for sid, (_mgr, meta) in items:
        if target and sid != target:
            continue
        if meta.status in {"closed"}:
            continue
        meta.abort_requested = True
        if meta.active_cancel_event is not None:
            meta.active_cancel_event.set()
            cancelled.append(sid)
        elif meta.status == "running" or meta.pending_messages > 0:
            cancelled.append(sid)
    return cancelled


@dataclass
class CodingHarnessSession:
    session_id: str
    label: str
    provider: str
    model: str
    workspace: str
    sandbox: str
    origin_channel: str
    origin_chat_id: str
    status: str = "idle"
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    last_error: str = ""
    last_response: str = ""
    turn_count: int = 0
    aborted_turns: int = 0
    pending_messages: int = 0
    inbox: asyncio.Queue[Optional[str]] = field(default_factory=asyncio.Queue)
    worker_task: Optional[asyncio.Task[None]] = None
    close_requested: bool = False
    abort_requested: bool = False
    active_cancel_event: Optional[ThreadEvent] = None
    external_agents: Dict[str, Any] = field(default_factory=dict)
    extra_read_dirs: List[str] = field(default_factory=list)
    turn_timeout_s: float = 600.0
    state_event: asyncio.Event = field(default_factory=asyncio.Event)


class CodingHarnessManager:
    """ACP-style long-lived coding sessions backed by external CLI agents (Codex, Antigravity, Claude Code, Gemini CLI, OpenCode)."""

    def __init__(
        self,
        *,
        session_manager: Optional[AgentSessionManager] = None,
        announce_callback: Optional[HarnessAnnounceCallback] = None,
        invoke_turn: Optional[Callable[..., tuple[str, str]]] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._session_manager = session_manager or AgentSessionManager()
        self._announce_callback = announce_callback
        self._invoke_turn = invoke_turn or run_external_agent_turn
        self._settings = settings or default_settings()
        self._sessions: Dict[str, CodingHarnessSession] = {}
        self._lock = asyncio.Lock()

    def set_announce_callback(
        self, callback: Optional[HarnessAnnounceCallback]
    ) -> Optional[HarnessAnnounceCallback]:
        previous = self._announce_callback
        self._announce_callback = callback
        return previous

    def _custom_external_configs(self) -> Dict[str, Any]:
        raw = self._settings.get("external_agents")
        return dict(raw) if isinstance(raw, dict) else {}

    def _resolve_provider_and_model(
        self,
        provider: str,
        model: Optional[str],
        *,
        external_agents_override: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, str]:
        custom_configs = dict(self._custom_external_configs())
        if external_agents_override:
            custom_configs.update(external_agents_override)
        canonical = canonicalize_external_agent_name(
            provider or "codex_cli", custom_configs=custom_configs
        )
        if canonical == "auto":
            picked = pick_default_external_agent(custom_configs=custom_configs)
            if picked is not None:
                canonical = str(picked["name"])
        resolved_model = str(model or "").strip()
        if not resolved_model:
            resolved_model = default_model_for_external_agent(
                canonical, custom_configs=custom_configs
            )
        return canonical, resolved_model

    async def start_session(
        self,
        *,
        task: str,
        label: Optional[str] = None,
        provider: str = "codex_cli",
        model: Optional[str] = None,
        workspace: str = "",
        sandbox: str = DEFAULT_CODEX_CLI_SANDBOX,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
        external_agents: Optional[Dict[str, Any]] = None,
        extra_read_dirs: Sequence[str] = (),
        turn_timeout_s: Optional[float] = None,
    ) -> CodingHarnessSession:
        prompt = str(task or "").strip()
        if not prompt:
            raise ValueError("task cannot be empty")
        display_label = label or (prompt[:40] + ("..." if len(prompt) > 40 else ""))
        meta = await self.create_session(
            label=display_label,
            provider=provider,
            model=model,
            workspace=workspace,
            sandbox=sandbox,
            origin_channel=origin_channel,
            origin_chat_id=origin_chat_id,
            external_agents=external_agents,
            extra_read_dirs=extra_read_dirs,
            turn_timeout_s=turn_timeout_s,
        )
        meta.pending_messages += 1
        meta.updated_at = _now_iso()
        await meta.inbox.put(prompt)
        self._persist_meta(meta)
        return meta

    async def create_session(
        self,
        *,
        label: Optional[str] = None,
        provider: str = "codex_cli",
        model: Optional[str] = None,
        workspace: str = "",
        sandbox: str = DEFAULT_CODEX_CLI_SANDBOX,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
        external_agents: Optional[Dict[str, Any]] = None,
        extra_read_dirs: Sequence[str] = (),
        turn_timeout_s: Optional[float] = None,
    ) -> CodingHarnessSession:
        async with self._lock:
            open_sessions = [
                row for row in self._sessions.values() if row.status != "closed"
            ]
            if len(open_sessions) >= _MAX_ACTIVE_CODING_SESSIONS:
                raise RuntimeError(
                    f"Maximum active coding sessions ({_MAX_ACTIVE_CODING_SESSIONS}) reached. "
                    "Close an existing session before starting a new one."
                )
        workspace_path = str(Path(workspace or ".").expanduser().resolve())
        session_id = f"code_{uuid.uuid4().hex[:8]}"
        display_label = str(label or "ACP Session").strip() or "ACP Session"
        resolved_provider, resolved_model = self._resolve_provider_and_model(
            provider,
            model,
            external_agents_override=external_agents,
        )
        resolved_timeout = (
            max(10.0, min(3600.0, float(turn_timeout_s)))
            if turn_timeout_s is not None and float(turn_timeout_s) > 0
            else 600.0
        )
        meta = CodingHarnessSession(
            session_id=session_id,
            label=display_label,
            provider=resolved_provider,
            model=resolved_model,
            workspace=workspace_path,
            sandbox=_normalize_coding_sandbox(sandbox),
            origin_channel=origin_channel,
            origin_chat_id=origin_chat_id,
            status="idle",
            pending_messages=0,
            external_agents=dict(external_agents or {}),
            extra_read_dirs=[
                str(Path(d).expanduser().resolve())
                for d in (extra_read_dirs or ())
                if str(d or "").strip()
            ],
            turn_timeout_s=resolved_timeout,
        )
        meta.worker_task = asyncio.create_task(self._run_session(meta))
        async with self._lock:
            self._sessions[session_id] = meta
        with _ACTIVE_CODING_LOCK:
            _ACTIVE_CODING_SESSIONS[session_id] = (self, meta)
        self._persist_meta(meta)
        return meta

    async def start(
        self,
        *,
        task: str,
        label: Optional[str] = None,
        provider: str = "codex_cli",
        model: Optional[str] = None,
        workspace: str = "",
        sandbox: str = DEFAULT_CODEX_CLI_SANDBOX,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
        external_agents: Optional[Dict[str, Any]] = None,
    ) -> str:
        try:
            meta = await self.start_session(
                task=task,
                label=label,
                provider=provider,
                model=model,
                workspace=workspace,
                sandbox=sandbox,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
                external_agents=external_agents,
            )
        except ValueError as exc:
            return f"Error: {exc}"
        return (
            f"Coding harness [{meta.label}] started (id: {meta.session_id}, "
            f"provider: {meta.provider}, sandbox: {meta.sandbox})."
        )

    @staticmethod
    def _notify_state(meta: CodingHarnessSession) -> None:
        meta.state_event.set()

    async def wait_for_turn(
        self,
        session_id: str,
        *,
        min_turns: int = 1,
        timeout_s: float = 300.0,
    ) -> Dict[str, Any]:
        """Wait until a coding harness session finishes, aborts, closes, or hits timeout."""
        deadline = asyncio.get_running_loop().time() + max(0.5, float(timeout_s))
        initial_meta = self.get_session(session_id)
        initial_aborts = initial_meta.aborted_turns if initial_meta is not None else 0
        while True:
            meta = self.get_session(session_id)
            if meta is None:
                return {
                    "ok": False,
                    "error": "session_not_found",
                    "session_id": session_id,
                }
            meta.state_event.clear()
            if meta.status == "closed":
                payload = await self.poll(session_id, tail_messages=6)
                if meta.turn_count < int(min_turns):
                    payload["aborted"] = True
                return payload
            if meta.aborted_turns > initial_aborts and meta.status == "idle":
                payload = await self.poll(session_id, tail_messages=6)
                payload["aborted"] = True
                return payload
            if meta.status == "error" and meta.pending_messages == 0:
                return await self.poll(session_id, tail_messages=6)
            if (
                meta.status == "idle"
                and meta.pending_messages == 0
                and meta.turn_count >= int(min_turns)
            ):
                return await self.poll(session_id, tail_messages=6)
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                payload = await self.poll(session_id, tail_messages=6)
                payload["timed_out"] = True
                return payload
            try:
                await asyncio.wait_for(
                    meta.state_event.wait(),
                    timeout=min(0.25, remaining),
                )
            except asyncio.TimeoutError:
                continue

    async def send_message(self, session_id: str, message: str) -> bool:
        msg = str(message or "").strip()
        if not msg:
            return False
        async with self._lock:
            meta = self._sessions.get(str(session_id or "").strip())
        if meta is None or meta.close_requested:
            return False
        meta.pending_messages += 1
        meta.updated_at = _now_iso()
        self._persist_meta(meta)
        await meta.inbox.put(msg)
        return True

    def list_sessions(self) -> Dict[str, CodingHarnessSession]:
        return dict(self._sessions)

    def get_session(self, session_id: str) -> Optional[CodingHarnessSession]:
        return self._sessions.get(str(session_id or "").strip())

    def get_session_transcript(self, session_id: str) -> List[Dict[str, Any]]:
        session = self._session_manager.get_or_create(self._transcript_key(session_id))
        return [dict(m) for m in session.messages]

    async def poll(
        self,
        session_id: str,
        *,
        tail_messages: int = 6,
    ) -> Dict[str, Any]:
        meta = self.get_session(session_id)
        if meta is None:
            return {"ok": False, "error": "session_not_found", "session_id": session_id}
        transcript = self.get_session_transcript(session_id)
        tail = transcript[-max(1, int(tail_messages)) :]
        return {
            "ok": True,
            "session_id": meta.session_id,
            "label": meta.label,
            "status": meta.status,
            "provider": meta.provider,
            "model": meta.model,
            "workspace": meta.workspace,
            "sandbox": meta.sandbox,
            "turn_count": meta.turn_count,
            "pending_messages": meta.pending_messages,
            "last_response": meta.last_response,
            "last_error": meta.last_error,
            "close_requested": bool(meta.close_requested),
            "tail_messages": tail,
        }

    @staticmethod
    def _drain_pending_messages(meta: CodingHarnessSession) -> int:
        drained = 0
        while True:
            try:
                item = meta.inbox.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None:
                # Re-queue close sentinel so worker exits cleanly.
                meta.inbox.put_nowait(None)
                break
            drained += 1
        meta.pending_messages = max(0, meta.pending_messages - drained)
        return drained

    async def close(self, session_id: str) -> bool:
        meta = self.get_session(session_id)
        if meta is None:
            return False
        meta.close_requested = True
        self._drain_pending_messages(meta)
        if meta.active_cancel_event is not None:
            meta.active_cancel_event.set()
        meta.updated_at = _now_iso()
        self._persist_meta(meta)
        await meta.inbox.put(None)
        self._notify_state(meta)
        return True

    async def abort(self, session_id: str) -> bool:
        meta = self.get_session(session_id)
        if meta is None:
            return False
        drained = self._drain_pending_messages(meta)
        has_active = meta.active_cancel_event is not None
        if not has_active and drained == 0 and meta.status != "running":
            return False
        meta.abort_requested = True
        if meta.active_cancel_event is not None:
            meta.active_cancel_event.set()
        elif drained > 0:
            meta.aborted_turns += 1
        meta.updated_at = _now_iso()
        self._persist_meta(meta)
        self._notify_state(meta)
        return True

    async def _run_session(self, meta: CodingHarnessSession) -> None:
        while True:
            message = await meta.inbox.get()
            if message is None or meta.close_requested:
                meta.status = "closed"
                meta.pending_messages = 0
                meta.updated_at = _now_iso()
                self._persist_meta(meta)
                self._notify_state(meta)
                with _ACTIVE_CODING_LOCK:
                    _ACTIVE_CODING_SESSIONS.pop(meta.session_id, None)
                delete_external_session_id(
                    agent=meta.provider,
                    session_id=self._provider_session_id(meta.session_id),
                    workdir=meta.workspace,
                )
                async with self._lock:
                    closed_ids = [
                        sid
                        for sid, row in self._sessions.items()
                        if row.status == "closed" and sid != meta.session_id
                    ]
                    if len(closed_ids) > 128:
                        for stale_sid in closed_ids[:-128]:
                            self._sessions.pop(stale_sid, None)
                return

            meta.pending_messages = max(0, meta.pending_messages - 1)
            if meta.abort_requested:
                meta.abort_requested = False
                meta.aborted_turns += 1
                meta.status = "idle"
                meta.updated_at = _now_iso()
                self._persist_meta(meta)
                self._notify_state(meta)
                continue
            meta.status = "running"
            meta.updated_at = _now_iso()
            self._append_transcript(meta.session_id, role="user", content=message)
            self._persist_meta(meta)
            cancel_event = ThreadEvent()
            meta.active_cancel_event = cancel_event

            try:
                turn_settings = dict(self._settings)
                merged_external_agents = dict(self._custom_external_configs())
                if meta.external_agents:
                    merged_external_agents.update(meta.external_agents)
                if merged_external_agents:
                    turn_settings["external_agents"] = merged_external_agents
                provider_block = dict(turn_settings.get(meta.provider, {}) or {})
                if isinstance(provider_block, dict):
                    provider_block["sandbox"] = meta.sandbox
                    provider_block["workdir"] = meta.workspace
                    turn_settings[meta.provider] = provider_block
                invoke_kwargs = {
                    "prompt": message,
                    "image_path": "",
                    "model": meta.model,
                    "provider_name": meta.provider,
                    "settings": turn_settings,
                    "load_history_messages": lambda: self.get_session_transcript(
                        meta.session_id
                    ),
                    "session_id": self._provider_session_id(meta.session_id),
                    "runtime": "acp",
                    "timeout_s": float(meta.turn_timeout_s or 600.0),
                    "max_tokens": 4096,
                }
                try:
                    signature = inspect.signature(self._invoke_turn)
                except (TypeError, ValueError):
                    signature = None
                accepts_kwargs = bool(
                    signature is not None
                    and any(
                        param.kind == inspect.Parameter.VAR_KEYWORD
                        for param in signature.parameters.values()
                    )
                )
                if (
                    signature is None
                    or "workdir" in signature.parameters
                    or accepts_kwargs
                ):
                    invoke_kwargs["workdir"] = meta.workspace
                if meta.extra_read_dirs and (
                    signature is None
                    or "extra_read_dirs" in signature.parameters
                    or accepts_kwargs
                ):
                    invoke_kwargs["extra_read_dirs"] = list(meta.extra_read_dirs)
                if (
                    signature is None
                    or "cancel_event" in signature.parameters
                    or accepts_kwargs
                ):
                    invoke_kwargs["cancel_event"] = cancel_event
                _user_prompt, text = await asyncio.to_thread(
                    self._invoke_turn,
                    **invoke_kwargs,
                )
                meta.turn_count += 1
                meta.status = "idle"
                meta.last_error = ""
                meta.last_response = str(text or "").strip()
                self._append_transcript(
                    meta.session_id, role="assistant", content=meta.last_response
                )
                await self._announce(meta, meta.last_response)
            except Exception as exc:
                if cancel_event.is_set() or meta.abort_requested:
                    meta.abort_requested = False
                    meta.aborted_turns += 1
                    meta.status = "idle"
                    meta.last_error = ""
                    meta.last_response = ""
                else:
                    meta.status = "error"
                    meta.last_error = str(exc)
                    meta.last_response = ""
                    await self._announce(meta, meta.last_error)
            finally:
                meta.active_cancel_event = None
                meta.updated_at = _now_iso()
                self._persist_meta(meta)
                self._notify_state(meta)

    async def _announce(self, meta: CodingHarnessSession, text: str) -> None:
        if self._announce_callback is None:
            return
        result = self._announce_callback(
            meta.session_id,
            meta.status,
            meta.label,
            str(text or ""),
            f"{meta.origin_channel}:{meta.origin_chat_id}",
        )
        if asyncio.iscoroutine(result):
            await result

    def _append_transcript(self, session_id: str, *, role: str, content: str) -> None:
        session = self._session_manager.get_or_create(self._transcript_key(session_id))
        session.add_message({"role": role, "content": str(content or "").strip()})
        self._session_manager.save(session)

    def _persist_meta(self, meta: CodingHarnessSession) -> None:
        self._session_manager.update_session_metadata(
            self._transcript_key(meta.session_id),
            {
                "kind": "acp",
                "runtime": "acp",
                "harness_session_id": meta.session_id,
                "label": meta.label,
                "provider": meta.provider,
                "model": meta.model,
                "workspace": meta.workspace,
                "sandbox": meta.sandbox,
                "status": meta.status,
                "turn_count": meta.turn_count,
                "pending_messages": meta.pending_messages,
                "close_requested": bool(meta.close_requested),
                "last_error": meta.last_error,
                "updated_at": meta.updated_at,
            },
        )

    def cleanup_orphaned_sync(self) -> int:
        """Signal cancellation on active sessions and release global tracking on loop swap."""
        cleaned = 0
        for sid, meta in list(self._sessions.items()):
            meta.close_requested = True
            meta.abort_requested = True
            if meta.active_cancel_event is not None:
                meta.active_cancel_event.set()
            if meta.status != "closed":
                meta.status = "closed"
                cleaned += 1
            with _ACTIVE_CODING_LOCK:
                _ACTIVE_CODING_SESSIONS.pop(sid, None)
            delete_external_session_id(
                agent=meta.provider,
                session_id=self._provider_session_id(sid),
                workdir=meta.workspace,
            )
        return cleaned

    @staticmethod
    def _provider_session_id(session_id: str) -> str:
        return f"acp:{session_id}"

    @staticmethod
    def _transcript_key(session_id: str) -> str:
        return f"acp:{session_id}"


_HARNESS_MANAGER: Optional[CodingHarnessManager] = None
_HARNESS_MANAGER_LOOP_ID: Optional[int] = None


def _normalize_coding_sandbox(value: str) -> str:
    raw = str(value or "").strip().lower().replace("_", "-")
    if raw in {"readonly", "read"}:
        raw = "read-only"
    if raw in {"write", "workspace"}:
        raw = "workspace-write"
    if raw not in {"read-only", "workspace-write"}:
        return DEFAULT_CODEX_CLI_SANDBOX
    return raw


def get_coding_harness_manager() -> CodingHarnessManager:
    global _HARNESS_MANAGER, _HARNESS_MANAGER_LOOP_ID
    loop_id: Optional[int]
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = None
    if _HARNESS_MANAGER is None or (
        _HARNESS_MANAGER_LOOP_ID is not None
        and loop_id is not None
        and _HARNESS_MANAGER_LOOP_ID != loop_id
    ):
        if _HARNESS_MANAGER is not None:
            _HARNESS_MANAGER.cleanup_orphaned_sync()
        _HARNESS_MANAGER = CodingHarnessManager()
        _HARNESS_MANAGER_LOOP_ID = loop_id
    return _HARNESS_MANAGER
