from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional, Sequence

from annolid.core.agent.coding_harness import (
    CodingHarnessManager,
    get_coding_harness_manager,
)
from annolid.core.agent.external_agents import (
    BUILTIN_EXTERNAL_AGENTS,
    canonicalize_external_agent_name,
    discover_external_agents,
    is_allowed_external_agent,
    pick_default_external_agent,
)

from .common import (
    _is_within_root,
    _normalize_allowed_read_roots,
    _resolve_read_path,
    _resolve_write_path,
)
from .function_base import FunctionTool

MAX_DELEGATION_FILES = 32


def _validate_delegation_sandbox(raw_sandbox: str) -> str:
    cleaned = str(raw_sandbox or "read-only").strip().lower().replace("_", "-")
    if cleaned in {"", "read-only", "readonly"}:
        return "read-only"
    if cleaned in {"workspace-write", "write"}:
        return "workspace-write"
    raise ValueError(
        f"Unsupported sandbox mode {raw_sandbox!r}. Allowed values: 'read-only' or 'workspace-write'."
    )


def _session_within_allowed_roots(
    session_workspace: str,
    workspace_root: Optional[Path],
    allowed_read_roots: Sequence[Path] = (),
) -> bool:
    roots = list(allowed_read_roots)
    if workspace_root is not None:
        resolved_ws = workspace_root.expanduser().resolve()
        if resolved_ws not in roots:
            roots.insert(0, resolved_ws)
    if not roots:
        return True
    session_ws = Path(str(session_workspace or "")).expanduser().resolve()
    return any(_is_within_root(session_ws, root) for root in roots)


def _check_session_in_workspace(
    manager: CodingHarnessManager,
    session_id: str,
    workspace_root: Optional[Path],
    allowed_read_roots: Sequence[Path] = (),
) -> None:
    if workspace_root is None and not allowed_read_roots:
        return
    meta = manager.get_session(session_id)
    if meta is None:
        return
    if not _session_within_allowed_roots(
        meta.workspace, workspace_root, allowed_read_roots
    ):
        raise PermissionError(
            f"Coding session {session_id} belongs to a workspace outside allowed root ({workspace_root})."
        )


def _normalize_external_agents_cfg(
    raw: Optional[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(raw, Mapping):
        return out
    for key, val in raw.items():
        norm_key = str(key or "").strip().lower()
        if not norm_key:
            continue
        if isinstance(val, Mapping):
            out[norm_key] = dict(val)
        elif hasattr(val, "to_dict"):
            out[norm_key] = dict(val.to_dict())
    return out


def _resolve_delegation_workspace(
    raw_workspace: str,
    *,
    allowed_dir: Optional[Path],
    allowed_read_roots: Sequence[Path],
    sandbox: str,
) -> str:
    raw = str(raw_workspace or "").strip()
    if not raw:
        return str(Path(allowed_dir or Path.cwd()).expanduser().resolve())
    if allowed_dir is None:
        return str(Path(raw).expanduser().resolve())
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = allowed_dir / candidate
    if str(sandbox or "").strip().lower().replace("_", "-") in {
        "workspace-write",
        "write",
        "workspace",
    }:
        return str(_resolve_write_path(str(candidate), allowed_dir=allowed_dir))
    return str(
        _resolve_read_path(
            str(candidate),
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
    )


class DelegateToAgentTool(FunctionTool):
    """Delegate coding, research, debugging, or automation tasks to external agents (Codex, Antigravity, Claude Code, Gemini CLI, OpenCode)."""

    _ACTIONS: ClassVar[set[str]] = {
        "list_agents",
        "run",
        "send",
        "poll",
        "list_sessions",
        "abort",
        "close",
    }

    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
        external_agents_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )
        self._external_agents_cfg = _normalize_external_agents_cfg(external_agents_cfg)
        self._origin_channel = "cli"
        self._origin_chat_id = "direct"

    def set_context(self, channel: str, chat_id: str) -> None:
        self._origin_channel = channel
        self._origin_chat_id = chat_id

    @property
    def name(self) -> str:
        return "delegate_to_agent"

    @property
    def description(self) -> str:
        return (
            "Delegate tasks to external coding/AI agents such as OpenAI Codex (`codex`), "
            "Google Antigravity (`antigravity`/`agy`), Claude Code (`claude_code`), "
            "Gemini CLI (`gemini_cli`), or OpenCode (`opencode`). "
            "Use action='list_agents' to inspect which external agents are installed and ready, "
            "action='run' (with wait=true for inline results or wait=false for background sessions), "
            "and action='poll'/'send'/'list_sessions'/'abort'/'close' to control delegated sessions."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": sorted(self._ACTIONS),
                    "description": (
                        "Action: 'run' (delegate a task; default), 'list_agents' (discover installed agents), "
                        "'poll', 'send', 'list_sessions', 'abort', or 'close'."
                    ),
                },
                "agent": {
                    "type": "string",
                    "description": (
                        "Target external agent: 'auto' (pick first available), 'antigravity' (or 'agy'), "
                        "'codex' (or 'codex_cli'), 'claude_code' (or 'claude'), 'gemini_cli' (or 'gemini'), "
                        "'opencode', or a configured custom agent name."
                    ),
                },
                "task": {
                    "type": "string",
                    "description": "Self-contained task instructions for the delegated external agent (for action='run').",
                },
                "label": {"type": "string"},
                "model": {
                    "type": "string",
                    "description": "Optional model override for the target external agent.",
                },
                "workspace": {
                    "type": "string",
                    "description": "Workspace directory inside allowed roots for the delegated agent.",
                },
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional relevant file paths (validated inside allowed read roots) to include in the handoff brief.",
                },
                "sandbox": {
                    "type": "string",
                    "enum": ["read-only", "workspace-write"],
                    "description": "Sandbox policy: 'read-only' (safe default for reviews/analysis) or 'workspace-write' (for edits/fixes).",
                },
                "wait": {
                    "type": "boolean",
                    "description": "Wait for the delegated turn to complete and return the response directly (default false).",
                },
                "timeout_s": {
                    "type": "number",
                    "minimum": 5.0,
                    "maximum": 1800.0,
                    "description": "Maximum seconds to wait when wait=true (default 300).",
                },
                "session_id": {
                    "type": "string",
                    "description": "Delegated session ID for send/poll/abort/close.",
                },
                "message": {
                    "type": "string",
                    "description": "Follow-up instruction for action='send'.",
                },
                "tail_messages": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": [],
        }

    async def execute(
        self,
        action: str = "run",
        agent: str = "auto",
        task: str = "",
        label: str = "",
        model: str = "",
        workspace: str = "",
        files: Optional[list[str]] = None,
        sandbox: str = "read-only",
        wait: bool = False,
        timeout_s: float = 300.0,
        session_id: str = "",
        message: str = "",
        tail_messages: int = 6,
        **kwargs: Any,
    ) -> str:
        # Accept `provider` as a natural alias for `agent`.
        if (not agent or agent == "auto") and kwargs.get("provider"):
            agent = str(kwargs["provider"])
        action_name = str(action or "run").strip().lower()
        if action_name not in self._ACTIONS:
            return json.dumps(
                {
                    "ok": False,
                    "error": "Unsupported action. Use one of: "
                    + ", ".join(sorted(self._ACTIONS)),
                },
                ensure_ascii=False,
            )

        if action_name == "list_agents":
            agents = discover_external_agents(custom_configs=self._external_agents_cfg)
            available = [row["name"] for row in agents if row.get("available")]
            return json.dumps(
                {
                    "ok": True,
                    "available_agents": available,
                    "available_count": len(available),
                    "agents": agents,
                },
                ensure_ascii=False,
            )

        manager = self._manager or get_coding_harness_manager()

        if action_name == "list_sessions":
            rows = []
            for sid, meta in manager.list_sessions().items():
                if not _session_within_allowed_roots(
                    meta.workspace, self._workspace, self._allowed_read_roots
                ):
                    continue
                rows.append(
                    {
                        "session_id": sid,
                        "label": meta.label,
                        "status": meta.status,
                        "agent": meta.provider,
                        "provider": meta.provider,
                        "model": meta.model,
                        "workspace": meta.workspace,
                        "sandbox": meta.sandbox,
                        "turn_count": meta.turn_count,
                        "pending_messages": meta.pending_messages,
                    }
                )
            return json.dumps({"ok": True, "sessions": rows}, ensure_ascii=False)

        if action_name in {"send", "poll", "abort", "close"}:
            sid = str(session_id or "").strip()
            if not sid:
                return json.dumps(
                    {"ok": False, "error": f"{action_name} requires `session_id`."},
                    ensure_ascii=False,
                )
            try:
                _check_session_in_workspace(
                    manager, sid, self._workspace, self._allowed_read_roots
                )
            except PermissionError as exc:
                return json.dumps(
                    {"ok": False, "error": str(exc), "session_id": sid},
                    ensure_ascii=False,
                )
            if action_name == "poll":
                payload = await manager.poll(sid, tail_messages=int(tail_messages))
                if payload.get("ok"):
                    payload["agent"] = payload.get("provider", "")
                return json.dumps(payload, ensure_ascii=False)
            if action_name == "send":
                msg = str(message or task or "").strip()
                if not msg:
                    return json.dumps(
                        {"ok": False, "error": "send requires `message`."},
                        ensure_ascii=False,
                    )
                prev_meta = manager.get_session(sid)
                expected_turns = (int(prev_meta.turn_count) + 1) if prev_meta else 1
                ok = await manager.send_message(sid, msg)
                if not ok:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "session_not_found_or_closed",
                            "session_id": sid,
                        },
                        ensure_ascii=False,
                    )
                if wait:
                    payload = await manager.wait_for_turn(
                        sid, min_turns=expected_turns, timeout_s=float(timeout_s)
                    )
                    payload["agent"] = payload.get("provider", "")
                    payload["reply"] = payload.get("last_response", "")
                    payload["completed"] = bool(
                        payload.get("status") == "idle" and not payload.get("timed_out")
                    )
                    if payload.get("timed_out"):
                        payload["poll_hint"] = (
                            f"Session {sid} is still running; check with "
                            f"delegate_to_agent(action='poll', session_id='{sid}') or "
                            f"cancel with delegate_to_agent(action='abort', session_id='{sid}')."
                        )
                    if payload.get("status") == "error" and payload.get("last_error"):
                        payload["ok"] = False
                        payload["error"] = payload["last_error"]
                    return json.dumps(payload, ensure_ascii=False)
                return json.dumps(
                    {"ok": True, "session_id": sid, "queued": True},
                    ensure_ascii=False,
                )
            if action_name == "abort":
                ok = await manager.abort(sid)
                return json.dumps(
                    {"ok": bool(ok), "session_id": sid}, ensure_ascii=False
                )
            ok = await manager.close(sid)
            return json.dumps(
                {
                    "ok": bool(ok),
                    "session_id": sid,
                    "status": "closed" if ok else "not_found",
                },
                ensure_ascii=False,
            )

        # action == "run"
        task_text = str(task or "").strip()
        if not task_text:
            return json.dumps(
                {"ok": False, "error": "action='run' requires a non-empty `task`."},
                ensure_ascii=False,
            )

        try:
            validated_sandbox = _validate_delegation_sandbox(sandbox)
            resolved_workspace = _resolve_delegation_workspace(
                workspace,
                allowed_dir=self._workspace,
                allowed_read_roots=self._allowed_read_roots,
                sandbox=validated_sandbox,
            )
            raw_files: list[str]
            if isinstance(files, str):
                raw_files = [files]
            else:
                raw_files = list(files or [])
            if len(raw_files) > MAX_DELEGATION_FILES:
                raise ValueError(
                    f"Too many attached files ({len(raw_files)}); maximum is {MAX_DELEGATION_FILES}."
                )
            validated_files: list[str] = []
            for raw_file in raw_files:
                f_str = str(raw_file or "").strip()
                if not f_str:
                    continue
                candidate = Path(f_str).expanduser()
                if not candidate.is_absolute():
                    candidate = Path(resolved_workspace) / candidate
                resolved_f = _resolve_read_path(
                    str(candidate),
                    allowed_dir=self._workspace,
                    allowed_read_roots=self._allowed_read_roots,
                )
                validated_files.append(str(resolved_f))
        except (PermissionError, ValueError) as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

        canonical_agent = canonicalize_external_agent_name(
            agent or "auto", custom_configs=self._external_agents_cfg
        )
        if canonical_agent == "auto":
            picked = pick_default_external_agent(
                custom_configs=self._external_agents_cfg
            )
            if picked is not None:
                canonical_agent = str(picked["name"])
            elif self._manager is None:
                return json.dumps(
                    {
                        "ok": False,
                        "error": (
                            "No external coding agent CLI (`agy`, `codex`, `claude`, `gemini`, `opencode`) "
                            "is currently available on PATH."
                        ),
                        "agents": discover_external_agents(
                            custom_configs=self._external_agents_cfg
                        ),
                    },
                    ensure_ascii=False,
                )
        elif not is_allowed_external_agent(
            canonical_agent, custom_configs=self._external_agents_cfg
        ):
            supported = ", ".join(sorted(BUILTIN_EXTERNAL_AGENTS.keys()))
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Unknown external agent `{canonical_agent}`. Supported built-in agents: "
                        f"{supported} (or configure a custom agent under `tools.external_agents`)."
                    ),
                },
                ensure_ascii=False,
            )

        handoff_prompt = task_text
        if validated_files:
            file_lines = "\n".join(f"- {path}" for path in validated_files)
            handoff_prompt = f"{task_text}\n\nRelevant workspace files:\n{file_lines}"

        meta = await manager.start_session(
            task=handoff_prompt,
            label=label or None,
            provider=canonical_agent,
            model=str(model or "").strip() or None,
            workspace=resolved_workspace,
            sandbox=validated_sandbox,
            origin_channel=self._origin_channel,
            origin_chat_id=self._origin_chat_id,
            external_agents=self._external_agents_cfg or None,
            turn_timeout_s=max(30.0, float(timeout_s)) if wait else None,
        )

        if wait:
            payload = await manager.wait_for_turn(
                meta.session_id,
                min_turns=1,
                timeout_s=float(timeout_s),
            )
            payload["agent"] = payload.get("provider", meta.provider)
            payload["reply"] = payload.get("last_response", "")
            payload["completed"] = bool(
                payload.get("status") == "idle" and not payload.get("timed_out")
            )
            if payload.get("timed_out"):
                payload["poll_hint"] = (
                    f"Session {meta.session_id} is still running; check with "
                    f"delegate_to_agent(action='poll', session_id='{meta.session_id}') or "
                    f"cancel with delegate_to_agent(action='abort', session_id='{meta.session_id}')."
                )
            if payload.get("status") == "error" and payload.get("last_error"):
                payload["ok"] = False
                payload["error"] = payload["last_error"]
            return json.dumps(payload, ensure_ascii=False)

        return json.dumps(
            {
                "ok": True,
                "session_id": meta.session_id,
                "agent": meta.provider,
                "provider": meta.provider,
                "model": meta.model,
                "label": meta.label,
                "workspace": meta.workspace,
                "sandbox": meta.sandbox,
                "status": "running",
                "poll_hint": (
                    f"Inspect progress with delegate_to_agent(action='poll', session_id='{meta.session_id}') "
                    f"or follow up with delegate_to_agent(action='send', session_id='{meta.session_id}', message='...')."
                ),
            },
            ensure_ascii=False,
        )


class CodingSessionStartTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
        external_agents_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )
        self._external_agents_cfg = _normalize_external_agents_cfg(external_agents_cfg)
        self._origin_channel = "cli"
        self._origin_chat_id = "direct"

    def set_context(self, channel: str, chat_id: str) -> None:
        self._origin_channel = channel
        self._origin_chat_id = chat_id

    @property
    def name(self) -> str:
        return "coding_session_start"

    @property
    def description(self) -> str:
        return (
            "Start a long-lived coding harness session backed by an external agent "
            "(Codex CLI, Antigravity/agy, Claude Code, Gemini CLI, or OpenCode)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "label": {"type": "string"},
                "provider": {
                    "type": "string",
                    "description": (
                        "External agent provider: 'codex_cli' (or 'codex'), 'antigravity' (or 'agy'), "
                        "'claude_code' (or 'claude'), 'gemini_cli' (or 'gemini'), 'opencode', or 'auto'."
                    ),
                },
                "agent": {
                    "type": "string",
                    "description": "Alias for `provider`.",
                },
                "model": {"type": "string"},
                "workspace": {"type": "string"},
                "sandbox": {
                    "type": "string",
                    "enum": ["read-only", "workspace-write"],
                },
            },
            "required": ["task"],
        }

    async def execute(
        self,
        task: str,
        label: str = "",
        provider: str = "codex_cli",
        model: str = "",
        workspace: str = "",
        sandbox: str = "read-only",
        agent: str = "",
        **kwargs: Any,
    ) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        validated_sandbox = _validate_delegation_sandbox(sandbox)
        resolved_workspace = self._resolve_workspace(
            workspace, sandbox=validated_sandbox
        )
        chosen_provider = canonicalize_external_agent_name(
            agent or provider or "codex_cli",
            custom_configs=self._external_agents_cfg,
        )
        if chosen_provider != "auto" and not is_allowed_external_agent(
            chosen_provider, custom_configs=self._external_agents_cfg
        ):
            supported = ", ".join(sorted(BUILTIN_EXTERNAL_AGENTS.keys()))
            return (
                f"Error: Unknown external agent `{chosen_provider}`. Supported built-in agents: "
                f"{supported} (or configure a custom agent under `tools.external_agents`)."
            )
        start_kwargs: dict[str, Any] = {
            "task": task,
            "label": label or None,
            "provider": chosen_provider,
            "model": str(model or "").strip() or None,
            "workspace": resolved_workspace,
            "sandbox": validated_sandbox,
            "origin_channel": self._origin_channel,
            "origin_chat_id": self._origin_chat_id,
        }
        if self._external_agents_cfg:
            start_kwargs["external_agents"] = self._external_agents_cfg
        reply = await manager.start(**start_kwargs)
        return reply

    def _resolve_workspace(self, workspace: str, *, sandbox: str = "read-only") -> str:
        return _resolve_delegation_workspace(
            workspace,
            allowed_dir=self._workspace,
            allowed_read_roots=self._allowed_read_roots,
            sandbox=sandbox,
        )


class CodingSessionSendTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "coding_session_send"

    @property
    def description(self) -> str:
        return "Send another instruction to a long-lived coding harness session."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["session_id", "message"],
        }

    async def execute(self, session_id: str, message: str, **kwargs: Any) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        try:
            _check_session_in_workspace(
                manager, session_id, self._workspace, self._allowed_read_roots
            )
        except PermissionError as exc:
            return json.dumps(
                {"ok": False, "error": str(exc), "session_id": session_id},
                ensure_ascii=False,
            )
        ok = await manager.send_message(session_id, message)
        if not ok:
            return json.dumps(
                {
                    "ok": False,
                    "error": "session_not_found_or_closed",
                    "session_id": session_id,
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"ok": True, "session_id": session_id, "queued": True},
            ensure_ascii=False,
        )


class CodingSessionPollTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "coding_session_poll"

    @property
    def description(self) -> str:
        return "Inspect status and recent transcript for a coding harness session."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "tail_messages": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["session_id"],
        }

    async def execute(
        self, session_id: str, tail_messages: int = 6, **kwargs: Any
    ) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        try:
            _check_session_in_workspace(
                manager, session_id, self._workspace, self._allowed_read_roots
            )
        except PermissionError as exc:
            return json.dumps(
                {"ok": False, "error": str(exc), "session_id": session_id},
                ensure_ascii=False,
            )
        payload = await manager.poll(session_id, tail_messages=int(tail_messages))
        return json.dumps(payload, ensure_ascii=False)


class CodingSessionListTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "coding_session_list"

    @property
    def description(self) -> str:
        return "List active long-lived coding harness sessions."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        rows = []
        for session_id, meta in manager.list_sessions().items():
            if not _session_within_allowed_roots(
                meta.workspace, self._workspace, self._allowed_read_roots
            ):
                continue
            rows.append(
                {
                    "session_id": session_id,
                    "label": meta.label,
                    "status": meta.status,
                    "provider": meta.provider,
                    "model": meta.model,
                    "workspace": meta.workspace,
                    "sandbox": meta.sandbox,
                    "turn_count": meta.turn_count,
                    "pending_messages": meta.pending_messages,
                }
            )
        return json.dumps({"ok": True, "sessions": rows}, ensure_ascii=False)


class CodingSessionCloseTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "coding_session_close"

    @property
    def description(self) -> str:
        return "Close a long-lived coding harness session after the current turn."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
            },
            "required": ["session_id"],
        }

    async def execute(self, session_id: str, **kwargs: Any) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        try:
            _check_session_in_workspace(
                manager, session_id, self._workspace, self._allowed_read_roots
            )
        except PermissionError as exc:
            return json.dumps(
                {"ok": False, "error": str(exc), "session_id": session_id},
                ensure_ascii=False,
            )
        ok = await manager.close(session_id)
        return json.dumps(
            {"ok": bool(ok), "session_id": session_id},
            ensure_ascii=False,
        )


class CodingSessionAbortTool(FunctionTool):
    def __init__(
        self,
        *,
        manager: Optional[CodingHarnessManager] = None,
        workspace: Optional[Path] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self._manager = manager
        self._workspace = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._allowed_read_roots = _normalize_allowed_read_roots(
            self._workspace, allowed_read_roots
        )

    @property
    def name(self) -> str:
        return "coding_session_abort"

    @property
    def description(self) -> str:
        return "Abort the active turn in a coding harness session without closing it."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
            },
            "required": ["session_id"],
        }

    async def execute(self, session_id: str, **kwargs: Any) -> str:
        del kwargs
        manager = self._manager or get_coding_harness_manager()
        try:
            _check_session_in_workspace(
                manager, session_id, self._workspace, self._allowed_read_roots
            )
        except PermissionError as exc:
            return json.dumps(
                {"ok": False, "error": str(exc), "session_id": session_id},
                ensure_ascii=False,
            )
        ok = await manager.abort(session_id)
        return json.dumps(
            {"ok": bool(ok), "session_id": session_id},
            ensure_ascii=False,
        )


__all__ = [
    "DelegateToAgentTool",
    "CodingSessionStartTool",
    "CodingSessionSendTool",
    "CodingSessionPollTool",
    "CodingSessionListTool",
    "CodingSessionCloseTool",
    "CodingSessionAbortTool",
]
