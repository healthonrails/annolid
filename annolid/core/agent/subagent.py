from __future__ import annotations

import asyncio
from collections import deque
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from .acp import ACPRuntimeManager
from .external_agents import (
    canonicalize_external_agent_name,
    default_model_for_external_agent,
)
from .loop import AgentLoop
from .security_redaction import redact_with_vault_secrets
from .workspace_paths import WorkspacePathError, resolve_workspace_dir
from annolid.services.behavior_agent.subagents import (
    BehaviorSubagentProfile,
    resolve_behavior_subagent_profile,
)
from .tools import (
    EditFileTool,
    FunctionToolRegistry,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
    register_nanobot_style_tools,
)

AnnounceCallback = Callable[[str, str, str, str, str], Awaitable[None] | None]

logger = logging.getLogger(__name__)

_TRACKED_SUBAGENTS_LOCK = threading.Lock()
_TRACKED_SUBAGENTS: Dict[str, Dict[str, Any]] = {}
_RECENT_ANNOUNCEMENTS: deque[Dict[str, Any]] = deque(maxlen=50)


def _register_tracked_subagent(
    meta: "SubagentTask",
    *,
    cancel_fn: Optional[Callable[[], bool]] = None,
) -> None:
    with _TRACKED_SUBAGENTS_LOCK:
        if len(_TRACKED_SUBAGENTS) >= 100:
            finished_ids = [
                tid
                for tid, row in _TRACKED_SUBAGENTS.items()
                if str(getattr(row.get("meta"), "status", "")).lower()
                not in {"running", "queued"}
            ]
            evict_id = (
                finished_ids[0] if finished_ids else next(iter(_TRACKED_SUBAGENTS))
            )
            _TRACKED_SUBAGENTS.pop(evict_id, None)
        _TRACKED_SUBAGENTS[meta.task_id] = {
            "meta": meta,
            "cancel_fn": cancel_fn,
            "started_monotonic": time.monotonic(),
        }


def _record_subagent_announcement(meta: "SubagentTask") -> Dict[str, Any]:
    raw_preview = str(meta.result or meta.error or "").strip()
    clean_preview = redact_with_vault_secrets(raw_preview)[:300]
    entry = {
        "task_id": meta.task_id,
        "status": meta.status,
        "label": meta.label,
        "profile": meta.profile,
        "preview": clean_preview,
        "origin": f"{meta.origin_channel}:{meta.origin_chat_id}",
        "finished_at": meta.finished_at,
    }
    with _TRACKED_SUBAGENTS_LOCK:
        _RECENT_ANNOUNCEMENTS.append(entry)
    return entry


def list_tracked_subagent_tasks(
    *, include_finished: bool = False
) -> List[Dict[str, Any]]:
    """Return snapshots of active (or all tracked) subagent tasks for UI/CLI status."""
    now = time.monotonic()
    rows: List[Dict[str, Any]] = []
    with _TRACKED_SUBAGENTS_LOCK:
        for tid, entry in list(_TRACKED_SUBAGENTS.items()):
            meta = entry.get("meta")
            if meta is None:
                continue
            status = str(getattr(meta, "status", "unknown") or "unknown").lower()
            if not include_finished and status not in {"running", "queued"}:
                continue
            started = float(entry.get("started_monotonic") or now)
            preview_src = str(
                getattr(meta, "result", "") or getattr(meta, "error", "") or ""
            ).strip()
            rows.append(
                {
                    "task_id": tid,
                    "label": str(getattr(meta, "label", "") or tid),
                    "status": status,
                    "profile": str(getattr(meta, "profile", "") or ""),
                    "origin_channel": str(getattr(meta, "origin_channel", "") or ""),
                    "origin_chat_id": str(getattr(meta, "origin_chat_id", "") or ""),
                    "elapsed_s": round(max(0.0, now - started), 1),
                    "created_at": str(getattr(meta, "created_at", "") or ""),
                    "finished_at": str(getattr(meta, "finished_at", "") or ""),
                    "preview": redact_with_vault_secrets(preview_src)[:200],
                }
            )
    return rows


def cancel_tracked_subagent_task(task_id: Optional[str] = None) -> List[str]:
    """Thread-safely cancel a tracked running subagent task (or all if task_id is None)."""
    target = str(task_id or "").strip()
    candidates: List[tuple[str, Callable[[], bool]]] = []
    with _TRACKED_SUBAGENTS_LOCK:
        for tid, entry in list(_TRACKED_SUBAGENTS.items()):
            if target and tid != target:
                continue
            meta = entry.get("meta")
            status = str(getattr(meta, "status", "") or "").lower()
            cancel_fn = entry.get("cancel_fn")
            if status in {"running", "queued"} and callable(cancel_fn):
                candidates.append((tid, cancel_fn))
    cancelled: List[str] = []
    for tid, cancel_fn in candidates:
        try:
            if cancel_fn():
                cancelled.append(tid)
        except Exception:
            logger.debug("Failed cancelling tracked subagent %s", tid, exc_info=True)
    return cancelled


def drain_recent_subagent_announcements() -> List[Dict[str, Any]]:
    """Pop and return recent subagent completion announcements for UI notification."""
    drained: List[Dict[str, Any]] = []
    with _TRACKED_SUBAGENTS_LOCK:
        while _RECENT_ANNOUNCEMENTS:
            drained.append(_RECENT_ANNOUNCEMENTS.popleft())
    return drained


@dataclass
class SubagentTask:
    task_id: str
    label: str
    task: str
    origin_channel: str
    origin_chat_id: str
    status: str = "running"
    result: str = ""
    error: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finished_at: str = ""
    inbox: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    profile: str = ""
    skill_names: list[str] = field(default_factory=list)


SUBAGENT_BLOCKED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "spawn",
        "spawn_behavior_subagent",
        "list_tasks",
        "get_task_result",
        "cancel_task",
        "run_swarm",
        "draft_paper_swarm",
        "message",
        "cron",
        "automation_schedule",
        "delegate_to_agent",
        "coding_session_start",
        "coding_session_send",
        "coding_session_poll",
        "coding_session_list",
        "coding_session_abort",
        "coding_session_close",
    }
)
_DEFAULT_MAX_CONCURRENT_SUBAGENTS = 6


class SubagentManager:
    """Background subagent execution manager for long-running tool tasks."""

    def __init__(
        self,
        *,
        loop_factory: Callable[[], AgentLoop | Awaitable[AgentLoop]],
        announce_callback: Optional[AnnounceCallback] = None,
        workspace: Optional[Path] = None,
        max_iterations: int = 15,
    ) -> None:
        self._loop_factory = loop_factory
        self._announce_callback = announce_callback
        self._workspace = Path(workspace) if workspace is not None else None
        self._max_iterations = max(1, int(max_iterations))
        self._max_concurrent = _DEFAULT_MAX_CONCURRENT_SUBAGENTS
        self._running: Dict[str, asyncio.Task[str]] = {}
        self._tasks: Dict[str, SubagentTask] = {}

    async def spawn(
        self,
        task: str,
        label: Optional[str] = None,
        runtime: str = "subagent",
        provider: str = "",
        model: str = "",
        workspace: str = "",
        profile: str = "",
        skill_names: Optional[Sequence[str]] = None,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
    ) -> str:
        del runtime, provider, model, workspace
        active_count = sum(1 for t in self._running.values() if not t.done())
        if active_count >= self._max_concurrent:
            return (
                f"Error: Maximum concurrent subagents ({self._max_concurrent}) reached. "
                "Wait for an active task via `get_task_result` or cancel one with `cancel_task`."
            )
        meta = self._create_task(
            task=task,
            label=label,
            profile=profile,
            skill_names=skill_names,
            origin_channel=origin_channel,
            origin_chat_id=origin_chat_id,
        )
        self._remember_task(meta)
        bg = asyncio.create_task(self._run_subagent(meta))
        self._running[meta.task_id] = bg
        _register_tracked_subagent(meta, cancel_fn=self._make_threadsafe_canceller(bg))
        bg.add_done_callback(lambda _: self._running.pop(meta.task_id, None))
        return (
            f"Subagent [{meta.label}] started (id: {meta.task_id}). "
            "I will notify you when it completes."
        )

    async def run_inline(
        self,
        task: str,
        label: Optional[str] = None,
        runtime: str = "subagent",
        provider: str = "",
        model: str = "",
        workspace: str = "",
        profile: str = "",
        skill_names: Optional[Sequence[str]] = None,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
    ) -> str:
        """Run a native subagent consultation and return its result in this turn."""
        del runtime, provider, model, workspace
        meta = self._create_task(
            task=task,
            label=label,
            profile=profile,
            skill_names=skill_names,
            origin_channel=origin_channel,
            origin_chat_id=origin_chat_id,
        )
        self._remember_task(meta)
        inline_task = asyncio.create_task(
            self._run_subagent(meta, announce=False, reraise_cancel=True)
        )
        self._running[meta.task_id] = inline_task
        _register_tracked_subagent(
            meta, cancel_fn=self._make_threadsafe_canceller(inline_task)
        )
        try:
            result = await inline_task
            if meta.status != "ok":
                return f"Error: {meta.error or result or 'subagent execution failed'}"
            return result
        finally:
            self._running.pop(meta.task_id, None)
            self._tasks.pop(meta.task_id, None)

    @staticmethod
    def _make_threadsafe_canceller(task: asyncio.Task[str]) -> Callable[[], bool]:
        def _cancel() -> bool:
            if task.done():
                return False
            try:
                loop = task.get_loop()
            except RuntimeError:
                return False
            if loop.is_closed():
                return False
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                return bool(task.cancel())
            loop.call_soon_threadsafe(task.cancel)
            return True

        return _cancel

    def get_task(self, task_id: str) -> Optional[SubagentTask]:
        return self._tasks.get(task_id)

    def list_tasks(self) -> Dict[str, SubagentTask]:
        return dict(self._tasks)

    def get_running_count(self) -> int:
        return len(self._running)

    async def wait(self, task_id: str, timeout: Optional[float] = None) -> bool:
        task = self._running.get(task_id)
        if task is None:
            return task_id in self._tasks
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def cancel(self, task_id: str) -> bool:
        task = self._running.get(task_id)
        if task is None:
            return False
        task.cancel()
        return True

    async def send_message(self, task_id: str, message: str) -> bool:
        meta = self._tasks.get(task_id)
        if meta is None or meta.status != "running":
            return False
        await meta.inbox.put(message)
        return True

    async def _run_subagent(
        self,
        meta: SubagentTask,
        *,
        announce: bool = True,
        reraise_cancel: bool = False,
    ) -> str:
        loop: Any = None
        try:
            loop_or_coro = self._loop_factory()
            if asyncio.iscoroutine(loop_or_coro):
                loop = await loop_or_coro
            else:
                loop = loop_or_coro
            cur_max_iter = getattr(loop, "max_iterations", None)
            if isinstance(cur_max_iter, int) and cur_max_iter > self._max_iterations:
                loop.max_iterations = self._max_iterations
            profile = resolve_behavior_subagent_profile(meta.profile)
            prompt = self._build_subagent_prompt(
                meta.task,
                profile=profile,
                skill_names=meta.skill_names,
            )
            result = await loop.run(
                meta.task,
                session_id=f"subagent:{meta.task_id}",
                system_prompt=prompt,
                use_memory=False,
                skill_names=list(meta.skill_names),
            )
            meta.status = "ok"
            meta.result = result.content
            return meta.result or "Task completed but returned no result."
        except asyncio.CancelledError:
            meta.status = "cancelled"
            meta.error = "cancelled"
            if reraise_cancel:
                raise
            return "cancelled"
        except Exception as exc:  # pragma: no cover - defensive
            meta.status = "error"
            meta.error = str(exc)
            meta.result = f"Error: {exc}"
            return meta.result
        finally:
            if loop is not None:
                close_fn = getattr(loop, "close", None)
                if callable(close_fn):
                    try:
                        closed = close_fn()
                        if asyncio.iscoroutine(closed):
                            await closed
                    except (
                        RuntimeError,
                        OSError,
                        ValueError,
                        TypeError,
                        AttributeError,
                    ):
                        logger.debug(
                            "Failed closing subagent loop for task %s",
                            meta.task_id,
                            exc_info=True,
                        )
            meta.finished_at = datetime.now(timezone.utc).isoformat()
            if announce:
                await self._announce(meta)

    def _create_task(
        self,
        *,
        task: str,
        label: Optional[str],
        profile: str,
        skill_names: Optional[Sequence[str]],
        origin_channel: str,
        origin_chat_id: str,
    ) -> SubagentTask:
        task_id = str(uuid.uuid4())[:8]
        resolved_profile = resolve_behavior_subagent_profile(profile)
        merged_skill_names = self._merge_skill_names(
            provided=skill_names,
            profile=resolved_profile,
        )
        display_label = label or (task[:30] + ("..." if len(task) > 30 else ""))
        return SubagentTask(
            task_id=task_id,
            label=display_label,
            task=task,
            origin_channel=origin_channel,
            origin_chat_id=origin_chat_id,
            profile=resolved_profile.name if resolved_profile else str(profile or ""),
            skill_names=list(merged_skill_names),
        )

    def _remember_task(self, meta: SubagentTask) -> None:
        if len(self._tasks) >= 100:
            finished = [
                task_id
                for task_id, task in self._tasks.items()
                if task.status not in ("running", "queued")
            ]
            if finished:
                self._tasks.pop(finished[0], None)
        self._tasks[meta.task_id] = meta

    async def _announce(self, meta: SubagentTask) -> None:
        _record_subagent_announcement(meta)
        if self._announce_callback is None:
            return
        ret = self._announce_callback(
            meta.task_id,
            meta.status,
            meta.label,
            redact_with_vault_secrets(meta.result or meta.error),
            f"{meta.origin_channel}:{meta.origin_chat_id}",
        )
        if asyncio.iscoroutine(ret):
            await ret

    def _build_subagent_prompt(
        self,
        task: str,
        *,
        profile: BehaviorSubagentProfile | None = None,
        skill_names: Optional[Sequence[str]] = None,
    ) -> str:
        now_local = datetime.now().astimezone()
        tz_name = now_local.tzname() or "local"
        tz_offset = now_local.strftime("%z")
        pretty_offset = (
            f"{tz_offset[:3]}:{tz_offset[3:]}" if len(tz_offset) == 5 else tz_offset
        )
        now_text = (
            f"{now_local.strftime('%Y-%m-%d %H:%M:%S')} ({tz_name}, UTC{pretty_offset})"
        )
        workspace = str(self._workspace) if self._workspace is not None else "."
        skills_dir = str(Path(workspace) / "skills")
        return "".join(
            [
                "# Subagent\n\n"
                "You are a focused background subagent for a single task.\n\n"
                f"## Current Time\n{now_text}\n\n"
                f"## Task\n{task}\n\n"
                "## Rules\n"
                "1. Stay focused on this task only.\n"
                "2. Use tools when needed.\n"
                "3. Return concise findings.\n"
                "4. Do not start side conversations.\n\n",
                self._render_profile_block(profile),
                f"## Workspace\n{workspace}\n\n"
                "## Skills\n"
                f"Workspace skill docs are under: {skills_dir}\n"
                "Read the relevant `SKILL.md` files when a task needs a specific skill.\n",
                self._render_selected_skills_block(skill_names),
            ]
        )

    @staticmethod
    def _render_profile_block(profile: BehaviorSubagentProfile | None) -> str:
        if profile is None:
            return ""
        return (
            "## Subagent Profile\n"
            f"Profile: {profile.name}\n"
            f"Purpose: {profile.description}\n"
            f"Instructions: {profile.system_instructions}\n\n"
        )

    @staticmethod
    def _render_selected_skills_block(skill_names: Optional[Sequence[str]]) -> str:
        names = [str(name).strip() for name in (skill_names or []) if str(name).strip()]
        if not names:
            return ""
        lines = "\n".join(f"- `{name}`" for name in names)
        return (
            "Selected skills for this subagent task:\n"
            f"{lines}\n"
            "Prioritize these skill docs before using generic heuristics.\n"
        )

    @staticmethod
    def _merge_skill_names(
        *,
        provided: Optional[Sequence[str]],
        profile: BehaviorSubagentProfile | None,
    ) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for name in provided or []:
            normalized = str(name).strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            merged.append(normalized)
        for name in profile.default_skill_names if profile is not None else ():
            normalized = str(name).strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            merged.append(normalized)
        return merged


class RuntimeSessionRouter:
    """Dispatch background work to either native subagents or ACP sessions."""

    def __init__(
        self,
        *,
        subagent_manager: SubagentManager,
        acp_manager: ACPRuntimeManager,
        workspace: Optional[Path] = None,
    ) -> None:
        self._subagent_manager = subagent_manager
        self._acp_manager = acp_manager
        self._workspace = Path(workspace) if workspace is not None else None

    async def spawn(
        self,
        task: str,
        label: Optional[str] = None,
        runtime: str = "subagent",
        provider: str = "",
        model: str = "",
        workspace: str = "",
        profile: str = "",
        skill_names: Optional[Sequence[str]] = None,
        origin_channel: str = "cli",
        origin_chat_id: str = "direct",
        wait: bool = False,
    ) -> str:
        selected_runtime = str(runtime or "subagent").strip().lower()
        if selected_runtime == "acp":
            if wait:
                return (
                    "Error: wait=true is only supported for the native "
                    "subagent runtime."
                )
            try:
                resolved_workspace = str(
                    resolve_workspace_dir(
                        workspace,
                        root=self._workspace or Path.cwd(),
                    )
                )
            except WorkspacePathError as exc:
                return f"Error: {exc}"
            resolved_provider = canonicalize_external_agent_name(
                provider or "codex_cli"
            )
            resolved_model = str(
                model or ""
            ).strip() or default_model_for_external_agent(resolved_provider)
            return await self._acp_manager.start(
                task=task,
                label=label,
                provider=resolved_provider,
                model=resolved_model,
                workspace=resolved_workspace,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
            )
        try:
            method = (
                getattr(self._subagent_manager, "run_inline", None)
                if wait
                else self._subagent_manager.spawn
            )
            if method is None:
                return "Error: configured subagent manager does not support wait=true."
            return await method(
                task=task,
                label=label,
                profile=profile,
                skill_names=skill_names,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
            )
        except TypeError:
            # Compatibility with legacy subagent manager implementations.
            if wait:
                return "Error: configured subagent manager does not support wait=true."
            return await self._subagent_manager.spawn(
                task=task,
                label=label,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
            )

    def _acp_session_allowed(self, session: Any) -> bool:
        if self._workspace is None:
            return True
        session_ws = str(getattr(session, "workspace", "") or "").strip()
        if not session_ws:
            return True
        try:
            Path(session_ws).expanduser().resolve().relative_to(
                self._workspace.expanduser().resolve()
            )
            return True
        except (ValueError, OSError):
            return False

    def list_tasks(self) -> Dict[str, Any]:
        rows: Dict[str, Any] = dict(self._subagent_manager.list_tasks())
        for sid, session in self._acp_manager.list_sessions().items():
            if self._acp_session_allowed(session):
                rows[sid] = session
        return rows

    def get_task(self, task_id: str) -> Optional[Any]:
        tid = str(task_id or "").strip()
        if not tid:
            return None
        task = self._subagent_manager.get_task(tid)
        if task is not None:
            return task
        session = self._acp_manager.list_sessions().get(tid)
        if session is not None and self._acp_session_allowed(session):
            return session
        return None

    async def wait_task(self, task_id: str, timeout: Optional[float] = None) -> bool:
        tid = str(task_id or "").strip()
        if not tid:
            return False
        if self._subagent_manager.get_task(tid) is not None:
            return await self._subagent_manager.wait(tid, timeout=timeout)
        session = self._acp_manager.list_sessions().get(tid)
        if session is None or not self._acp_session_allowed(session):
            return False
        wait_for_turn = getattr(self._acp_manager, "wait_for_turn", None)
        if callable(wait_for_turn):
            wait_s = (
                float(timeout) if timeout is not None and float(timeout) > 0 else 30.0
            )
            payload = await wait_for_turn(tid, min_turns=1, timeout_s=wait_s)
            return not bool(payload.get("timed_out"))
        return True

    async def cancel(self, task_id: str) -> bool:
        if self._subagent_manager.cancel(task_id):
            return True
        session = self._acp_manager.list_sessions().get(str(task_id or "").strip())
        if session is not None and not self._acp_session_allowed(session):
            return False
        return await self._acp_manager.close(task_id)


async def build_subagent_tools_registry(
    workspace: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
    mcp_servers: dict | None = None,
    stack: Any | None = None,
    tools_cfg: Any | None = None,
    provider: str = "",
    model: str = "",
) -> FunctionToolRegistry:
    """Create a default function-tool registry suitable for subagents."""

    registry = FunctionToolRegistry()
    restrict_runtime = workspace is not None or bool(
        getattr(tools_cfg, "restrict_to_workspace", True)
    )
    await register_nanobot_style_tools(
        registry,
        allowed_dir=Path(workspace) if workspace is not None else None,
        allowed_read_roots=allowed_read_roots,
        restrict_runtime_to_workspace=restrict_runtime,
        exec_cfg=getattr(tools_cfg, "exec", None),
        mcp_servers=mcp_servers,
        stack=stack,
    )
    allowed_dir = Path(workspace) if workspace is not None else None
    if not registry.has("read_file"):
        registry.register(
            ReadFileTool(allowed_dir=allowed_dir, allowed_read_roots=allowed_read_roots)
        )
    if not registry.has("write_file"):
        registry.register(WriteFileTool(allowed_dir=allowed_dir))
    if not registry.has("edit_file"):
        registry.register(EditFileTool(allowed_dir=allowed_dir))
    if not registry.has("list_dir"):
        registry.register(
            ListDirTool(allowed_dir=allowed_dir, allowed_read_roots=allowed_read_roots)
        )
    for blocked in SUBAGENT_BLOCKED_TOOL_NAMES:
        registry.unregister(blocked)
    if tools_cfg is not None:
        from .tools.policy import resolve_allowed_tools

        resolved = resolve_allowed_tools(
            all_tool_names=registry.tool_names,
            tools_cfg=tools_cfg,
            provider=provider,
            model=model,
        )
        for tool_name in list(registry.tool_names):
            if tool_name not in resolved.allowed_tools:
                registry.unregister(tool_name)
    return registry
