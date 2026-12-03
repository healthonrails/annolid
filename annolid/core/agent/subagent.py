from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence

from .acp import ACPRuntimeManager
from .external_agents import (
    canonicalize_external_agent_name,
    default_model_for_external_agent,
)
from .loop import AgentLoop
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
        inline_task = asyncio.create_task(self._run_subagent(meta, announce=False))
        self._running[meta.task_id] = inline_task
        try:
            result = await inline_task
            if meta.status != "ok":
                return f"Error: {meta.error or result or 'subagent execution failed'}"
            return result
        finally:
            self._running.pop(meta.task_id, None)
            self._tasks.pop(meta.task_id, None)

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
    ) -> str:
        loop: Any = None
        try:
            loop_or_coro = self._loop_factory()
            if asyncio.iscoroutine(loop_or_coro):
                loop = await loop_or_coro
            else:
                loop = loop_or_coro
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
            remove_id = finished[0] if finished else next(iter(self._tasks))
            self._tasks.pop(remove_id, None)
        self._tasks[meta.task_id] = meta

    async def _announce(self, meta: SubagentTask) -> None:
        if self._announce_callback is None:
            return
        ret = self._announce_callback(
            meta.task_id,
            meta.status,
            meta.label,
            meta.result or meta.error,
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

    def list_tasks(self) -> Dict[str, Any]:
        rows: Dict[str, Any] = dict(self._subagent_manager.list_tasks())
        rows.update(self._acp_manager.list_sessions())
        return rows

    async def cancel(self, task_id: str) -> bool:
        if self._subagent_manager.cancel(task_id):
            return True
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
    for blocked in (
        "spawn",
        "spawn_behavior_subagent",
        "run_swarm",
        "draft_paper_swarm",
        "message",
        "cron",
        "delegate_to_agent",
        "coding_session_start",
        "coding_session_send",
        "coding_session_poll",
        "coding_session_list",
        "coding_session_abort",
        "coding_session_close",
    ):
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
