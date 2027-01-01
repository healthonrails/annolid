"""Subagent manager wiring, swarm role parsing, and swarm execution orchestration."""

from __future__ import annotations

from pathlib import Path
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
)

from annolid.utils.logger import logger

from .swarm_budget import resolve_swarm_turn_budget
from .tool_call_utils import strip_tool_call_markup
from .tools.function_builtin import (
    AutomationSchedulerTool,
    CancelTaskTool,
    CronTool,
    GetTaskResultTool,
    ListTasksTool,
    MessageTool,
    SpawnBehaviorSubagentTool,
    SpawnTool,
)
from .tools.swarm_tool import SwarmTool

if TYPE_CHECKING:  # pragma: no cover
    from .subagent import SubagentManager

DEFAULT_SWARM_ROLES: List[str] = ["Planner", "Researcher", "Coder", "Reviewer"]


def _extract_think(text: Optional[str]) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    blocks = re.findall(r"<think>([\s\S]*?)</think>", raw)
    if not blocks:
        return ""
    return "\n".join(str(block or "").strip() for block in blocks if block).strip()


def _strip_think(text: Optional[str]) -> str:
    raw = str(text or "")
    if not raw:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()


def parse_swarm_roles(task: str, agents: Optional[Sequence[str]] = None) -> List[str]:
    """Parse explicit or task-embedded swarm roles with safe fallback defaults."""
    explicit = [str(r).strip() for r in (agents or ()) if str(r).strip()]
    if explicit:
        return explicit

    task_text = str(task or "")

    def _split_role_list(raw: str) -> List[str]:
        normalized = re.sub(r"\s+(?:x|&|and)\s+", ", ", raw, flags=re.IGNORECASE)
        return [r.strip() for r in normalized.split(",") if r.strip()]

    # 1. Explicit "specialized agents (...)" pattern first.
    spec_match = re.search(
        r"specialized agents\s*\(([^)]+)\)",
        task_text,
        flags=re.IGNORECASE,
    )
    if spec_match:
        parsed = _split_role_list(spec_match.group(1))
        if parsed:
            return parsed[:8]

    # 2. Explicit "agents: Role1, Role2" pattern next.
    agents_match = re.search(
        r"\bagents:\s*([^\n]+)",
        task_text,
        flags=re.IGNORECASE,
    )
    if agents_match:
        parsed = _split_role_list(agents_match.group(1))
        if parsed:
            return parsed[:8]

    # 3. Generic parenthetical fallback: require >= 2 comma-separated
    #    (or x/& delimited) roles so notes like "Fix bug (urgent)" do not
    #    spawn a 1-agent swarm named "urgent".
    for paren_match in re.finditer(r"\(([^)]+)\)", task_text):
        raw_roles = paren_match.group(1)
        if "," not in raw_roles and not re.search(
            r"\s+(?:x|&)\s+", raw_roles, flags=re.IGNORECASE
        ):
            continue
        parsed = _split_role_list(raw_roles)
        if len(parsed) >= 2:
            return parsed[:8]

    return list(DEFAULT_SWARM_ROLES)


def build_swarm_role_prompt(role: str) -> str:
    """Build the default role system prompt for a swarm member."""
    prompt = f"You are the {role}. "
    lowered = str(role or "").lower()
    if "planner" in lowered:
        prompt += (
            "Break down the task into steps. Read files if needed. Guide the others."
        )
    elif "researcher" in lowered:
        prompt += (
            "Find facts, patterns, and relevant files using list_dir and read_file."
        )
    elif "coder" in lowered or "implement" in lowered:
        prompt += "Write and edit code to fulfill the task using your tools."
    elif "reviewer" in lowered or "security" in lowered:
        prompt += "Check the work so far. If complete, say 'TASK COMPLETE'."
    else:
        prompt += "Contribute to the task based on your specialized knowledge."
    return prompt


def notify_swarm_visualizer(
    node_id: str,
    status: str,
    label: str,
    *,
    context: str = "",
    logger_obj: Optional[Any] = None,
    **kwargs: Any,
) -> None:
    """Best-effort update of the Three.js swarm visualizer node state."""
    log = logger_obj or logger
    try:
        from annolid.gui.widgets.threejs_viewer_server import update_swarm_node

        update_swarm_node(node_id, status, label, **kwargs)
    except Exception as exc:
        log.debug(
            "Swarm visualizer %s update failed: %s",
            context or "node",
            exc,
        )


class SubagentSwarmOrchestrator:
    """Owns subagent manager creation, tool wiring, and swarm execution."""

    def __init__(
        self,
        *,
        tools: Optional[Any] = None,
        llm_callable: Optional[Any] = None,
        model: str = "unknown",
        max_iterations: int = 10,
        workspace: Optional[str | Path] = None,
        allowed_read_roots: Sequence[str | Path] = (),
        mcp_servers: Optional[Dict[str, Any]] = None,
        llm_timeout_seconds: Optional[float] = None,
        tool_timeout_seconds: Optional[float] = None,
        strict_runtime_tool_guard: bool = True,
        tool_permission_context: Optional[Any] = None,
        tool_approval_callback: Optional[
            Callable[[str, Dict[str, Any], str], Any]
        ] = None,
        max_selected_tools: Optional[int] = None,
        tools_cfg: Optional[Any] = None,
        exec_cfg: Optional[Any] = None,
        subagent_manager: Optional["SubagentManager"] = None,
        loop_cls: Optional[Any] = None,
        get_tools: Optional[Callable[[], Any]] = None,
        get_llm_callable: Optional[Callable[[], Any]] = None,
        get_model: Optional[Callable[[], str]] = None,
        get_max_iterations: Optional[Callable[[], int]] = None,
        get_workspace: Optional[Callable[[], Optional[str]]] = None,
        get_allowed_read_roots: Optional[Callable[[], Sequence[str]]] = None,
        get_mcp_servers: Optional[Callable[[], Dict[str, Any]]] = None,
        get_llm_timeout_seconds: Optional[Callable[[], Optional[float]]] = None,
        get_tool_timeout_seconds: Optional[Callable[[], Optional[float]]] = None,
        get_strict_runtime_tool_guard: Optional[Callable[[], bool]] = None,
        get_tool_permission_context: Optional[Callable[[], Optional[Any]]] = None,
        get_tool_approval_callback: Optional[
            Callable[[], Optional[Callable[[str, Dict[str, Any], str], Any]]]
        ] = None,
        get_max_selected_tools: Optional[Callable[[], Optional[int]]] = None,
        get_tools_cfg: Optional[Callable[[], Optional[Any]]] = None,
        get_exec_cfg: Optional[Callable[[], Optional[Any]]] = None,
        get_subagent_manager: Optional[
            Callable[[], Optional["SubagentManager"]]
        ] = None,
        set_subagent_manager: Optional[
            Callable[[Optional["SubagentManager"]], None]
        ] = None,
        get_loop_cls: Optional[Callable[[], Any]] = None,
        extract_think_fn: Optional[Callable[[Optional[str]], str]] = None,
        strip_think_fn: Optional[Callable[[Optional[str]], str]] = None,
        logger_obj: Optional[Any] = None,
    ) -> None:
        self._tools_val = tools
        self._llm_callable_val = llm_callable
        self._model_val = str(model or "unknown")
        self._max_iterations_val = max(1, int(max_iterations))
        self._workspace_val = str(workspace) if workspace is not None else None
        self._allowed_read_roots_val = tuple(str(p) for p in (allowed_read_roots or ()))
        self._mcp_servers_val = dict(mcp_servers or {})
        self._llm_timeout_val = llm_timeout_seconds
        self._tool_timeout_val = tool_timeout_seconds
        self._strict_runtime_tool_guard_val = bool(strict_runtime_tool_guard)
        self._tool_permission_context_val = tool_permission_context
        self._tool_approval_callback_val = tool_approval_callback
        self._max_selected_tools_val = max_selected_tools
        self._tools_cfg_val = tools_cfg
        self._exec_cfg_val = exec_cfg
        self._subagent_manager_val = subagent_manager
        self._loop_cls_val = loop_cls

        self._get_tools = get_tools
        self._get_llm_callable = get_llm_callable
        self._get_model = get_model
        self._get_max_iterations = get_max_iterations
        self._get_workspace = get_workspace
        self._get_allowed_read_roots = get_allowed_read_roots
        self._get_mcp_servers = get_mcp_servers
        self._get_llm_timeout_seconds = get_llm_timeout_seconds
        self._get_tool_timeout_seconds = get_tool_timeout_seconds
        self._get_strict_runtime_tool_guard = get_strict_runtime_tool_guard
        self._get_tool_permission_context = get_tool_permission_context
        self._get_tool_approval_callback = get_tool_approval_callback
        self._get_max_selected_tools = get_max_selected_tools
        self._get_tools_cfg = get_tools_cfg
        self._get_exec_cfg = get_exec_cfg
        self._get_subagent_manager = get_subagent_manager
        self._set_subagent_manager = set_subagent_manager
        self._get_loop_cls = get_loop_cls
        self._extract_think_fn = extract_think_fn or _extract_think
        self._strip_think_fn = strip_think_fn or _strip_think
        self._logger = logger_obj or logger

    def _tools(self) -> Any:
        return self._get_tools() if callable(self._get_tools) else self._tools_val

    def _llm_callable(self) -> Any:
        if callable(self._get_llm_callable):
            return self._get_llm_callable()
        return self._llm_callable_val

    def _model(self) -> str:
        return str(self._get_model()) if callable(self._get_model) else self._model_val

    def _max_iterations(self) -> int:
        if callable(self._get_max_iterations):
            return int(self._get_max_iterations())
        return self._max_iterations_val

    def _workspace(self) -> Optional[str]:
        if callable(self._get_workspace):
            return self._get_workspace()
        return self._workspace_val

    def _allowed_read_roots(self) -> tuple[str, ...]:
        if callable(self._get_allowed_read_roots):
            return tuple(self._get_allowed_read_roots() or ())
        return self._allowed_read_roots_val

    def _mcp_servers(self) -> Dict[str, Any]:
        if callable(self._get_mcp_servers):
            return self._get_mcp_servers()
        return self._mcp_servers_val

    def _llm_timeout(self) -> Optional[float]:
        if callable(self._get_llm_timeout_seconds):
            return self._get_llm_timeout_seconds()
        return self._llm_timeout_val

    def _tool_timeout(self) -> Optional[float]:
        if callable(self._get_tool_timeout_seconds):
            return self._get_tool_timeout_seconds()
        return self._tool_timeout_val

    def _strict_runtime_tool_guard(self) -> bool:
        if callable(self._get_strict_runtime_tool_guard):
            return bool(self._get_strict_runtime_tool_guard())
        return self._strict_runtime_tool_guard_val

    def _tool_permission_context(self) -> Optional[Any]:
        if callable(self._get_tool_permission_context):
            return self._get_tool_permission_context()
        return self._tool_permission_context_val

    def _tool_approval_callback(
        self,
    ) -> Optional[Callable[[str, Dict[str, Any], str], Any]]:
        if callable(self._get_tool_approval_callback):
            return self._get_tool_approval_callback()
        return self._tool_approval_callback_val

    def _max_selected_tools(self) -> Optional[int]:
        if callable(self._get_max_selected_tools):
            return self._get_max_selected_tools()
        return self._max_selected_tools_val

    def _tools_cfg(self) -> Optional[Any]:
        if callable(self._get_tools_cfg):
            return self._get_tools_cfg()
        return self._tools_cfg_val

    def _exec_cfg(self) -> Optional[Any]:
        if callable(self._get_exec_cfg):
            return self._get_exec_cfg()
        return self._exec_cfg_val

    def _resolve_subagent_tools_cfg(self) -> Optional[Any]:
        explicit_tools_cfg = self._tools_cfg()
        explicit_exec_cfg = self._exec_cfg()
        if explicit_tools_cfg is not None:
            return explicit_tools_cfg
        if explicit_exec_cfg is not None:
            from .config.schema import ToolsConfig
            from .tools.policy import HIGH_RISK_TOOL_RUNTIME_AUTOMATION

            return ToolsConfig(
                restrict_to_workspace=bool(self._workspace() is not None),
                exec=explicit_exec_cfg,
                deny=sorted(HIGH_RISK_TOOL_RUNTIME_AUTOMATION),
            )

        parent_tools = self._tools()
        if parent_tools is None:
            return None
        attached_cfg = getattr(parent_tools, "tools_cfg", None) or getattr(
            parent_tools, "_tools_cfg", None
        )
        if attached_cfg is not None:
            return attached_cfg
        get_tool = getattr(parent_tools, "get", None)
        if not callable(get_tool):
            return None
        parent_exec = get_tool("exec")
        if parent_exec is None:
            return None
        if not any(
            hasattr(parent_exec, attr)
            for attr in (
                "container_image",
                "docker_memory_limit",
                "allow_host_fallback",
                "docker_network_none",
            )
        ):
            return None
        from .config.schema import ExecToolConfig, ToolsConfig

        inferred_exec_cfg = ExecToolConfig(
            timeout=max(1, int(getattr(parent_exec, "timeout", 60) or 60)),
            container_image=str(
                getattr(parent_exec, "container_image", "") or ""
            ).strip()
            or ExecToolConfig().container_image,
            network_none=bool(getattr(parent_exec, "docker_network_none", True)),
            drop_all_caps=bool(getattr(parent_exec, "docker_drop_all_caps", True)),
            no_new_privileges=bool(
                getattr(parent_exec, "docker_no_new_privileges", True)
            ),
            run_as_host_user=bool(
                getattr(parent_exec, "docker_run_as_host_user", True)
            ),
            pids_limit=getattr(parent_exec, "docker_pids_limit", 256),
            tmpfs_tmp=bool(getattr(parent_exec, "docker_tmpfs_tmp", True)),
            tmpfs_size=str(getattr(parent_exec, "docker_tmpfs_size", "128m") or "128m"),
            host_mount_read_only=bool(
                getattr(parent_exec, "docker_host_mount_read_only", True)
            ),
            read_only_rootfs=bool(
                getattr(parent_exec, "docker_read_only_rootfs", True)
            ),
            memory_limit=str(
                getattr(parent_exec, "docker_memory_limit", "512m") or "512m"
            ),
            cpus_limit=str(getattr(parent_exec, "docker_cpus_limit", "1.0") or "1.0"),
            ipc_none=bool(getattr(parent_exec, "docker_ipc_none", True)),
            allow_host_fallback=bool(
                getattr(parent_exec, "allow_host_fallback", False)
            ),
        )
        from .tools.policy import HIGH_RISK_TOOL_RUNTIME_AUTOMATION

        return ToolsConfig(
            restrict_to_workspace=bool(
                getattr(parent_exec, "restrict_to_workspace", True)
            ),
            exec=inferred_exec_cfg,
            deny=sorted(HIGH_RISK_TOOL_RUNTIME_AUTOMATION),
        )

    def _subagent_manager(self) -> Optional["SubagentManager"]:
        if callable(self._get_subagent_manager):
            return self._get_subagent_manager()
        return self._subagent_manager_val

    def _assign_subagent_manager(self, manager: Optional["SubagentManager"]) -> None:
        if callable(self._set_subagent_manager):
            self._set_subagent_manager(manager)
        else:
            self._subagent_manager_val = manager

    def _resolve_loop_cls(self) -> Any:
        if callable(self._get_loop_cls):
            return self._get_loop_cls()
        if self._loop_cls_val is not None:
            return self._loop_cls_val
        from .loop import AgentLoop

        return AgentLoop

    @staticmethod
    def parse_swarm_roles(
        task: str, agents: Optional[Sequence[str]] = None
    ) -> List[str]:
        return parse_swarm_roles(task, agents=agents)

    @staticmethod
    def build_swarm_role_prompt(role: str) -> str:
        return build_swarm_role_prompt(role)

    def notify_swarm_visualizer(
        self,
        node_id: str,
        status: str,
        label: str,
        *,
        context: str = "",
        **kwargs: Any,
    ) -> None:
        notify_swarm_visualizer(
            node_id,
            status,
            label,
            context=context,
            logger_obj=self._logger,
            **kwargs,
        )

    def notify_swarm_visualizer_final(
        self,
        *,
        session_id: str,
        raw_content: str,
        final_content: str,
        notify_visualizer: Optional[Callable[..., None]] = None,
    ) -> None:
        if not (session_id and session_id.startswith("swarm:")):
            return
        active_node_id = session_id.split(":", 1)[1].lower()
        raw_text = str(raw_content or "")
        thinking_block = self._extract_think_fn(raw_text)
        clean_output = str(final_content or "").strip()
        if not clean_output and raw_text:
            clean_output = self._strip_think_fn(strip_tool_call_markup(raw_text))
        if (
            not thinking_block
            and "<think>" in clean_output
            and "</think>" in clean_output
        ):
            thinking_block = self._extract_think_fn(clean_output)
            clean_output = self._strip_think_fn(clean_output)
        notifier = (
            notify_visualizer
            if callable(notify_visualizer)
            else self.notify_swarm_visualizer
        )
        notifier(
            active_node_id,
            "idle",
            "Awaiting Tasks",
            thinking=(
                thinking_block[:100] + "..."
                if len(thinking_block) > 100
                else thinking_block
            ),
            output=(
                clean_output[:150] + "..." if len(clean_output) > 150 else clean_output
            ),
            context="final",
        )

    def set_tool_context(
        self,
        *,
        channel: Optional[str],
        chat_id: Optional[str],
    ) -> None:
        tools = self._tools()
        resolved_channel = channel or "cli"
        resolved_chat_id = chat_id or "direct"
        message_tool = tools.get("message")
        if isinstance(message_tool, MessageTool):
            message_tool.set_context(resolved_channel, resolved_chat_id)

        cron_tool = tools.get("cron")
        if isinstance(cron_tool, CronTool):
            cron_tool.set_context(resolved_channel, resolved_chat_id)

        spawn_tool = tools.get("spawn")
        if isinstance(spawn_tool, SpawnTool):
            spawn_tool.set_context(resolved_channel, resolved_chat_id)
        spawn_behavior_tool = tools.get("spawn_behavior_subagent")
        if isinstance(spawn_behavior_tool, SpawnBehaviorSubagentTool):
            spawn_behavior_tool.set_context(resolved_channel, resolved_chat_id)

        automation_tool = tools.get("automation_schedule")
        if isinstance(automation_tool, AutomationSchedulerTool):
            automation_tool.set_context(resolved_channel, resolved_chat_id)

        for ext_name in ("delegate_to_agent", "coding_session_start"):
            ext_tool = tools.get(ext_name)
            setter = getattr(ext_tool, "set_context", None)
            if callable(setter):
                setter(resolved_channel, resolved_chat_id)

    def wire_tools(
        self,
        *,
        set_tool_context_cb: Optional[Callable[..., None]] = None,
        create_subagent_manager_cb: Optional[
            Callable[[], Optional["SubagentManager"]]
        ] = None,
        create_runtime_router_cb: Optional[Callable[[], Optional[Any]]] = None,
        swarm_callback: Optional[Callable[..., Awaitable[str]]] = None,
        build_loop_factory_cb: Optional[Callable[[], Callable[[], Any]]] = None,
    ) -> None:
        context_setter = (
            set_tool_context_cb
            if callable(set_tool_context_cb)
            else self.set_tool_context
        )
        context_setter(channel="cli", chat_id="direct")
        tools = self._tools()
        runtime_router = None
        has_subagent_tool = (
            isinstance(tools.get("spawn"), SpawnTool)
            or isinstance(
                tools.get("spawn_behavior_subagent"),
                SpawnBehaviorSubagentTool,
            )
            or isinstance(tools.get("list_tasks"), ListTasksTool)
            or isinstance(tools.get("get_task_result"), GetTaskResultTool)
            or isinstance(tools.get("cancel_task"), CancelTaskTool)
        )
        if self._subagent_manager() is None and has_subagent_tool:
            mgr_builder = (
                create_subagent_manager_cb
                if callable(create_subagent_manager_cb)
                else self.create_default_subagent_manager
            )
            self._assign_subagent_manager(mgr_builder())
        if self._subagent_manager() is not None and has_subagent_tool:
            router_builder = (
                create_runtime_router_cb
                if callable(create_runtime_router_cb)
                else self.create_default_runtime_router
            )
            runtime_router = router_builder()

        spawn_tool = tools.get("spawn")
        if isinstance(spawn_tool, SpawnTool) and runtime_router is not None:
            spawn_tool.set_spawn_callback(runtime_router.spawn)
        spawn_behavior_tool = tools.get("spawn_behavior_subagent")
        if (
            isinstance(spawn_behavior_tool, SpawnBehaviorSubagentTool)
            and runtime_router is not None
        ):
            spawn_behavior_tool.set_spawn_callback(runtime_router.spawn)

        list_tasks_tool = tools.get("list_tasks")
        if isinstance(list_tasks_tool, ListTasksTool) and runtime_router is not None:
            list_tasks_tool._list_tasks_callback = runtime_router.list_tasks

        get_task_tool = tools.get("get_task_result")
        if isinstance(get_task_tool, GetTaskResultTool) and runtime_router is not None:
            get_task_tool._get_task_callback = runtime_router.get_task
            get_task_tool._wait_task_callback = runtime_router.wait_task

        cancel_task_tool = tools.get("cancel_task")
        if isinstance(cancel_task_tool, CancelTaskTool) and runtime_router is not None:
            cancel_task_tool._cancel_callback = runtime_router.cancel

        swarm_tool = tools.get("run_swarm")
        if isinstance(swarm_tool, SwarmTool):
            swarm_tool.set_swarm_callback(
                swarm_callback
                if callable(swarm_callback)
                else self.create_swarm_manager_and_run
            )

        # Inject loop factory to any tools that support it (like custom Swarm constructors)
        factory_builder = (
            build_loop_factory_cb
            if callable(build_loop_factory_cb)
            else self.build_subagent_loop_factory
        )
        loop_factory = factory_builder()
        if hasattr(tools, "values"):
            tool_items = tools.values()
        elif hasattr(tools, "_tools"):
            tool_items = tools._tools.values()
        else:
            tool_items = []

        for tool_item in tool_items:
            if hasattr(tool_item, "set_loop_factory"):
                tool_item.set_loop_factory(loop_factory)

    def create_default_subagent_manager(self) -> Optional["SubagentManager"]:
        try:
            from .subagent import SubagentManager, build_subagent_tools_registry
        except Exception:
            return None

        def _loop_factory() -> Awaitable[Any]:
            async def _create():
                workspace = self._workspace()
                allowed_roots = self._allowed_read_roots()
                mcp_servers = self._mcp_servers()
                perm_ctx = self._tool_permission_context()
                resolved_tools_cfg = self._resolve_subagent_tools_cfg()
                tools = await build_subagent_tools_registry(
                    Path(workspace) if workspace else None,
                    allowed_read_roots=allowed_roots,
                    mcp_servers=mcp_servers,
                    tools_cfg=resolved_tools_cfg,
                    model=self._model(),
                )
                if perm_ctx is not None:
                    for tool_name in list(tools.tool_names):
                        if perm_ctx.blocks(tool_name):
                            tools.unregister(tool_name)
                loop_cls = self._resolve_loop_cls()
                return loop_cls(
                    tools=tools,
                    llm_callable=self._llm_callable(),
                    model=self._model(),
                    max_iterations=min(self._max_iterations(), 10),
                    workspace=workspace,
                    allowed_read_roots=allowed_roots,
                    mcp_servers=mcp_servers,
                    llm_timeout_seconds=self._llm_timeout(),
                    tool_timeout_seconds=self._tool_timeout(),
                    strict_runtime_tool_guard=self._strict_runtime_tool_guard(),
                    tool_permission_context=perm_ctx,
                    tool_approval_callback=self._tool_approval_callback(),
                    max_selected_tools=self._max_selected_tools(),
                )

            return _create()

        def _announce_subagent_done(
            task_id: str,
            status: str,
            label: str,
            summary: str,
            origin: str,
        ) -> None:
            preview = " ".join(str(summary or "").split())[:160]
            logger.info(
                "Subagent task completed id=%s status=%s label=%s origin=%s preview=%s",
                task_id,
                status,
                label,
                origin,
                preview,
            )

        workspace = self._workspace()
        workspace_path = Path(workspace) if workspace else None
        return SubagentManager(
            loop_factory=_loop_factory,
            announce_callback=_announce_subagent_done,
            workspace=workspace_path,
        )

    def create_default_runtime_router(self) -> Optional[Any]:
        subagent_mgr = self._subagent_manager()
        if subagent_mgr is None:
            return None
        try:
            from .acp import get_acp_runtime_manager
            from .subagent import RuntimeSessionRouter
        except Exception:
            return None
        workspace = self._workspace()
        workspace_path = Path(workspace) if workspace else None
        return RuntimeSessionRouter(
            subagent_manager=subagent_mgr,
            acp_manager=get_acp_runtime_manager(),
            workspace=workspace_path,
        )

    _SWARM_BLOCKED_TOOL_NAMES = frozenset(
        {
            "run_swarm",
            "draft_paper_swarm",
            "spawn",
            "spawn_behavior_subagent",
            "list_tasks",
            "get_task_result",
            "cancel_task",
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

    def _clone_isolated_swarm_tools(self) -> Any:
        """Clone parent registry into an isolated subset so swarm loops cannot clobber parent tools."""
        from .tools.function_registry import FunctionToolRegistry

        parent_tools = self._tools()
        isolated = FunctionToolRegistry()
        perm_ctx = self._tool_permission_context()
        for tool_name in list(getattr(parent_tools, "tool_names", []) or []):
            if str(tool_name).strip().lower() in self._SWARM_BLOCKED_TOOL_NAMES:
                continue
            if perm_ctx is not None and perm_ctx.blocks(tool_name):
                continue
            tool_obj = parent_tools.get(tool_name)
            if tool_obj is not None:
                isolated.register(tool_obj)
        return isolated

    def build_subagent_loop_factory(self) -> Callable[[], Any]:
        def _loop_factory() -> Any:
            # Give each swarm turn enough room to think and use tools while isolating
            # its tool registry so swarm agents never overwrite parent callbacks or
            # recursively re-enter run_swarm/spawn/cron.
            loop_cls = self._resolve_loop_cls()
            return loop_cls(
                tools=self._clone_isolated_swarm_tools(),
                llm_callable=self._llm_callable(),
                model=self._model(),
                max_iterations=min(self._max_iterations(), 5),
                workspace=self._workspace(),
                allowed_read_roots=self._allowed_read_roots(),
                mcp_servers=self._mcp_servers(),
                llm_timeout_seconds=self._llm_timeout(),
                tool_timeout_seconds=self._tool_timeout(),
                strict_runtime_tool_guard=self._strict_runtime_tool_guard(),
                tool_permission_context=self._tool_permission_context(),
                tool_approval_callback=self._tool_approval_callback(),
                max_selected_tools=self._max_selected_tools(),
            )

        return _loop_factory

    async def create_swarm_manager_and_run(
        self,
        task: str,
        max_turns: int = 8,
        agents: Optional[List[str]] = None,
        *,
        loop_factory: Optional[Callable[[], Any]] = None,
        mode: str = "round_robin",
        resolve_budget: bool = True,
        cancel_event: Optional[Any] = None,
    ) -> str:
        try:
            from .swarm import SwarmAgent, SwarmManager
        except Exception as exc:
            return f"Cannot initialize swarm: {exc}"

        resolved_loop_factory = (
            loop_factory
            if callable(loop_factory)
            else self.build_subagent_loop_factory()
        )
        manager = SwarmManager()
        roles = self.parse_swarm_roles(task, agents=agents)

        for role in roles:
            prompt = self.build_swarm_role_prompt(role)
            manager.register_agent(
                SwarmAgent(role, role, prompt, resolved_loop_factory)
            )

        resolved_turns = (
            resolve_swarm_turn_budget(
                task,
                max_turns,
                agent_count=len(roles),
            )
            if resolve_budget
            else max(1, int(max_turns))
        )
        run_kwargs: Dict[str, Any] = {"max_turns": resolved_turns}
        try:
            import inspect as _inspect

            sig = _inspect.signature(manager.run_swarm)
            if "mode" in sig.parameters:
                run_kwargs["mode"] = mode
            if "cancel_event" in sig.parameters and cancel_event is not None:
                run_kwargs["cancel_event"] = cancel_event
        except (TypeError, ValueError):
            pass
        return await manager.run_swarm(task, **run_kwargs)


__all__ = [
    "DEFAULT_SWARM_ROLES",
    "SubagentSwarmOrchestrator",
    "build_swarm_role_prompt",
    "notify_swarm_visualizer",
    "parse_swarm_roles",
]
