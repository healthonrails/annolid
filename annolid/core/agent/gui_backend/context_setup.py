from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List

from annolid.core.agent.config import load_config
from annolid.core.agent.tools import FunctionToolRegistry, register_nanobot_style_tools
from annolid.core.agent.tools.policy import (
    build_tool_permission_context,
    resolve_allowed_tools,
)
from annolid.core.agent.utils import get_agent_workspace_path


@dataclass(frozen=True)
class ExecutionPrerequisites:
    workspace: Path
    agent_cfg: Any
    allowed_read_roots: List[str]
    t_after_workspace: float
    t_after_config: float


@dataclass(frozen=True)
class ContextToolPreparation:
    tools: FunctionToolRegistry
    policy_profile: str
    policy_source: str
    t_before_register: float
    t_after_register: float
    t_before_policy: float
    t_after_policy: float
    permission_context: Any = None


def _detect_annolid_repo_root() -> Path | None:
    cur = Path(__file__).resolve()
    for parent in [cur] + list(cur.parents):
        if (parent / "pyproject.toml").exists() and (parent / ".git").exists():
            return parent
    return None


def _normalize_allowed_read_roots(read_roots: List[str]) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    defaults: list[str] = []
    repo_root = _detect_annolid_repo_root()
    if repo_root is not None:
        defaults.append(str(repo_root))
    for raw in [*defaults, *(read_roots or [])]:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            canonical = str(Path(text).expanduser().resolve())
        except Exception:
            canonical = text
        if canonical in seen:
            continue
        seen.add(canonical)
        ordered.append(canonical)
    return ordered


def load_execution_prerequisites() -> ExecutionPrerequisites:
    workspace = get_agent_workspace_path()
    t_after_workspace = time.perf_counter()
    agent_cfg = load_config()
    t_after_config = time.perf_counter()
    allowed_read_roots = _normalize_allowed_read_roots(
        list(getattr(agent_cfg.tools, "allowed_read_roots", []) or [])
    )
    return ExecutionPrerequisites(
        workspace=workspace,
        agent_cfg=agent_cfg,
        allowed_read_roots=allowed_read_roots,
        t_after_workspace=t_after_workspace,
        t_after_config=t_after_config,
    )


async def prepare_context_tools(
    *,
    include_tools: bool,
    workspace: Path,
    allowed_read_roots: List[str],
    agent_cfg: Any,
    register_gui_tools: Callable[[FunctionToolRegistry], None],
    provider: str,
    model: str,
    enable_web_tools: bool,
    always_disabled_tools: Iterable[str],
    web_tools: Iterable[str],
    resolve_policy: Callable[..., Any] = resolve_allowed_tools,
    default_videos_provider: Callable[[], Iterable[str]] | None = None,
) -> ContextToolPreparation:
    tools = FunctionToolRegistry()
    t_before_register = time.perf_counter()
    if include_tools:
        calendar_cfg = getattr(agent_cfg.tools, "calendar", None)
        box_cfg = getattr(agent_cfg.tools, "box", None)
        google_auth_cfg = getattr(agent_cfg.tools, "google_auth", None)
        exec_cfg = getattr(agent_cfg.tools, "exec", None)
        google_drive_enabled = bool(
            getattr(agent_cfg.tools, "google_drive_enabled", False)
        )
        google_colab_cfg = getattr(agent_cfg.tools, "google_colab", None)
        external_agents_cfg = getattr(agent_cfg.tools, "external_agents", None)
        await register_nanobot_style_tools(
            tools,
            allowed_dir=workspace,
            allowed_read_roots=allowed_read_roots,
            restrict_runtime_to_workspace=bool(
                getattr(agent_cfg.tools, "restrict_to_workspace", True)
            ),
            exec_timeout=int(getattr(exec_cfg, "timeout", 60)),
            exec_container_image=str(getattr(exec_cfg, "container_image", "") or ""),
            email_cfg=agent_cfg.tools.email,
            calendar_cfg=calendar_cfg,
            google_auth_cfg=google_auth_cfg,
            google_drive_enabled=google_drive_enabled,
            google_colab_cfg=google_colab_cfg,
            box_cfg=box_cfg,
            external_agents_cfg=external_agents_cfg,
            default_videos_provider=default_videos_provider,
        )
        register_gui_tools(tools)
    t_after_register = time.perf_counter()

    t_before_policy = time.perf_counter()
    policy_profile, policy_source, permission_context = apply_tool_policy_with_context(
        tools=tools,
        include_tools=include_tools,
        tools_cfg=agent_cfg.tools,
        provider=provider,
        model=model,
        enable_web_tools=enable_web_tools,
        always_disabled_tools=always_disabled_tools,
        web_tools=web_tools,
        resolve_policy=resolve_policy,
    )
    t_after_policy = time.perf_counter()

    return ContextToolPreparation(
        tools=tools,
        policy_profile=policy_profile,
        policy_source=policy_source,
        t_before_register=t_before_register,
        t_after_register=t_after_register,
        t_before_policy=t_before_policy,
        t_after_policy=t_after_policy,
        permission_context=permission_context,
    )


def apply_tool_policy_with_context(
    *,
    tools: FunctionToolRegistry,
    include_tools: bool,
    tools_cfg: Any,
    provider: str,
    model: str,
    enable_web_tools: bool,
    always_disabled_tools: Iterable[str],
    web_tools: Iterable[str],
    resolve_policy: Callable[..., Any] = resolve_allowed_tools,
) -> tuple[str, str, Any]:
    if not include_tools:
        return "none", "tool_intent_skip", None

    all_initial_names = list(tools.tool_names)
    disabled_tools = set(always_disabled_tools)
    if not enable_web_tools:
        disabled_tools.update(web_tools)
    for tool_name in disabled_tools:
        tools.unregister(tool_name)

    resolved_policy = resolve_policy(
        all_tool_names=tools.tool_names,
        tools_cfg=tools_cfg,
        provider=provider,
        model=model,
    )
    for tool_name in list(tools.tool_names):
        if tool_name not in resolved_policy.allowed_tools:
            tools.unregister(tool_name)
    permission_context = build_tool_permission_context(
        all_tool_names=[*all_initial_names, *sorted(disabled_tools)],
        resolved_policy=resolved_policy,
        extra_deny_patterns=sorted(disabled_tools),
    )
    return resolved_policy.profile, resolved_policy.source, permission_context


def apply_tool_policy(
    *,
    tools: FunctionToolRegistry,
    include_tools: bool,
    tools_cfg: Any,
    provider: str,
    model: str,
    enable_web_tools: bool,
    always_disabled_tools: Iterable[str],
    web_tools: Iterable[str],
    resolve_policy: Callable[..., Any] = resolve_allowed_tools,
) -> tuple[str, str]:
    profile, source, _permission_context = apply_tool_policy_with_context(
        tools=tools,
        include_tools=include_tools,
        tools_cfg=tools_cfg,
        provider=provider,
        model=model,
        enable_web_tools=enable_web_tools,
        always_disabled_tools=always_disabled_tools,
        web_tools=web_tools,
        resolve_policy=resolve_policy,
    )
    return profile, source
