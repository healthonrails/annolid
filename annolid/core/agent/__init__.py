"""Core (GUI-free) agent orchestration primitives.

Note: this module uses lazy imports so that lightweight subpackages like
`annolid.core.agent.tools` can be imported without pulling in video/ML
dependencies during module import time.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .behavior_engine import (
        BehaviorEngine,
        BehaviorEngineConfig,
        BehaviorEvent,
        BehaviorUpdate,
    )
    from .bus import AgentBusService, InboundMessage, MessageBus, OutboundMessage
    from .channels import (
        BaseChannel,
        ChannelManager,
        DiscordChannel,
        EmailChannel,
        SlackChannel,
        TelegramChannel,
        WhatsAppChannel,
        WhatsAppPythonBridge,
        WhatsAppWebhookServer,
        markdown_to_telegram_html,
    )
    from .config import (
        AgentConfig,
        AgentDefaults,
        AgentsConfig,
        ExecToolConfig,
        ProviderConfig,
        ToolsConfig,
        get_config_path,
        load_config,
        save_config,
    )
    from .context import AgentContextBuilder
    from .cron import (
        CronJob,
        CronJobState,
        CronPayload,
        CronSchedule,
        CronService,
        CronStore,
        compute_next_run,
    )
    from .frame_source import FrameSource
    from .heartbeat import (
        DEFAULT_HEARTBEAT_INTERVAL_S,
        HEARTBEAT_OK_TOKEN,
        HEARTBEAT_PROMPT,
        HeartbeatResult,
        HeartbeatService,
        is_heartbeat_empty,
    )
    from .loop import (
        AgentLoop,
        AgentLoopResult,
        AgentMemoryConfig,
        AgentToolRun,
        InMemorySessionStore,
        SessionStoreProtocol,
    )
    from .memory import AgentMemoryStore
    from .orchestrator import AnnolidAgent
    from .pipeline import AgentPipelineConfig
    from .providers import (
        LLMProvider,
        LLMResponse,
        OpenAICompatProvider,
        OpenAICompatResolved,
        OpenAICompatTranscriptionProvider,
        ToolCallRequest,
        UnifiedLLMProvider,
        resolve_openai_compat,
    )
    from .runner import AgentRunConfig, AgentRunner
    from .scheduler import ScheduledTask, TaskScheduler
    from .service import AgentServiceResult, run_agent_to_results
    from .session_manager import (
        AgentSession,
        AgentSessionManager,
        PersistentSessionStore,
    )
    from .skills import AgentSkillsLoader
    from .subagent import SubagentManager, SubagentTask, build_subagent_tools_registry
    from .track_store import TrackStore
    from .utils import (
        ensure_dir,
        get_agent_data_path,
        get_agent_workspace_path,
        get_memory_path,
        get_sessions_path,
        get_skills_path,
        parse_session_key,
        safe_filename,
        timestamp,
        today_date,
        truncate_string,
    )
    from .workspace_bootstrap import bootstrap_workspace, prune_bootstrap_workspace

_EXPORTS: dict[str, str] = {
    "AgentBusService": ".bus",
    "AgentConfig": ".config",
    "AgentContextBuilder": ".context",
    "AgentDefaults": ".config",
    "AgentLoop": ".loop",
    "AgentLoopResult": ".loop",
    "AgentMemoryConfig": ".loop",
    "AgentMemoryStore": ".memory",
    "AgentPipelineConfig": ".pipeline",
    "AgentRunConfig": ".runner",
    "AgentRunner": ".runner",
    "AgentServiceResult": ".service",
    "AgentSession": ".session_manager",
    "AgentSessionManager": ".session_manager",
    "AgentSkillsLoader": ".skills",
    "AgentToolRun": ".loop",
    "AgentsConfig": ".config",
    "AnnolidAgent": ".orchestrator",
    "BaseChannel": ".channels",
    "BehaviorEngine": ".behavior_engine",
    "BehaviorEngineConfig": ".behavior_engine",
    "BehaviorEvent": ".behavior_engine",
    "BehaviorUpdate": ".behavior_engine",
    "ChannelManager": ".channels",
    "CronJob": ".cron",
    "CronJobState": ".cron",
    "CronPayload": ".cron",
    "CronSchedule": ".cron",
    "CronService": ".cron",
    "CronStore": ".cron",
    "DEFAULT_HEARTBEAT_INTERVAL_S": ".heartbeat",
    "DiscordChannel": ".channels",
    "EmailChannel": ".channels",
    "ExecToolConfig": ".config",
    "FrameSource": ".frame_source",
    "HEARTBEAT_OK_TOKEN": ".heartbeat",
    "HEARTBEAT_PROMPT": ".heartbeat",
    "HeartbeatResult": ".heartbeat",
    "HeartbeatService": ".heartbeat",
    "InMemorySessionStore": ".loop",
    "InboundMessage": ".bus",
    "LLMProvider": ".providers",
    "LLMResponse": ".providers",
    "MessageBus": ".bus",
    "OpenAICompatProvider": ".providers",
    "OpenAICompatResolved": ".providers",
    "OpenAICompatTranscriptionProvider": ".providers",
    "OutboundMessage": ".bus",
    "PersistentSessionStore": ".session_manager",
    "ProviderConfig": ".config",
    "ScheduledTask": ".scheduler",
    "SessionStoreProtocol": ".loop",
    "SlackChannel": ".channels",
    "SubagentManager": ".subagent",
    "SubagentTask": ".subagent",
    "TaskScheduler": ".scheduler",
    "TelegramChannel": ".channels",
    "ToolCallRequest": ".providers",
    "ToolsConfig": ".config",
    "TrackStore": ".track_store",
    "UnifiedLLMProvider": ".providers",
    "WhatsAppChannel": ".channels",
    "WhatsAppPythonBridge": ".channels",
    "WhatsAppWebhookServer": ".channels",
    "bootstrap_workspace": ".workspace_bootstrap",
    "build_subagent_tools_registry": ".subagent",
    "compute_next_run": ".cron",
    "ensure_dir": ".utils",
    "get_agent_data_path": ".utils",
    "get_agent_workspace_path": ".utils",
    "get_config_path": ".config",
    "get_memory_path": ".utils",
    "get_sessions_path": ".utils",
    "get_skills_path": ".utils",
    "is_heartbeat_empty": ".heartbeat",
    "load_config": ".config",
    "markdown_to_telegram_html": ".channels",
    "parse_session_key": ".utils",
    "prune_bootstrap_workspace": ".workspace_bootstrap",
    "resolve_openai_compat": ".providers",
    "run_agent_to_results": ".service",
    "safe_filename": ".utils",
    "save_config": ".config",
    "timestamp": ".utils",
    "today_date": ".utils",
    "truncate_string": ".utils",
}

__all__ = [
    "AgentBusService",
    "AgentConfig",
    "AgentContextBuilder",
    "AgentDefaults",
    "AgentLoop",
    "AgentLoopResult",
    "AgentMemoryConfig",
    "AgentMemoryStore",
    "AgentPipelineConfig",
    "AgentRunConfig",
    "AgentRunner",
    "AgentServiceResult",
    "AgentSession",
    "AgentSessionManager",
    "AgentSkillsLoader",
    "AgentToolRun",
    "AgentsConfig",
    "AnnolidAgent",
    "BaseChannel",
    "BehaviorEngine",
    "BehaviorEngineConfig",
    "BehaviorEvent",
    "BehaviorUpdate",
    "ChannelManager",
    "CronJob",
    "CronJobState",
    "CronPayload",
    "CronSchedule",
    "CronService",
    "CronStore",
    "DEFAULT_HEARTBEAT_INTERVAL_S",
    "DiscordChannel",
    "EmailChannel",
    "ExecToolConfig",
    "FrameSource",
    "HEARTBEAT_OK_TOKEN",
    "HEARTBEAT_PROMPT",
    "HeartbeatResult",
    "HeartbeatService",
    "InMemorySessionStore",
    "InboundMessage",
    "LLMProvider",
    "LLMResponse",
    "MessageBus",
    "OpenAICompatProvider",
    "OpenAICompatResolved",
    "OpenAICompatTranscriptionProvider",
    "OutboundMessage",
    "PersistentSessionStore",
    "ProviderConfig",
    "ScheduledTask",
    "SessionStoreProtocol",
    "SlackChannel",
    "SubagentManager",
    "SubagentTask",
    "TaskScheduler",
    "TelegramChannel",
    "ToolCallRequest",
    "ToolsConfig",
    "TrackStore",
    "UnifiedLLMProvider",
    "WhatsAppChannel",
    "WhatsAppPythonBridge",
    "WhatsAppWebhookServer",
    "bootstrap_workspace",
    "build_subagent_tools_registry",
    "compute_next_run",
    "ensure_dir",
    "get_agent_data_path",
    "get_agent_workspace_path",
    "get_config_path",
    "get_memory_path",
    "get_sessions_path",
    "get_skills_path",
    "is_heartbeat_empty",
    "load_config",
    "markdown_to_telegram_html",
    "parse_session_key",
    "prune_bootstrap_workspace",
    "resolve_openai_compat",
    "run_agent_to_results",
    "safe_filename",
    "save_config",
    "timestamp",
    "today_date",
    "truncate_string",
]


def __getattr__(name: str) -> Any:
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_path, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
