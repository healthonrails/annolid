from __future__ import annotations

import asyncio
import inspect
from typing import Any, Awaitable, Callable

from annolid.core.agent.swarm_budget import resolve_swarm_turn_budget

from .function_base import FunctionTool


class SwarmTool(FunctionTool):
    def __init__(
        self,
        run_swarm_callback: Callable[..., Awaitable[str] | str] | None = None,
    ):
        self._run_swarm_callback = run_swarm_callback

    def set_swarm_callback(
        self, callback: Callable[..., Awaitable[str] | str] | None
    ) -> None:
        self._run_swarm_callback = callback

    @property
    def name(self) -> str:
        return "run_swarm"

    @property
    def description(self) -> str:
        return (
            "Launch a multi-agent swarm to collaborate on a complex task. "
            "Use this when a task is too complex for a single agent or requires multiple perspectives "
            "(e.g., Planning, Researching, Coding, Reviewing, Architecture, Performance, Security). "
            "Supports both sequential 'round_robin' and parallel 'chief_of_staff' fan-out topologies. "
            "You MUST use this tool to spawn subagents for 'brainstorming', 'roundtable' discussions, debates, or collaborative reviews. "
            "Do NOT simulate, roleplay, or transcribe the discussion yourself in text; always use this tool so the system can track subagent progress and display them in the COMMAND CENTER. "
            "The swarm will work autonomously and return a final consolidated answer with consensus on roadmap and priorities."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "A clear, detailed description of the objective the swarm needs to accomplish.",
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum number of turn cycles the swarm is allowed to take (default: 8).",
                    "default": 8,
                },
                "agents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of agent roles/names to participate (e.g. ['ChiefOfStaff', 'Architecture', 'Security', 'Reviewer']). If omitted, uses default roles.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["round_robin", "chief_of_staff"],
                    "description": "Topology mode: 'round_robin' (sequential) or 'chief_of_staff' (Chief plans, specialists run in parallel, Reviewer gates).",
                    "default": "round_robin",
                },
            },
            "required": ["task"],
        }

    async def execute(
        self,
        task: str,
        max_turns: int = 8,
        agents: list[str] | None = None,
        mode: str = "round_robin",
        **kwargs: Any,
    ) -> str:
        del kwargs
        if self._run_swarm_callback is None:
            return "Error: swarm callback not configured in AgentLoop"

        try:
            resolved_turns = resolve_swarm_turn_budget(
                task,
                max_turns,
                agent_count=len(agents or []),
            )
            cb_kwargs: dict[str, Any] = {}
            try:
                sig = inspect.signature(self._run_swarm_callback)
                if "mode" in sig.parameters:
                    cb_kwargs["mode"] = str(mode or "round_robin")
                if "resolve_budget" in sig.parameters:
                    # Avoid double turn-budget inflation when SwarmTool already resolved it.
                    cb_kwargs["resolve_budget"] = False
            except (TypeError, ValueError):
                pass
            ret = self._run_swarm_callback(task, resolved_turns, agents, **cb_kwargs)
        except Exception as exc:
            return f"Error triggering swarm: {exc}"

        if asyncio.iscoroutine(ret):
            return str(await ret)
        return str(ret)
