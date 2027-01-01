from __future__ import annotations

import asyncio
import inspect
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from contextlib import suppress
from typing import Any, Awaitable, Callable, Collection, Dict, List, Optional, Protocol

from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.stream_progress import strip_think_tags

logger = logging.getLogger(__name__)

_NEGATED_TASK_COMPLETE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|not\s+yet|not|cannot|can't|avoid|without|before)\s+"
    r"(?:say|saying|write|writing|output|outputting|include|including|declare|declaring|mark|marking)?\s*"
    r"['\"`]?task\s+complete['\"`]?",
    re.IGNORECASE,
)
_TASK_COMPLETE_RE = re.compile(r"\bTASK\s+COMPLETE\b")

_ACTIVE_SWARMS_LOCK = threading.Lock()
_ACTIVE_SWARMS: Dict[str, Dict[str, Any]] = {}


def list_active_swarms() -> List[Dict[str, Any]]:
    """Return a snapshot of currently running swarm executions."""
    with _ACTIVE_SWARMS_LOCK:
        rows: List[Dict[str, Any]] = []
        now = time.monotonic()
        for swarm_id, info in _ACTIVE_SWARMS.items():
            started = float(info.get("started_at") or now)
            rows.append(
                {
                    "swarm_id": swarm_id,
                    "task": str(info.get("task") or "")[:160],
                    "mode": str(info.get("mode") or "round_robin"),
                    "agents": list(info.get("agents") or []),
                    "status": str(info.get("status") or "running"),
                    "elapsed_s": round(max(0.0, now - started), 1),
                    "cancelled": bool(
                        info.get("cancel_event") is not None
                        and info["cancel_event"].is_set()
                    ),
                }
            )
        return rows


def cancel_active_swarm(swarm_id: Optional[str] = None) -> List[str]:
    """Signal cooperative cancellation for one or all active swarms."""
    cancelled_ids: List[str] = []
    with _ACTIVE_SWARMS_LOCK:
        targets = (
            [swarm_id]
            if swarm_id and swarm_id in _ACTIVE_SWARMS
            else ([] if swarm_id else list(_ACTIVE_SWARMS.keys()))
        )
        for sid in targets:
            info = _ACTIVE_SWARMS.get(sid)
            if not info:
                continue
            ev = info.get("cancel_event")
            if ev is not None:
                ev.set()
            info["status"] = "cancelling"
            cancelled_ids.append(sid)
    return cancelled_ids


@dataclass
class SwarmBlackboard:
    """Structured shared workspace for inter-agent artifacts, plans, and handoffs."""

    plan: str = ""
    artifacts: Dict[str, str] = field(default_factory=dict)
    findings: List[Dict[str, str]] = field(default_factory=list)
    handoffs: List[Dict[str, str]] = field(default_factory=list)
    verdicts: List[Dict[str, str]] = field(default_factory=list)

    def record_finding(self, *, agent: str, role: str, summary: str) -> None:
        text = str(summary or "").strip()
        if not text:
            return
        self.findings.append({"agent": agent, "role": role, "summary": text[:1200]})
        if len(self.findings) > 48:
            self.findings = self.findings[-48:]

    def record_handoff(self, *, sender: str, recipient: str, note: str) -> None:
        text = str(note or "").strip()
        if not text:
            return
        self.handoffs.append({"from": sender, "to": recipient, "note": text[:600]})
        if len(self.handoffs) > 24:
            self.handoffs = self.handoffs[-24:]

    def put_artifact(self, key: str, value: str) -> None:
        k = str(key or "").strip()
        if k:
            self.artifacts[k] = str(value or "")[:4000]

    def record_verdict(self, *, agent: str, verdict: str) -> None:
        text = str(verdict or "").strip()
        if text:
            self.verdicts.append({"agent": agent, "verdict": text[:600]})

    def render_markdown(self, *, max_chars: int = 4000) -> str:
        sections: List[str] = []
        if self.plan.strip():
            sections.append(f"## Coordinator Plan\n{self.plan.strip()[:1200]}")
        if self.artifacts:
            art_lines = [
                f"- `{k}`: {v[:240]}" for k, v in list(self.artifacts.items())[-8:]
            ]
            sections.append("## Shared Artifacts\n" + "\n".join(art_lines))
        if self.findings:
            find_lines = [
                f"- **{row['agent']} ({row['role']})**: {row['summary'][:280]}"
                for row in self.findings[-8:]
            ]
            sections.append("## Specialist Findings\n" + "\n".join(find_lines))
        if self.handoffs:
            h_lines = [
                f"- {row['from']} -> {row['to']}: {row['note'][:200]}"
                for row in self.handoffs[-6:]
            ]
            sections.append("## Inter-Agent Handoffs\n" + "\n".join(h_lines))
        if self.verdicts:
            v_lines = [
                f"- **{row['agent']}**: {row['verdict'][:220]}"
                for row in self.verdicts[-4:]
            ]
            sections.append("## Review Verdicts\n" + "\n".join(v_lines))
        if not sections:
            return ""
        body = "# Shared Swarm Blackboard\n" + "\n\n".join(sections)
        if len(body) <= max_chars:
            return body
        return body[: max(256, max_chars - 24)].rstrip() + "\n...[blackboard truncated]"


class _SupportsRun(Protocol):
    async def run(self, *args: Any, **kwargs: Any) -> Any: ...


@dataclass
class SwarmAgent:
    """Configuration for a single swarm participant."""

    name: str
    role: str
    system_prompt: str
    loop_factory: Callable[[], _SupportsRun | Awaitable[_SupportsRun]]

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str,
        loop_factory: Callable[
            [],
            AgentLoop
            | _SupportsRun
            | asyncio.Future[AgentLoop]
            | asyncio.Task[AgentLoop],
        ],
    ):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.loop_factory = loop_factory
        self.session_id = f"swarm:{name}"


class SwarmManager:
    """Orchestrates multiple agents to collaborate on complex tasks."""

    def __init__(
        self,
        *,
        max_context_chars: int = 24000,
        max_turn_output_chars: int = 24000,
        completion_agents: Collection[str] | None = None,
    ):
        self.agents: Dict[str, SwarmAgent] = {}
        self.history: List[Dict[str, str]] = []
        self.blackboard: SwarmBlackboard = SwarmBlackboard()
        self.max_context_chars = max(4000, int(max_context_chars))
        self.max_turn_output_chars = max(2000, int(max_turn_output_chars))
        self.completion_agents: set[str] | None = (
            {
                str(name).strip().lower()
                for name in completion_agents
                if str(name).strip()
            }
            if completion_agents is not None
            else None
        )

    @staticmethod
    def _is_task_complete_signal(content: str) -> bool:
        """Return True when ``content`` affirmatively declares ``TASK COMPLETE``."""
        text = strip_think_tags(str(content or ""))
        if not _TASK_COMPLETE_RE.search(text):
            return False
        stripped = _NEGATED_TASK_COMPLETE_RE.sub("", text)
        return bool(_TASK_COMPLETE_RE.search(stripped))

    def register_agent(self, agent: SwarmAgent) -> None:
        self.agents[agent.name] = agent

    async def _resolve_loop(self, agent: SwarmAgent) -> _SupportsRun:
        candidate = agent.loop_factory()
        if inspect.isawaitable(candidate):
            candidate = await candidate
        if not hasattr(candidate, "run"):
            raise TypeError(
                f"loop_factory for agent '{agent.name}' did not return a loop-like object with .run()."
            )
        return candidate  # type: ignore[return-value]

    async def _close_loop(self, loop: Any) -> None:
        close = getattr(loop, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                with suppress(Exception):
                    await result
            return
        aclose = getattr(loop, "aclose", None)
        if callable(aclose):
            result = aclose()
            if inspect.isawaitable(result):
                with suppress(Exception):
                    await result

    @staticmethod
    def _shorten_text(text: str, limit: int = 700) -> str:
        value = " ".join(str(text or "").split()).strip()
        if not value:
            return ""
        if len(value) <= limit:
            return value
        head = max(120, int(limit * 0.6))
        tail = max(80, min(int(limit * 0.25), limit - head - 6))
        return f"{value[:head].rstrip()} ... {value[-tail:].lstrip()}"

    @staticmethod
    def _summarize_context_entries(
        entries: List[Dict[str, str]],
        *,
        latest_turn_limit: int = 0,
    ) -> str:
        if not entries:
            return ""
        counts: Dict[str, int] = {}
        latest_by_agent: Dict[str, str] = {}
        latest_error_by_agent: Dict[str, str] = {}
        recent_lines: List[str] = []
        for entry in entries:
            agent = str(entry.get("agent") or "").strip()
            role = str(entry.get("role") or "").strip()
            kind = str(entry.get("kind") or "turn").strip().lower()
            content = str(entry.get("content") or "").strip()
            if not agent:
                continue
            counts[agent] = counts.get(agent, 0) + 1
            snippet = SwarmManager._shorten_text(content, 520)
            if kind == "error":
                latest_error_by_agent[agent] = snippet
            else:
                latest_by_agent[agent] = snippet
                latest_error_by_agent.pop(agent, None)
            prefix = f"{agent} ({role})" if role else agent
            recent_lines.append(f"- {prefix}: {snippet}")

        recent_lines = recent_lines[-6:]

        latest_full_turn = ""
        if latest_turn_limit > 0:
            for entry in reversed(entries):
                if str(entry.get("kind") or "turn").strip().lower() == "turn":
                    latest_agent = str(entry.get("agent") or "").strip()
                    latest_role = str(entry.get("role") or "").strip()
                    raw_content = str(entry.get("content") or "").strip()
                    if latest_agent and raw_content:
                        label = (
                            f"{latest_agent} ({latest_role})"
                            if latest_role
                            else latest_agent
                        )
                        latest_full_turn = (
                            f"# Latest Contribution ({label})\n"
                            + SwarmManager._shorten_text(raw_content, latest_turn_limit)
                        )
                        break

        condensed: List[str] = []
        for agent in sorted(counts):
            role = ""
            for entry in reversed(entries):
                if str(entry.get("agent") or "").strip() == agent:
                    role = str(entry.get("role") or "").strip()
                    break
            latest = latest_by_agent.get(agent, "")
            latest_error = latest_error_by_agent.get(agent, "")
            parts = [f"{agent}"]
            if role:
                parts.append(f"role={role}")
            parts.append(f"turns={counts[agent]}")
            if latest_error:
                parts.append(f"latest_error={latest_error}")
            elif latest:
                parts.append(f"latest={latest}")
            condensed.append("; ".join(parts))

        sections: List[str] = []
        if recent_lines:
            sections.append("# Recent Swarm Turns\n" + "\n".join(recent_lines))
        if condensed:
            sections.append(
                "# Condensed Agent State\n"
                + "\n".join(f"- {line}" for line in condensed)
            )
        if latest_full_turn:
            sections.append(latest_full_turn)
        return "\n\n".join(sections).strip()

    def _build_swarm_context(self, task: str) -> str:
        base = f"# Swarm Task\n{task.strip()}\n"
        latest_limit = (
            min(6000, int(self.max_context_chars) // 3)
            if int(self.max_context_chars) >= 4000
            else 0
        )
        summary = self._summarize_context_entries(
            self.history, latest_turn_limit=latest_limit
        )
        if summary:
            base = f"{base}\n{summary}"
        has_structured_blackboard = bool(
            self.blackboard.plan.strip()
            or self.blackboard.artifacts
            or self.blackboard.handoffs
            or self.blackboard.verdicts
        )
        if has_structured_blackboard:
            blackboard_md = self.blackboard.render_markdown(
                max_chars=min(4000, max(1200, int(self.max_context_chars) // 3))
            )
            if blackboard_md:
                base = f"{base}\n\n{blackboard_md}"
        compact = base.strip()
        if len(compact) <= self.max_context_chars:
            return compact
        return self._shorten_text(compact, self.max_context_chars)

    def _record_context_entry(
        self,
        *,
        agent: str,
        role: str,
        kind: str,
        content: str,
    ) -> None:
        self.history.append(
            {
                "agent": agent,
                "role": role,
                "kind": kind,
                "content": content,
            }
        )
        if len(self.history) > 128:
            self.history = self.history[-128:]

    @staticmethod
    def _resolve_visualizer_callbacks() -> tuple[
        Callable[[], None], Callable[..., None]
    ]:
        """Resolve optional Three.js swarm visualizer callbacks without hard GUI coupling."""
        try:
            import importlib

            mod = importlib.import_module("annolid.gui.widgets.threejs_viewer_server")
            return getattr(mod, "clear_swarm_state"), getattr(mod, "update_swarm_node")
        except (ImportError, AttributeError):

            def _noop_clear() -> None:
                pass

            def _noop_update(
                node_id: str,
                status: str,
                current_task: str,
                **_kwargs: Any,
            ) -> None:
                del node_id, status, current_task, _kwargs

            return _noop_clear, _noop_update

    @staticmethod
    def _cancel_requested(cancel_event: Any) -> bool:
        if cancel_event is None:
            return False
        checker = getattr(cancel_event, "is_set", None)
        return bool(checker()) if callable(checker) else bool(cancel_event)

    async def _run_agent_step(
        self,
        *,
        agent: SwarmAgent,
        loop: _SupportsRun,
        swarm_prompt: str,
        previous_agent_name: str,
        update_swarm_node: Callable[..., None],
        cancel_event: Any = None,
    ) -> tuple[bool, str]:
        """Run one agent step with visualizer telemetry and optional cancellation."""

        def _progress_cb(
            text: str,
            p_agent: str = previous_agent_name,
            agent_name: str = agent.name,
        ) -> None:
            try:
                thinking_match = ""
                if text.strip().startswith("<think>"):
                    thinking_match = (
                        text.replace("<think>", "").replace("</think>", "").strip()
                    )
                short_thought = (
                    (thinking_match[:100] + "...")
                    if len(thinking_match) > 100
                    else thinking_match
                )
                short_task = (text[:40] + "...") if len(text) > 40 else text
                update_swarm_node(
                    agent_name.lower(),
                    "active",
                    f"Thinking: {short_task}",
                    thinking=short_thought,
                    parent=p_agent.lower() if p_agent else "",
                )
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating swarm visualizer progress for %s",
                    agent_name,
                    exc_info=True,
                )

        turn_started = time.perf_counter()
        try:
            update_swarm_node(
                agent.name.lower(),
                "active",
                "Thinking...",
                parent=previous_agent_name.lower() if previous_agent_name else "",
                turn_latency_ms=None,
            )
            run_kwargs: Dict[str, Any] = {
                "session_id": agent.session_id,
                "system_prompt": agent.system_prompt,
                "use_memory": False,
                "on_progress": _progress_cb,
                "inbound_metadata": {"parent_id": previous_agent_name},
            }
            if cancel_event is not None:
                try:
                    sig = inspect.signature(loop.run)
                    if "cancel_event" in sig.parameters:
                        run_kwargs["cancel_event"] = cancel_event
                except (TypeError, ValueError):
                    pass
            result = await loop.run(swarm_prompt, **run_kwargs)
        except Exception as exc:
            turn_latency_ms = (time.perf_counter() - turn_started) * 1000.0
            try:
                update_swarm_node(
                    agent.name.lower(),
                    "idle",
                    "Awaiting Tasks",
                    output=f"[ERROR] {exc}",
                    turn_latency_ms=turn_latency_ms,
                )
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed updating swarm visualizer error state for %s",
                    agent.name,
                    exc_info=True,
                )
            return False, str(exc)

        turn_latency_ms = (time.perf_counter() - turn_started) * 1000.0
        content = str(getattr(result, "content", "") or "").strip()
        clean_output = content
        thinking_block = ""
        if "<think>" in content and "</think>" in content:
            parts = content.split("</think>", 1)
            thinking_block = parts[0].replace("<think>", "").strip()
            clean_output = parts[1].strip()
        try:
            update_swarm_node(
                agent.name.lower(),
                "idle",
                "Awaiting Tasks",
                thinking=(
                    thinking_block[:100] + "..."
                    if len(thinking_block) > 100
                    else thinking_block
                ),
                output=(
                    clean_output[:150] + "..."
                    if len(clean_output) > 150
                    else clean_output
                ),
                turn_latency_ms=turn_latency_ms,
            )
        except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
            logger.debug(
                "Failed updating swarm visualizer turn result for %s",
                agent.name,
                exc_info=True,
            )
        max_turn_chars = max(2000, int(getattr(self, "max_turn_output_chars", 24000)))
        if len(content) > max_turn_chars:
            half = max_turn_chars // 2
            content = content[:half] + "\n... [TRUNCATED] ...\n" + content[-half:]
        return True, content

    def _split_chief_and_specialists(
        self,
    ) -> tuple[SwarmAgent, List[SwarmAgent], Optional[SwarmAgent]]:
        """Identify Chief-of-Staff lead, parallel specialists, and optional Reviewer."""
        ordered = list(self.agents.values())
        if len(ordered) <= 2:
            return ordered[0], ordered[1:], None
        chief = ordered[0]
        for candidate in ordered:
            low = candidate.name.strip().lower()
            if any(
                k in low
                for k in ("chief", "coordinator", "lead", "planner", "architect")
            ):
                chief = candidate
                break
        reviewer: Optional[SwarmAgent] = None
        for candidate in reversed(ordered):
            if candidate is chief:
                continue
            low = candidate.name.strip().lower()
            if any(k in low for k in ("review", "critic", "verif", "qa", "audit")):
                reviewer = candidate
                break
        specialists = [a for a in ordered if a is not chief and a is not reviewer]
        if not specialists and reviewer is not None:
            specialists = [reviewer]
            reviewer = None
        return chief, specialists, reviewer

    async def run_swarm(
        self,
        task: str,
        max_turns: int = 8,
        *,
        mode: str = "round_robin",
        cancel_event: Any = None,
    ) -> str:
        """
        Runs a collaborative swarm loop where agents collaborate via a shared blackboard.

        Modes:
        - ``round_robin`` (default): sequential multi-turn collaboration across all roles.
        - ``chief_of_staff``: Grok-Bot-inspired hierarchical topology where the Chief-of-Staff
          plans, specialists execute concurrently in parallel fan-out, and a Reviewer/Chief
          synthesizes and verifies before declaring ``TASK COMPLETE``.
        """
        clear_swarm_state, update_swarm_node = self._resolve_visualizer_callbacks()

        if not self.agents:
            return "No agents registered in swarm."
        if max_turns <= 0:
            return "Swarm max turns must be greater than 0."

        swarm_mode = str(mode or "round_robin").strip().lower()
        if swarm_mode not in {"round_robin", "chief_of_staff"}:
            swarm_mode = "round_robin"

        local_cancel = cancel_event if cancel_event is not None else threading.Event()
        swarm_id = f"swarm-{uuid.uuid4().hex[:8]}"
        with _ACTIVE_SWARMS_LOCK:
            _ACTIVE_SWARMS[swarm_id] = {
                "task": str(task or ""),
                "mode": swarm_mode,
                "agents": list(self.agents.keys()),
                "status": "running",
                "started_at": time.monotonic(),
                "cancel_event": local_cancel,
            }

        self.history = []
        self.blackboard = SwarmBlackboard()
        current_context = self._build_swarm_context(task)
        output = f"Starting swarm ({swarm_mode}) with task: {task}\n"
        previous_agent_name = ""
        resolved_loops: Dict[str, _SupportsRun] = {}
        turns_used = 0
        completed = False
        timed_out = False
        cancelled = False
        final_output = output

        try:
            clear_swarm_state()
        except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
            logger.debug("Failed clearing swarm visualizer state", exc_info=True)

        for agent in self.agents.values():
            try:
                update_swarm_node(agent.name.lower(), "idle", "Awaiting Tasks")
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed initializing swarm visualizer node for %s",
                    agent.name,
                    exc_info=True,
                )
        try:
            for agent in self.agents.values():
                if self._cancel_requested(local_cancel):
                    cancelled = True
                    break
                try:
                    resolved_loops[agent.name] = await self._resolve_loop(agent)
                except Exception as exc:
                    error_block = (
                        f"\n--- {agent.name} ({agent.role}) ---\n[ERROR] {exc}\n"
                    )
                    output += error_block
                    self._record_context_entry(
                        agent=agent.name,
                        role=agent.role,
                        kind="error",
                        content=str(exc),
                    )
                    current_context = self._build_swarm_context(task)

            for turn in range(max_turns if resolved_loops else 0):
                if self._cancel_requested(local_cancel):
                    cancelled = True
                    break
                turns_used = turn + 1

                if swarm_mode == "chief_of_staff" and len(self.agents) >= 2:
                    chief, specialists, reviewer = self._split_chief_and_specialists()
                    # Phase 1: Chief-of-Staff plans & assigns specialist work
                    chief_loop = resolved_loops.get(chief.name)
                    if chief_loop is not None:
                        specialist_names = ", ".join(s.name for s in specialists)
                        chief_can_complete = (
                            self.completion_agents is None
                            or chief.name.strip().lower() in self.completion_agents
                        )
                        chief_prompt = (
                            f"You are the Chief-of-Staff ({chief.role}) coordinating an Agent Swarm.\n"
                            f"Specialists available for parallel execution: {specialist_names or 'none'}.\n\n"
                            f"Current Swarm Context:\n{current_context}\n\n"
                            "Synthesize the current state, outline concrete assignments for each specialist, "
                            "and record crisp action items."
                            + (
                                " If all specialist deliverables satisfy the task, conclude with 'TASK COMPLETE'."
                                if chief_can_complete and turn > 0
                                else " Do not declare TASK COMPLETE until specialists have contributed."
                            )
                        )
                        ok, content = await self._run_agent_step(
                            agent=chief,
                            loop=chief_loop,
                            swarm_prompt=chief_prompt,
                            previous_agent_name=previous_agent_name,
                            update_swarm_node=update_swarm_node,
                            cancel_event=local_cancel,
                        )
                        if ok:
                            output += (
                                f"\n--- {chief.name} ({chief.role}) ---\n{content}\n"
                            )
                            self.blackboard.plan = strip_think_tags(content)[:1200]
                            for spec in specialists:
                                self.blackboard.record_handoff(
                                    sender=chief.name,
                                    recipient=spec.name,
                                    note=f"Turn {turns_used} parallel assignment from Chief-of-Staff.",
                                )
                            self._record_context_entry(
                                agent=chief.name,
                                role=chief.role,
                                kind="turn",
                                content=content,
                            )
                            current_context = self._build_swarm_context(task)
                            previous_agent_name = chief.name
                            if (
                                chief_can_complete
                                and turn > 0
                                and self._is_task_complete_signal(content)
                            ):
                                final_output = (
                                    output + "\nSwarm reached consensus: TASK COMPLETE."
                                )
                                completed = True
                                break
                        else:
                            output += f"\n--- {chief.name} ({chief.role}) ---\n[ERROR] {content}\n"
                            self._record_context_entry(
                                agent=chief.name,
                                role=chief.role,
                                kind="error",
                                content=content,
                            )
                            current_context = self._build_swarm_context(task)

                    if self._cancel_requested(local_cancel):
                        cancelled = True
                        break

                    # Phase 2: Specialists execute in parallel fan-out
                    active_specialists = [
                        s for s in specialists if s.name in resolved_loops
                    ]
                    if active_specialists:
                        shared_snapshot = current_context

                        async def _run_spec(
                            spec: SwarmAgent,
                            *,
                            _snapshot: str = shared_snapshot,
                            _chief_name: str = chief.name,
                        ) -> tuple[SwarmAgent, bool, str]:
                            spec_prompt = (
                                f"You are specialist '{spec.name}' (role: {spec.role}) "
                                "running in parallel under the Chief-of-Staff.\n\n"
                                f"Shared Swarm Context:\n{_snapshot}\n\n"
                                "Deliver concrete, verifiable results for your role. "
                                "Do not terminate the swarm early."
                            )
                            ok_s, text_s = await self._run_agent_step(
                                agent=spec,
                                loop=resolved_loops[spec.name],
                                swarm_prompt=spec_prompt,
                                previous_agent_name=_chief_name,
                                update_swarm_node=update_swarm_node,
                                cancel_event=local_cancel,
                            )
                            return spec, ok_s, text_s

                        spec_results = await asyncio.gather(
                            *(_run_spec(spec) for spec in active_specialists)
                        )
                        for spec, ok_s, text_s in spec_results:
                            if ok_s:
                                output += (
                                    f"\n--- {spec.name} ({spec.role}) ---\n{text_s}\n"
                                )
                                clean_s = strip_think_tags(text_s)
                                self.blackboard.record_finding(
                                    agent=spec.name,
                                    role=spec.role,
                                    summary=clean_s,
                                )
                                self.blackboard.put_artifact(
                                    f"{spec.name.lower()}_turn_{turns_used}",
                                    clean_s,
                                )
                                self._record_context_entry(
                                    agent=spec.name,
                                    role=spec.role,
                                    kind="turn",
                                    content=text_s,
                                )
                                previous_agent_name = spec.name
                            else:
                                output += f"\n--- {spec.name} ({spec.role}) ---\n[ERROR] {text_s}\n"
                                self._record_context_entry(
                                    agent=spec.name,
                                    role=spec.role,
                                    kind="error",
                                    content=text_s,
                                )
                        current_context = self._build_swarm_context(task)

                    if self._cancel_requested(local_cancel):
                        cancelled = True
                        break

                    # Phase 3: Reviewer / Final Gate
                    gate_agent = reviewer or chief
                    gate_loop = resolved_loops.get(gate_agent.name)
                    if gate_loop is not None and (
                        reviewer is not None or turn == max_turns - 1
                    ):
                        gate_can_complete = (
                            self.completion_agents is None
                            or gate_agent.name.strip().lower() in self.completion_agents
                        )
                        gate_prompt = (
                            f"You are '{gate_agent.name}' ({gate_agent.role}) reviewing the parallel "
                            "specialist outputs on the shared blackboard.\n\n"
                            f"Current Swarm Context:\n{current_context}\n\n"
                            "Consolidate verified deliverables, flag any gaps, and "
                            + (
                                "include 'TASK COMPLETE' if the objective is fully satisfied."
                                if gate_can_complete
                                else "pass actionable feedback back to the swarm."
                            )
                        )
                        ok_g, text_g = await self._run_agent_step(
                            agent=gate_agent,
                            loop=gate_loop,
                            swarm_prompt=gate_prompt,
                            previous_agent_name=previous_agent_name,
                            update_swarm_node=update_swarm_node,
                            cancel_event=local_cancel,
                        )
                        if ok_g:
                            output += f"\n--- {gate_agent.name} ({gate_agent.role}) ---\n{text_g}\n"
                            self.blackboard.record_verdict(
                                agent=gate_agent.name,
                                verdict=strip_think_tags(text_g),
                            )
                            self._record_context_entry(
                                agent=gate_agent.name,
                                role=gate_agent.role,
                                kind="turn",
                                content=text_g,
                            )
                            current_context = self._build_swarm_context(task)
                            previous_agent_name = gate_agent.name
                            if gate_can_complete and self._is_task_complete_signal(
                                text_g
                            ):
                                final_output = (
                                    output + "\nSwarm reached consensus: TASK COMPLETE."
                                )
                                completed = True
                                break
                        else:
                            output += f"\n--- {gate_agent.name} ({gate_agent.role}) ---\n[ERROR] {text_g}\n"
                            self._record_context_entry(
                                agent=gate_agent.name,
                                role=gate_agent.role,
                                kind="error",
                                content=text_g,
                            )
                            current_context = self._build_swarm_context(task)
                    continue

                # Default round-robin mode
                for agent in self.agents.values():
                    if self._cancel_requested(local_cancel):
                        cancelled = True
                        break
                    loop = resolved_loops.get(agent.name)
                    if loop is None:
                        continue

                    can_complete = (
                        self.completion_agents is None
                        or agent.name.strip().lower() in self.completion_agents
                    )
                    completion_hint = (
                        "If the task is fully resolved, include 'TASK COMPLETE' in your output."
                        if can_complete
                        else "Focus strictly on your role; do not terminate the swarm early."
                    )
                    swarm_prompt = (
                        f"You are part of an Agent Swarm.\n"
                        f"Your role is: {agent.role}\n\n"
                        f"Current Swarm Context:\n{current_context}\n\n"
                        f"Please contribute to the task based on your role. "
                        f"{completion_hint}"
                    )
                    ok, content = await self._run_agent_step(
                        agent=agent,
                        loop=loop,
                        swarm_prompt=swarm_prompt,
                        previous_agent_name=previous_agent_name,
                        update_swarm_node=update_swarm_node,
                        cancel_event=local_cancel,
                    )
                    if not ok:
                        error_block = f"\n--- {agent.name} ({agent.role}) ---\n[ERROR] {content}\n"
                        output += error_block
                        self._record_context_entry(
                            agent=agent.name,
                            role=agent.role,
                            kind="error",
                            content=content,
                        )
                        current_context = self._build_swarm_context(task)
                        continue

                    turn_output = f"\n--- {agent.name} ({agent.role}) ---\n{content}\n"
                    output += turn_output
                    self.blackboard.record_finding(
                        agent=agent.name,
                        role=agent.role,
                        summary=strip_think_tags(content),
                    )
                    self._record_context_entry(
                        agent=agent.name,
                        role=agent.role,
                        kind="turn",
                        content=content,
                    )
                    current_context = self._build_swarm_context(task)
                    previous_agent_name = agent.name

                    if can_complete and self._is_task_complete_signal(content):
                        final_output = (
                            output + "\nSwarm reached consensus: TASK COMPLETE."
                        )
                        completed = True
                        break
                if completed or cancelled:
                    break

            if cancelled:
                final_output = output + "\nSwarm cancelled by user."
            elif not resolved_loops:
                final_output = (
                    output + "\nSwarm failed: no agent loops could be initialized."
                )
            elif not completed:
                final_output = output + "\nSwarm max turns reached."
                timed_out = True
        finally:
            with _ACTIVE_SWARMS_LOCK:
                _ACTIVE_SWARMS.pop(swarm_id, None)
            if turns_used > 0 or completed or timed_out:
                try:
                    from annolid.core.agent.swarm_budget import (
                        record_swarm_budget_observation,
                    )

                    record_swarm_budget_observation(
                        task,
                        requested_turns=max_turns,
                        used_turns=max(1, turns_used),
                        completed=completed,
                        timed_out=timed_out,
                        agent_count=len(self.agents),
                    )
                except (ImportError, OSError, ValueError, TypeError, RuntimeError):
                    logger.debug(
                        "Failed recording swarm budget observation",
                        exc_info=True,
                    )
            for loop in resolved_loops.values():
                with suppress(Exception):
                    await self._close_loop(loop)
        return final_output
