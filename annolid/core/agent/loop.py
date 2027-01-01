from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
import os
from annolid.utils.logger import logger
import re
import time
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
)

from annolid.utils.llm_settings import (
    load_llm_settings,
    provider_kind,
    resolve_agent_runtime_config,
    resolve_llm_config,
)

from .context import AgentContextBuilder
from .context_compaction import (
    ContextCompactionDecision,
    has_unresolved_tool_tasks,
    plan_context_compaction,
)
from .mcp_manager import MCPConnectionManager
from .memory import AgentMemoryStore
from .memory_consolidator import (
    MIN_CONSOLIDATION_TRANSCRIPT_CHARS,
    REMEMBER_NOTE_RE,
    SessionMemoryConsolidator,
    fallback_history_entry,
    format_consolidation_transcript,
    format_memory_facts,
    is_valid_memory_update,
    normalize_history_entry,
    try_parse_json_object,
)
from .meta_learning import AgentMetaLearner
from .providers import (
    AntigravityCLIProvider,
    CodexCLIProvider,
    OpenAICodexProvider,
    OpenAICompatProvider,
    UnifiedLLMProvider,
    raise_for_error_response,
    resolve_antigravity_cli,
    resolve_codex_cli,
    resolve_openai_codex,
    resolve_openai_compat,
)
from .session_store import (
    AgentLoopResult as AgentLoopResult,
    AgentMemoryConfig as AgentMemoryConfig,
    AgentToolRun as AgentToolRun,
    InMemorySessionStore as InMemorySessionStore,
    SessionStoreProtocol as SessionStoreProtocol,
    build_initial_messages,
    build_turn_snapshot_payload,
    capture_anonymized_run_trace,
    capture_shadow_routing,
    emit_turn_profile_and_snapshot,
    extract_tools_used,
    finalize_turn_outputs,
    persist_early_user_turn,
    record_meta_learning_turn,
    record_turn_snapshot,
    resolve_system_prompt_content,
)
from .stream_progress import capture_iteration_thinking
from .subagent_orchestrator import SubagentSwarmOrchestrator, parse_swarm_roles
from .tool_call_utils import strip_tool_call_markup
from .tool_execution import (
    AgentToolExecutionMixin,
    StreamTokenProgressTracker,
    ThinkTagStreamParser as ThinkTagStreamParser,
    ToolExecutionContext as ToolExecutionContext,
    apply_reasoning_content,
    build_default_llm_callable,
    build_max_iterations_fallback_message,
    build_unknown_tool_recovery_message,
    execute_llm_cycle,
    get_tool_execution_context as get_tool_execution_context,
    handle_tool_calls_iteration,
    notify_text_tools_visualizer,
    reset_tool_execution_context as reset_tool_execution_context,
    resolve_empty_final_answer,
    set_tool_execution_context as set_tool_execution_context,
    tool_execution_context as tool_execution_context,
)
from .tool_selector import (
    ANALYTICS_INTENT_TOKENS,
    ANALYTICS_TOOL_NAMES,
    BROWSER_WORKFLOW_TOOL_NAMES,
    DEFAULT_TOOL_PRIORITY,
    DEFAULT_TOOL_SELECTION_MAX,
    TOOL_SELECTOR_STOPWORDS,
    ToolSchemaIndex as _ToolSchemaIndex,
    VCS_INTENT_TOKENS,
    VCS_TOOL_NAMES,
    WEB_INTENT_TOKENS,
)
from .tools import FunctionToolRegistry
from .tools.policy import (
    HIGH_RISK_INTENT_MARKERS,
    HIGH_RISK_TOOL_AUTOMATION,
    HIGH_RISK_TOOL_MESSAGING,
    HIGH_RISK_TOOL_RUNTIME_EXEC,
)

if TYPE_CHECKING:  # pragma: no cover
    from .subagent import SubagentManager

LLMCallable = Callable[
    [
        Sequence[Mapping[str, Any]],
        Sequence[Mapping[str, Any]],
        str,
        Optional[Callable[[str], None]],
    ],
    Awaitable[Mapping[str, Any]],
]
ProgressCallback = Callable[[str], Any]


class AgentLoop(AgentToolExecutionMixin):
    """OpenAI-compatible async tool loop inspired by nanobot/agent/loop.py.

    This loop is stateless by default: pass existing history in `history`.
    """

    _MIN_CONSOLIDATION_TRANSCRIPT_CHARS = MIN_CONSOLIDATION_TRANSCRIPT_CHARS
    _HIGH_RISK_INTENT_MARKERS = tuple(sorted(HIGH_RISK_INTENT_MARKERS))
    _HIGH_RISK_TOOL_MESSAGING = HIGH_RISK_TOOL_MESSAGING
    _HIGH_RISK_TOOL_RUNTIME_EXEC = HIGH_RISK_TOOL_RUNTIME_EXEC
    _HIGH_RISK_TOOL_AUTOMATION = HIGH_RISK_TOOL_AUTOMATION
    _HIGH_RISK_TOOL_RUNTIME_AUTOMATION = frozenset(
        {"automation_schedule", "spawn", "spawn_behavior_subagent"}
    )
    _FINAL_ANSWER_REPAIR_PROMPT = (
        "Provide the final user-facing answer now using only the tool results above. "
        "Do not call any more tools. Keep it concise, concrete, and directly actionable."
    )
    _MAX_TOOL_RESULT_CHARS_FOR_LLM = 32000
    _MAX_CONCURRENT_READ_ONLY_TOOLS = 4
    _CONTEXT_COMPACT_MAX_MESSAGES = 48
    _CONTEXT_COMPACT_MAX_NON_SYSTEM_MESSAGES = 36
    _CONTEXT_COMPACT_MAX_CHARS = 160_000

    _TOOL_SELECTOR_STOPWORDS: ClassVar[set[str]] = set(TOOL_SELECTOR_STOPWORDS)
    _DEFAULT_TOOL_SELECTION_MAX = DEFAULT_TOOL_SELECTION_MAX
    _WEB_INTENT_TOKENS = WEB_INTENT_TOKENS
    _VCS_INTENT_TOKENS = VCS_INTENT_TOKENS
    _VCS_TOOL_NAMES = VCS_TOOL_NAMES
    _ANALYTICS_INTENT_TOKENS = ANALYTICS_INTENT_TOKENS
    _ANALYTICS_TOOL_NAMES = ANALYTICS_TOOL_NAMES
    _DEFAULT_TOOL_PRIORITY = DEFAULT_TOOL_PRIORITY
    _REMEMBER_NOTE_RE = REMEMBER_NOTE_RE
    _POST_TOOL_SYSTEM_GUIDANCE = (
        "Use the tool results to decide the next best action. "
        "Either call another tool with concrete arguments or provide a concise "
        "final answer. For live web search requests, prefer native `web_search` "
        "or `web_fetch` first, and use MCP browser workflow as fallback: "
        "navigate to a search engine, type the query, snapshot/parse the results, "
        "then continue. For GUI web tasks, prefer `gui_web_run_steps`; "
        "for visual description of the current web view, prefer `gui_web_describe_view` "
        "before claiming browsing limits. Do not reveal private chain-of-thought."
    )
    _BROWSER_WORKFLOW_TOOL_NAMES = BROWSER_WORKFLOW_TOOL_NAMES
    _TOKENIZE_RE = re.compile(r"[a-zA-Z0-9_]+")

    def __init__(
        self,
        *,
        tools: FunctionToolRegistry,
        llm_callable: Optional[LLMCallable] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        profile: Optional[str] = None,
        max_iterations: Optional[int] = None,
        memory_config: Optional[AgentMemoryConfig] = None,
        memory_store: Optional[SessionStoreProtocol] = None,
        workspace: Optional[str] = None,
        allowed_read_roots: Optional[Sequence[str | Path]] = None,
        context_builder: Optional[AgentContextBuilder] = None,
        subagent_manager: Optional["SubagentManager"] = None,
        mcp_servers: Optional[Dict[str, Any]] = None,
        interleave_post_tool_guidance: bool = True,
        llm_timeout_seconds: Optional[float] = None,
        tool_timeout_seconds: Optional[float] = None,
        browser_first_for_web: bool = True,
        strict_runtime_tool_guard: bool = True,
        tool_permission_context: Optional[Any] = None,
        tool_approval_callback: Optional[
            Callable[[str, Dict[str, Any], str], Any]
        ] = None,
        max_selected_tools: Optional[int] = None,
    ) -> None:
        self._tools = tools
        self._tool_permission_context = tool_permission_context
        self._tool_approval_callback = tool_approval_callback
        self._max_selected_tools = max_selected_tools
        runtime_cfg = resolve_agent_runtime_config(profile=profile)
        self._max_iterations = (
            runtime_cfg.max_tool_iterations
            if max_iterations is None
            else max(1, int(max_iterations))
        )
        self._default_temperature = float(runtime_cfg.temperature)
        self._logger = logger
        self._memory_config = memory_config or AgentMemoryConfig(
            max_history_messages=runtime_cfg.max_history_messages,
            memory_window=runtime_cfg.memory_window,
        )
        self._memory_store = memory_store or InMemorySessionStore()
        self._workspace = workspace
        self._allowed_read_roots = tuple(str(p) for p in (allowed_read_roots or ()))
        self._context_builder = context_builder
        self._subagent_manager = subagent_manager
        self._mcp_manager = MCPConnectionManager(
            mcp_servers=mcp_servers,
            tools=self._tools,
            get_permission_context=lambda: self._tool_permission_context,
            on_tools_changed=self._invalidate_tool_cache,
            logger_obj=self._logger,
        )
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._interleave_post_tool_guidance = bool(interleave_post_tool_guidance)
        self._llm_timeout_seconds = (
            float(llm_timeout_seconds)
            if llm_timeout_seconds is not None and float(llm_timeout_seconds) > 0
            else None
        )
        self._tool_timeout_seconds = (
            float(tool_timeout_seconds)
            if tool_timeout_seconds is not None and float(tool_timeout_seconds) > 0
            else None
        )
        self._browser_first_for_web = bool(browser_first_for_web)
        self._strict_runtime_tool_guard = bool(strict_runtime_tool_guard)
        self._provider_impl: Optional[Any] = None
        self._shadow_mode_enabled = str(
            os.getenv("ANNOLID_AGENT_SHADOW_MODE", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._shadow_routing_policy = (
            str(os.getenv("ANNOLID_AGENT_SHADOW_ROUTING_POLICY", "default")).strip()
            or "default"
        )

        self._provider = provider
        self._model_override = model
        self._profile = profile
        self._llm_callable = llm_callable
        self._cached_tool_signature: Optional[tuple[tuple[str, str, str], ...]] = None
        self._cached_tool_index: List[_ToolSchemaIndex] = []
        self._cached_default_tools: List[Dict[str, Any]] = []

        if self._llm_callable is None:
            (
                self._llm_callable,
                self._resolved_model,
                self._provider_impl,
            ) = self._build_default_llm_callable(
                profile=profile,
                provider=provider,
                model=model,
            )
        else:
            self._resolved_model = model or "unknown"

        if self._context_builder is None and self._workspace:
            self._context_builder = AgentContextBuilder(Path(self._workspace))
        self._meta_learner: AgentMetaLearner | None = (
            AgentMetaLearner(Path(self._workspace)) if self._workspace else None
        )

        self._memory_consolidator = SessionMemoryConsolidator(
            get_memory_store=lambda: self._memory_store,
            get_memory_config=lambda: self._memory_config,
            get_workspace=lambda: self._workspace,
            get_llm_callable=lambda: self._llm_callable,
            get_model=lambda: self.model,
            get_llm_timeout_seconds=lambda: self._llm_timeout_seconds,
            extract_tool_calls=self._extract_tool_calls,
            sanitize_tool_calls=self._sanitize_tool_calls,
            normalize_args=self._normalize_args,
            strip_think_fn=self._strip_think,
            get_min_transcript_chars=lambda: self._MIN_CONSOLIDATION_TRANSCRIPT_CHARS,
            logger_obj=self._logger,
        )
        self._subagent_orchestrator = SubagentSwarmOrchestrator(
            get_tools=lambda: self._tools,
            get_llm_callable=lambda: self._llm_callable,
            get_model=lambda: self.model,
            get_max_iterations=lambda: self._max_iterations,
            get_workspace=lambda: self._workspace,
            get_allowed_read_roots=lambda: self._allowed_read_roots,
            get_mcp_servers=lambda: self._mcp_servers,
            get_llm_timeout_seconds=lambda: self._llm_timeout_seconds,
            get_tool_timeout_seconds=lambda: self._tool_timeout_seconds,
            get_strict_runtime_tool_guard=lambda: self._strict_runtime_tool_guard,
            get_tool_permission_context=lambda: self._tool_permission_context,
            get_tool_approval_callback=lambda: self._tool_approval_callback,
            get_max_selected_tools=lambda: self._max_selected_tools,
            get_subagent_manager=lambda: self._subagent_manager,
            set_subagent_manager=lambda manager: setattr(
                self, "_subagent_manager", manager
            ),
            get_loop_cls=lambda: AgentLoop,
            extract_think_fn=self._extract_think,
            strip_think_fn=self._strip_think,
            logger_obj=self._logger,
        )

        self._wire_tools()

    @property
    def model(self) -> str:
        return self._resolved_model

    async def run(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        use_memory: Optional[bool] = None,
        channel: Optional[str] = None,
        chat_id: Optional[str] = None,
        media: Optional[List[str]] = None,
        skill_names: Optional[List[str]] = None,
        on_progress: Optional[ProgressCallback] = None,
        on_chunk: Optional[Callable[[str], Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        cancel_event: Optional[Any] = None,
        routine_recorder: Optional[Any] = None,
        inbound_metadata: Optional[Mapping[str, Any]] = None,
    ) -> AgentLoopResult:
        async with self._mcp_run_guard():
            return await self._run_impl(
                user_message,
                session_id=session_id,
                history=history,
                system_prompt=system_prompt,
                use_memory=use_memory,
                channel=channel,
                chat_id=chat_id,
                media=media,
                skill_names=skill_names,
                on_progress=on_progress,
                on_chunk=on_chunk,
                on_event=on_event,
                cancel_event=cancel_event,
                routine_recorder=routine_recorder,
                inbound_metadata=inbound_metadata,
            )

    async def _run_impl(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        history: Optional[Sequence[Mapping[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        use_memory: Optional[bool] = None,
        channel: Optional[str] = None,
        chat_id: Optional[str] = None,
        media: Optional[List[str]] = None,
        skill_names: Optional[List[str]] = None,
        on_progress: Optional[ProgressCallback] = None,
        on_chunk: Optional[Callable[[str], Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        cancel_event: Optional[Any] = None,
        routine_recorder: Optional[Any] = None,
        inbound_metadata: Optional[Mapping[str, Any]] = None,
    ) -> AgentLoopResult:
        run_started = time.perf_counter()
        llm_total_ms = 0.0
        tool_exec_total_ms = 0.0
        tool_call_count = 0
        empty_final_repair_passes = 0
        message_build_ms = 0.0
        mcp_connect_ms = 0.0
        loop_result: Optional[AgentLoopResult] = None
        context_compaction_runs = 0
        context_messages_trimmed = 0
        context_compaction_skipped_active_tasks = 0
        memory_enabled = (
            self._memory_config.enabled if use_memory is None else bool(use_memory)
        )
        inbound_meta = dict(inbound_metadata or {})
        turn_id = str(inbound_meta.get("turn_id") or "").strip()
        parent_id = str(inbound_meta.get("parent_id") or "").strip()

        turn_seq = self._increment_session_turn_counter(session_id)
        if not turn_id:
            turn_id = f"turn-{turn_seq}"
        self._record_session_event(
            session_id=session_id,
            direction="inbound",
            kind="user",
            turn_id=turn_id,
            payload={"text": str(user_message or "")},
        )
        exec_ctx = ToolExecutionContext(
            session_id=session_id,
            workspace=self._workspace,
            channel=channel or "cli",
            chat_id=chat_id or "direct",
            turn_id=turn_id,
            parent_id=parent_id,
            iteration=0,
            metadata=inbound_meta,
        )
        self._logger.info(
            "Processing message from %s on %s using model %s",
            chat_id,
            channel,
            self.model,
        )
        with tool_execution_context(exec_ctx):
            reset_violations = getattr(self._tools, "reset_violation_counts", None)
            if callable(reset_violations):
                reset_violations()
            connect_started = time.perf_counter()
            await self._connect_mcp()
            mcp_connect_ms = (time.perf_counter() - connect_started) * 1000.0
            user_persisted_early = False
            try:
                build_started = time.perf_counter()
                user_message_text = str(user_message)
                messages = await self._build_initial_messages(
                    user_message_text=user_message_text,
                    session_id=session_id,
                    system_prompt=system_prompt,
                    memory_enabled=memory_enabled,
                    channel=channel,
                    chat_id=chat_id,
                    media=media,
                    skill_names=skill_names,
                    history=history,
                    turn_seq=turn_seq,
                )
                message_build_ms = (time.perf_counter() - build_started) * 1000.0
                user_persisted_early = (
                    persist_early_user_turn(
                        self._memory_store,
                        session_id=session_id,
                        user_message_text=user_message_text,
                        max_messages=self._history_persist_limit(),
                        sync_memory_layers=self._sync_memory_layers,
                        turn_id=turn_id,
                        logger_obj=self._logger,
                    )
                    if memory_enabled
                    else False
                )

                tool_runs: List[AgentToolRun] = []
                messages_media: List[str] = list(media or [])
                executed_tools: set[str] = set()
                final_content = ""
                stopped_reason = "done"
                explicit_high_risk_intent = self._has_explicit_high_risk_intent(
                    user_message_text,
                    inbound_metadata=inbound_metadata,
                )
                all_tool_definitions, _tool_sig, tool_index, default_tools = (
                    self._prepare_tool_selection()
                )
                repeated_tool_cycles = 0
                last_tool_cycle_signature: Optional[tuple[str, ...]] = None
                recent_tool_cycle_signatures: List[tuple[str, ...]] = []
                last_iteration = 0
                last_raw_assistant_text = ""
                thinking_blocks: List[str] = []
                empty_final_repair_used = False
                unknown_tool_recovery_used = False

                def _cancel_requested() -> bool:
                    if cancel_event is None:
                        return False
                    checker = getattr(cancel_event, "is_set", None)
                    return bool(checker()) if callable(checker) else bool(cancel_event)

                for iteration in range(1, self._max_iterations + 1):
                    if _cancel_requested():
                        stopped_reason = "cancelled"
                        final_content = "Stopped by user."
                        break
                    last_iteration = iteration
                    iter_token = set_tool_execution_context(
                        exec_ctx.with_iteration(iteration)
                    )
                    try:
                        tool_definitions = self._select_relevant_tool_definitions(
                            all_tool_definitions=all_tool_definitions,
                            tool_index=tool_index,
                            default_tool_definitions=default_tools,
                            user_message_text=user_message_text,
                            messages=messages,
                        )
                        if self._shadow_mode_enabled:
                            candidate = (
                                default_tools
                                if self._shadow_routing_policy == "default"
                                else all_tool_definitions
                            )
                            self._capture_shadow_routing(
                                session_id=session_id,
                                primary=tool_definitions,
                                candidate=candidate,
                                iteration=iteration,
                            )
                        active_node_id = (
                            session_id.split(":", 1)[1].lower()
                            if session_id and session_id.startswith("swarm:")
                            else "planner"
                        )
                        stream_tracker = self._build_stream_tracker(
                            on_progress=on_progress,
                            on_chunk=on_chunk,
                            on_event=on_event,
                            has_prior_thinking=bool(thinking_blocks),
                            active_node_id=active_node_id,
                            parent_id=parent_id,
                        )

                        compaction = self._plan_context_compaction(messages)
                        if compaction.skipped_due_to_active_tasks:
                            context_compaction_skipped_active_tasks += 1
                        compacted_messages = list(compaction.messages)
                        trimmed_count = int(compaction.trimmed_count)
                        if trimmed_count > 0:
                            messages = compacted_messages
                            context_compaction_runs += 1
                            context_messages_trimmed += trimmed_count
                        elif (
                            not compaction.skipped_due_to_active_tasks
                            and compacted_messages != messages
                        ):
                            messages = compacted_messages
                            context_compaction_runs += 1

                        llm_cycle_started = time.perf_counter()
                        try:
                            response, llm_elapsed_ms = await self._execute_llm_cycle(
                                session_id=session_id,
                                iteration=iteration,
                                messages=messages,
                                tool_definitions=tool_definitions,
                                on_token=stream_tracker.on_token,
                            )
                        finally:
                            stream_tracker.flush()
                            await stream_tracker.wait_drained()
                            llm_total_ms += (
                                time.perf_counter() - llm_cycle_started
                            ) * 1000.0

                        if _cancel_requested():
                            stopped_reason = "cancelled"
                            final_content = "Stopped by user."
                            break

                        assistant_text, reasoning = apply_reasoning_content(response)
                        last_raw_assistant_text = assistant_text
                        raw_extracted_calls = self._extract_tool_calls(response)
                        tool_calls = self._sanitize_tool_calls(raw_extracted_calls)
                        iter_thinking = await self._capture_iteration_thinking(
                            stream_tracker=stream_tracker,
                            assistant_text=assistant_text,
                            reasoning=reasoning,
                            has_prior_thinking=bool(thinking_blocks),
                            has_tool_calls=bool(tool_calls),
                            active_node_id=active_node_id,
                            on_event=on_event,
                            on_progress=on_progress,
                        )
                        if iter_thinking:
                            thinking_blocks.append(iter_thinking)
                        self._logger.info(
                            "annolid-bot profile iteration session=%s model=%s iteration=%d llm_ms=%.1f tool_calls=%d",
                            session_id,
                            self.model,
                            iteration,
                            llm_elapsed_ms,
                            len(tool_calls),
                        )

                        if tool_calls:
                            (
                                stalled,
                                stall_reason,
                                stall_content,
                                repeated_tool_cycles,
                                last_tool_cycle_signature,
                                cycle_exec_ms,
                                cycle_call_count,
                            ) = await handle_tool_calls_iteration(
                                session_id=session_id,
                                iteration=iteration,
                                assistant_text=assistant_text,
                                reasoning=reasoning,
                                tool_calls=tool_calls,
                                messages=messages,
                                tool_runs=tool_runs,
                                media_list=messages_media,
                                executed_tools=executed_tools,
                                explicit_high_risk_intent=explicit_high_risk_intent,
                                active_node_id=active_node_id,
                                on_progress=on_progress,
                                dispatch_progress=self._dispatch_progress,
                                notify_visualizer=self._notify_swarm_visualizer,
                                extract_think_fn=self._extract_think,
                                strip_think_fn=self._strip_think,
                                tool_hint_fn=self._tool_hint,
                                to_openai_tool_call_fn=self._to_openai_tool_call,
                                execute_tool_cycle_fn=self._execute_tool_cycle,
                                repeated_tool_cycles=repeated_tool_cycles,
                                last_tool_cycle_signature=last_tool_cycle_signature,
                                recent_tool_cycle_signatures=recent_tool_cycle_signatures,
                                on_event=on_event,
                                cancel_event=cancel_event,
                                routine_recorder=routine_recorder,
                                logger_obj=self._logger,
                            )
                            if stalled:
                                stopped_reason = stall_reason
                                final_content = stall_content
                                break
                            tool_exec_total_ms += cycle_exec_ms
                            tool_call_count += cycle_call_count
                            if _cancel_requested():
                                stopped_reason = "cancelled"
                                final_content = "Stopped by user."
                                break
                            continue

                        stripped_visible = self._strip_think(
                            strip_tool_call_markup(assistant_text)
                        )
                        if (
                            not stripped_visible
                            and not unknown_tool_recovery_used
                            and iteration < self._max_iterations
                        ):
                            recovery_msg = build_unknown_tool_recovery_message(
                                raw_extracted_calls=raw_extracted_calls,
                                tool_definitions=tool_definitions,
                                registered_tool_names=list(self._tools.tool_names),
                            )
                            if recovery_msg is not None:
                                unknown_tool_recovery_used = True
                                messages.append(recovery_msg)
                                continue

                        notify_text_tools_visualizer(
                            assistant_text=assistant_text,
                            active_node_id=active_node_id,
                            notify_visualizer=self._notify_swarm_visualizer,
                        )
                        repeated_tool_cycles = 0
                        last_tool_cycle_signature = None

                        (
                            final_content,
                            raw_final_content,
                            empty_final_repair_used,
                            repair_passes_delta,
                            repair_llm_ms_delta,
                        ) = await resolve_empty_final_answer(
                            session_id=session_id,
                            model=self.model,
                            iteration=iteration,
                            raw_final_content=assistant_text,
                            final_content=stripped_visible,
                            tool_runs=tool_runs,
                            messages=messages,
                            empty_final_repair_used=empty_final_repair_used,
                            on_token=stream_tracker.on_token,
                            can_skip_repair_fn=self._can_skip_empty_final_repair,
                            build_fallback_fn=self._build_tool_only_fallback_answer,
                            repair_empty_final_fn=self._repair_empty_final_answer,
                            logger_obj=self._logger,
                        )
                        empty_final_repair_passes += repair_passes_delta
                        llm_total_ms += repair_llm_ms_delta

                        loop_result = finalize_turn_outputs(
                            memory_store=self._memory_store,
                            session_id=session_id,
                            channel=channel,
                            chat_id=chat_id,
                            user_message_text=user_message_text,
                            turn_id=turn_id,
                            raw_final_content=raw_final_content,
                            final_content=final_content,
                            messages=messages,
                            iterations=iteration,
                            tool_runs=tool_runs,
                            messages_media=messages_media,
                            stopped_reason=stopped_reason,
                            memory_enabled=memory_enabled,
                            user_persisted_early=user_persisted_early,
                            persist_on_empty_content=False,
                            max_history_persist=self._history_persist_limit(),
                            sync_memory_layers=self._sync_memory_layers,
                            record_session_event=self._record_session_event,
                            notify_swarm_visualizer_final=self._notify_swarm_visualizer_final,
                            capture_run_trace=self._capture_anonymized_run_trace,
                            record_meta_learning=self._record_meta_learning_turn,
                            empty_final_repair_used=empty_final_repair_used,
                            llm_total_ms=llm_total_ms,
                            run_started=run_started,
                            thinking="\n\n".join(thinking_blocks).strip(),
                            logger_obj=self._logger,
                        )
                        return loop_result
                    finally:
                        reset_tool_execution_context(iter_token)

                if stopped_reason == "cancelled":
                    if memory_enabled and user_persisted_early and not tool_runs:
                        from .session_store import rollback_early_user_turn

                        rollback_early_user_turn(
                            self._memory_store,
                            session_id=session_id,
                            user_message_text=user_message_text,
                            final_text="",
                            tool_runs=tool_runs,
                            max_messages=self._history_persist_limit(),
                            sync_memory_layers=self._sync_memory_layers,
                            turn_id=turn_id,
                            logger_obj=self._logger,
                        )
                    loop_result = AgentLoopResult(
                        content=final_content or "Stopped by user.",
                        messages=messages,
                        iterations=last_iteration,
                        tool_runs=tool_runs,
                        media=messages_media,
                        stopped_reason="cancelled",
                        thinking="\n\n".join(thinking_blocks).strip(),
                    )
                    return loop_result

                if stopped_reason == "done":
                    stopped_reason = "max_iterations"
                    if not final_content:
                        final_content = build_max_iterations_fallback_message(
                            iteration=last_iteration,
                            tool_runs=tool_runs,
                        )
                loop_result = finalize_turn_outputs(
                    memory_store=self._memory_store,
                    session_id=session_id,
                    channel=channel,
                    chat_id=chat_id,
                    user_message_text=user_message_text,
                    turn_id=turn_id,
                    raw_final_content=last_raw_assistant_text or final_content,
                    final_content=final_content,
                    messages=messages,
                    iterations=last_iteration or self._max_iterations,
                    tool_runs=tool_runs,
                    messages_media=messages_media,
                    stopped_reason=stopped_reason,
                    memory_enabled=memory_enabled,
                    user_persisted_early=user_persisted_early,
                    persist_on_empty_content=True,
                    max_history_persist=self._history_persist_limit(),
                    sync_memory_layers=self._sync_memory_layers,
                    record_session_event=self._record_session_event,
                    notify_swarm_visualizer_final=self._notify_swarm_visualizer_final,
                    capture_run_trace=self._capture_anonymized_run_trace,
                    record_meta_learning=self._record_meta_learning_turn,
                    empty_final_repair_used=empty_final_repair_used,
                    llm_total_ms=llm_total_ms,
                    run_started=run_started,
                    thinking="\n\n".join(thinking_blocks).strip(),
                    logger_obj=self._logger,
                )
                return loop_result
            except asyncio.CancelledError:
                if memory_enabled and user_persisted_early and loop_result is None:
                    from .session_store import rollback_early_user_turn

                    rollback_early_user_turn(
                        self._memory_store,
                        session_id=session_id,
                        user_message_text=user_message_text,
                        final_text="",
                        tool_runs=[],
                        max_messages=self._history_persist_limit(),
                        sync_memory_layers=self._sync_memory_layers,
                        turn_id=turn_id,
                        logger_obj=self._logger,
                    )
                raise
            finally:
                emit_turn_profile_and_snapshot(
                    session_id=session_id,
                    model=self.model,
                    turn_id=turn_id,
                    result=loop_result,
                    run_started=run_started,
                    mcp_connect_ms=mcp_connect_ms,
                    message_build_ms=message_build_ms,
                    llm_total_ms=llm_total_ms,
                    tool_exec_total_ms=tool_exec_total_ms,
                    tool_call_count=tool_call_count,
                    empty_final_repair_passes=empty_final_repair_passes,
                    context_compaction_runs=context_compaction_runs,
                    context_messages_trimmed=context_messages_trimmed,
                    context_compaction_skipped_active_tasks=context_compaction_skipped_active_tasks,
                    record_snapshot_cb=self._record_turn_snapshot,
                    logger_obj=self._logger,
                )
                await self._disconnect_mcp()

    def _build_stream_tracker(
        self,
        *,
        on_progress: Optional[Callable[[str], Any]],
        on_chunk: Optional[Callable[[str], Any]],
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
        has_prior_thinking: bool,
        active_node_id: str,
        parent_id: str,
    ) -> StreamTokenProgressTracker:
        return StreamTokenProgressTracker(
            on_progress=on_progress,
            on_chunk=on_chunk,
            on_event=on_event,
            thinking_prefix="\n\n" if has_prior_thinking else "",
            dispatch_progress=self._dispatch_progress,
            background_tasks=self._background_tasks,
            notify_visualizer=self._notify_swarm_visualizer,
            active_node_id=active_node_id,
            parent_id=parent_id,
            logger_obj=self._logger,
        )

    async def _capture_iteration_thinking(
        self,
        *,
        stream_tracker: StreamTokenProgressTracker,
        assistant_text: str,
        reasoning: str,
        has_prior_thinking: bool,
        has_tool_calls: bool,
        active_node_id: str,
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
        on_progress: Optional[Callable[[str], Any]],
    ) -> str:
        return await capture_iteration_thinking(
            stream_tracker=stream_tracker,
            assistant_text=assistant_text,
            reasoning=reasoning,
            has_prior_thinking=has_prior_thinking,
            has_tool_calls=has_tool_calls,
            active_node_id=active_node_id,
            on_event=on_event,
            on_progress=on_progress,
            dispatch_progress=self._dispatch_progress,
            extract_think_fn=self._extract_think,
            logger_obj=self._logger,
        )

    def _record_meta_learning_turn(
        self,
        *,
        session_id: str,
        user_message_text: str,
        result: AgentLoopResult,
        tool_runs: Sequence[AgentToolRun],
        empty_final_repair_used: bool,
        llm_total_ms: float,
        run_started: float,
    ) -> None:
        record_meta_learning_turn(
            meta_learner=self._meta_learner,
            session_id=session_id,
            user_message_text=user_message_text,
            result=result,
            tool_runs=tool_runs,
            empty_final_repair_used=empty_final_repair_used,
            llm_total_ms=llm_total_ms,
            run_started=run_started,
            logger_obj=self._logger,
        )

    def _invalidate_tool_cache(self) -> None:
        self._cached_tool_signature = None

    @property
    def _mcp_servers(self) -> Dict[str, Any]:
        return self._mcp_manager.mcp_servers

    @_mcp_servers.setter
    def _mcp_servers(self, value: Optional[Dict[str, Any]]) -> None:
        self._mcp_manager.mcp_servers = value or {}

    @property
    def _mcp_stack(self) -> Optional[AsyncExitStack]:
        return self._mcp_manager.stack

    @_mcp_stack.setter
    def _mcp_stack(self, value: Optional[AsyncExitStack]) -> None:
        self._mcp_manager.stack = value

    @property
    def _mcp_connected(self) -> bool:
        return self._mcp_manager.connected

    @_mcp_connected.setter
    def _mcp_connected(self, value: bool) -> None:
        self._mcp_manager.connected = bool(value)

    @property
    def _mcp_connecting(self) -> bool:
        return self._mcp_manager.connecting

    @_mcp_connecting.setter
    def _mcp_connecting(self, value: bool) -> None:
        self._mcp_manager.connecting = bool(value)

    @property
    def _mcp_ref_count(self) -> int:
        return self._mcp_manager.ref_count

    @_mcp_ref_count.setter
    def _mcp_ref_count(self, value: int) -> None:
        self._mcp_manager.ref_count = int(value)

    @property
    def _mcp_registered_tool_names(self) -> set[str]:
        return self._mcp_manager.registered_tool_names

    @property
    def _mcp_lock(self) -> asyncio.Lock:
        return self._mcp_manager.lock

    @property
    def _exclusive_mcp_run_lock(self) -> asyncio.Lock:
        return self._mcp_manager.exclusive_run_lock

    def _mcp_run_guard(self):
        return self._mcp_manager.run_guard()

    def _unregister_mcp_tools(self) -> None:
        self._mcp_manager.unregister_tools()

    def _finalize_mcp_registration(self, before_names: set[str]) -> None:
        self._mcp_manager.finalize_registration(before_names)

    async def _connect_mcp(self) -> None:
        """Acquire a shared or exclusive MCP connection for the current run."""
        await self._mcp_manager.connect()

    async def _execute_llm_cycle(
        self,
        *,
        session_id: str,
        iteration: int,
        messages: Sequence[Mapping[str, Any]],
        tool_definitions: Sequence[Mapping[str, Any]],
        on_token: Optional[Callable[[str], None]] = None,
    ) -> tuple[Dict[str, Any], float]:
        return await execute_llm_cycle(
            llm_callable=self._llm_callable,
            model=self.model,
            session_id=session_id,
            iteration=iteration,
            messages=messages,
            tool_definitions=tool_definitions,
            llm_timeout_seconds=self._llm_timeout_seconds,
            on_token=on_token,
            logger_obj=self._logger,
        )

    def _notify_swarm_visualizer(
        self,
        node_id: str,
        status: str,
        label: str,
        *,
        context: str = "",
        **kwargs: Any,
    ) -> None:
        self._subagent_orchestrator.notify_swarm_visualizer(
            node_id, status, label, context=context, **kwargs
        )

    def _notify_swarm_visualizer_final(
        self, *, session_id: str, raw_content: str, final_content: str
    ) -> None:
        self._subagent_orchestrator.notify_swarm_visualizer_final(
            session_id=session_id,
            raw_content=raw_content,
            final_content=final_content,
            notify_visualizer=self._notify_swarm_visualizer,
        )

    @classmethod
    def _compact_context_messages(
        cls, messages: Sequence[Mapping[str, Any]]
    ) -> tuple[List[Dict[str, Any]], int]:
        decision = cls._plan_context_compaction(messages)
        return list(decision.messages), int(decision.trimmed_count)

    @classmethod
    def _plan_context_compaction(
        cls, messages: Sequence[Mapping[str, Any]]
    ) -> ContextCompactionDecision:
        raw_max_chars = str(os.getenv("ANNOLID_AGENT_CONTEXT_MAX_CHARS", "")).strip()
        max_chars: Optional[int] = cls._CONTEXT_COMPACT_MAX_CHARS
        if raw_max_chars:
            try:
                parsed = int(raw_max_chars)
                max_chars = None if parsed <= 0 else max(2_000, parsed)
            except ValueError:
                max_chars = cls._CONTEXT_COMPACT_MAX_CHARS
        return plan_context_compaction(
            messages,
            max_messages=cls._CONTEXT_COMPACT_MAX_MESSAGES,
            max_non_system_messages=cls._CONTEXT_COMPACT_MAX_NON_SYSTEM_MESSAGES,
            max_chars=max_chars,
        )

    @classmethod
    def _has_unresolved_tool_tasks(cls, messages: Sequence[Mapping[str, Any]]) -> bool:
        del cls
        return has_unresolved_tool_tasks(messages)

    async def _build_initial_messages(
        self,
        *,
        user_message_text: str,
        session_id: str,
        system_prompt: Optional[str],
        memory_enabled: bool,
        channel: Optional[str],
        chat_id: Optional[str],
        media: Optional[List[str]],
        skill_names: Optional[List[str]],
        history: Optional[Sequence[Mapping[str, Any]]],
        turn_seq: int = 0,
    ) -> List[Dict[str, Any]]:
        return await build_initial_messages(
            user_message_text=user_message_text,
            session_id=session_id,
            system_prompt=system_prompt,
            memory_enabled=memory_enabled,
            channel=channel,
            chat_id=chat_id,
            media=media,
            skill_names=skill_names,
            history=history,
            turn_seq=turn_seq,
            memory_store=self._memory_store,
            memory_config=self._memory_config,
            context_builder=self._context_builder,
            persist_long_term_note=self._persist_long_term_memory_note_from_user_text,
            should_consolidate_memory=self._should_consolidate_memory,
            consolidate_memory=self._consolidate_memory,
            set_next_consolidation_turn=self._set_next_consolidation_turn,
            record_memory_telemetry=self._record_memory_telemetry,
            sync_memory_layers=self._sync_memory_layers,
            resolve_system_prompt=self._resolve_system_prompt_content,
            format_memory_facts_fn=self._format_memory_facts,
            get_store_text=self._get_store_text,
        )

    def _resolve_system_prompt_content(
        self,
        *,
        system_prompt: Optional[str],
        user_message_text: str,
        skill_names: Optional[List[str]],
        channel: Optional[str],
        chat_id: Optional[str],
    ) -> str:
        return resolve_system_prompt_content(
            context_builder=self._context_builder,
            system_prompt=system_prompt,
            user_message_text=user_message_text,
            skill_names=skill_names,
            channel=channel,
            chat_id=chat_id,
        )

    def _capture_shadow_routing(
        self,
        *,
        session_id: str,
        primary: Sequence[Mapping[str, Any]],
        candidate: Sequence[Mapping[str, Any]],
        iteration: int,
    ) -> None:
        capture_shadow_routing(
            shadow_mode_enabled=self._shadow_mode_enabled,
            workspace=self._workspace,
            shadow_routing_policy=self._shadow_routing_policy,
            session_id=session_id,
            primary=primary,
            candidate=candidate,
            iteration=iteration,
            logger_obj=self._logger,
        )

    async def _disconnect_mcp(self) -> None:
        await self._mcp_manager.disconnect()

    def remember(self, session_id: str, key: str, value: str) -> None:
        self._memory_consolidator.remember(session_id, key, value)

    def _persist_long_term_memory_note_from_user_text(self, text: str) -> None:
        self._memory_consolidator.persist_long_term_memory_note_from_user_text(text)

    def recall(self, session_id: str, key: Optional[str] = None) -> Any:
        facts = self._memory_store.get_facts(session_id)
        return facts if key is None else facts.get(key)

    def forget(self, session_id: str, key: Optional[str] = None) -> bool:
        if key is None:
            self._memory_store.clear_facts(session_id)
            return True
        return self._memory_store.delete_fact(session_id, key)

    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        return self._memory_store.get_history(session_id)

    def clear_memory(self, session_id: str) -> None:
        self._memory_store.clear_session(session_id)

    async def close(self) -> None:
        subagent_mgr = self._subagent_manager
        if subagent_mgr is not None:
            list_fn = getattr(subagent_mgr, "list_tasks", None)
            cancel_fn = getattr(subagent_mgr, "cancel", None)
            if callable(list_fn) and callable(cancel_fn):
                for tid, meta in list((list_fn() or {}).items()):
                    if str(getattr(meta, "status", "") or "").lower() in {
                        "running",
                        "queued",
                    }:
                        with suppress(Exception):
                            cancel_fn(tid)
        provider = self._provider_impl
        self._provider_impl = None
        if provider is not None:
            close_fn = getattr(provider, "close", None)
            if callable(close_fn):
                await close_fn()
        await self._mcp_manager.close()

    def set_subagent_manager(self, manager: Optional["SubagentManager"]) -> None:
        self._subagent_manager = manager
        self._wire_tools()

    @staticmethod
    def _format_memory_facts(facts: Mapping[str, str]) -> str:
        return format_memory_facts(facts)

    def _history_persist_limit(self) -> int:
        return self._memory_consolidator.history_persist_limit()

    @staticmethod
    def _extract_tools_used(tool_runs: Sequence[AgentToolRun]) -> List[str]:
        return extract_tools_used(tool_runs)

    async def _consolidate_memory(
        self, *, session_id: str, history: Sequence[Mapping[str, Any]]
    ) -> List[Dict[str, Any]]:
        return await self._memory_consolidator.consolidate_memory(
            session_id=session_id,
            history=history,
            request_consolidation=self._request_memory_consolidation,
        )

    def _flush_archive_to_daily_log(
        self,
        *,
        memory: AgentMemoryStore,
        session_id: str,
        transcript: str,
        archive_len: int,
    ) -> None:
        self._memory_consolidator.flush_archive_to_daily_log(
            memory=memory,
            session_id=session_id,
            transcript=transcript,
            archive_len=archive_len,
        )

    def _should_consolidate_memory(
        self, *, session_id: str, history_len: int, turn_seq: int
    ) -> bool:
        return self._memory_consolidator.should_consolidate_memory(
            session_id=session_id, history_len=history_len, turn_seq=turn_seq
        )

    def _set_next_consolidation_turn(self, *, session_id: str, turn_seq: int) -> None:
        self._memory_consolidator.set_next_consolidation_turn(
            session_id=session_id, turn_seq=turn_seq
        )

    def _increment_session_turn_counter(self, session_id: str) -> int:
        return self._memory_consolidator.increment_session_turn_counter(session_id)

    def _get_session_meta_int(self, *, session_id: str, key: str, default: int) -> int:
        return self._memory_consolidator.get_session_meta_int(
            session_id=session_id, key=key, default=default
        )

    def _update_session_meta(
        self, *, session_id: str, updates: Mapping[str, Any]
    ) -> None:
        self._memory_consolidator.update_session_meta(
            session_id=session_id, updates=updates
        )

    def _record_memory_telemetry(
        self,
        *,
        session_id: str,
        outcome: str,
        history_len: int,
        archive_len: int,
        keep_len: int,
        elapsed_ms: float,
    ) -> None:
        self._memory_consolidator.record_memory_telemetry(
            session_id=session_id,
            outcome=outcome,
            history_len=history_len,
            archive_len=archive_len,
            keep_len=keep_len,
            elapsed_ms=elapsed_ms,
        )

    def _append_memory_audit(
        self,
        *,
        session_id: str,
        scope: str,
        mutation: str,
        reason: str,
        before: str,
        after: str,
    ) -> None:
        self._memory_consolidator.append_memory_audit(
            session_id=session_id,
            scope=scope,
            mutation=mutation,
            reason=reason,
            before=before,
            after=after,
        )

    def _sync_memory_layers(
        self, *, session_id: str, reason: str, turn_id: str = ""
    ) -> None:
        self._memory_consolidator.sync_memory_layers(
            session_id=session_id, reason=reason, turn_id=turn_id
        )

    def _set_store_text(
        self,
        method_name: str,
        *,
        session_id: str,
        text: str,
        reason: str,
        turn_id: str = "",
    ) -> None:
        self._memory_consolidator.set_store_text(
            method_name,
            session_id=session_id,
            text=text,
            reason=reason,
            turn_id=turn_id,
        )

    def _record_session_event(
        self,
        *,
        session_id: str,
        direction: str,
        kind: str,
        payload: Mapping[str, Any],
        turn_id: str = "",
        event_id: str = "",
        idempotency_key: str = "",
    ) -> None:
        self._memory_consolidator.record_session_event(
            session_id=session_id,
            direction=direction,
            kind=kind,
            payload=payload,
            turn_id=turn_id,
            event_id=event_id,
            idempotency_key=idempotency_key,
        )

    def _record_turn_snapshot(
        self,
        *,
        session_id: str,
        turn_id: str,
        result: Optional[AgentLoopResult],
        total_ms: float,
        mcp_connect_ms: float,
        message_build_ms: float,
        llm_total_ms: float,
        tool_exec_total_ms: float,
        tool_call_count: int,
        empty_final_repair_passes: int,
        bottleneck_name: str,
        bottleneck_ms: float,
        other_ms: float,
        context_compaction_runs: int,
        context_messages_trimmed: int,
        context_compaction_skipped_active_tasks: int = 0,
    ) -> None:
        payload = build_turn_snapshot_payload(
            session_id=session_id,
            turn_id=turn_id,
            provider=self._provider,
            model=self.model,
            result=result,
            total_ms=total_ms,
            mcp_connect_ms=mcp_connect_ms,
            message_build_ms=message_build_ms,
            llm_total_ms=llm_total_ms,
            tool_exec_total_ms=tool_exec_total_ms,
            tool_call_count=tool_call_count,
            empty_final_repair_passes=empty_final_repair_passes,
            bottleneck_name=bottleneck_name,
            bottleneck_ms=bottleneck_ms,
            other_ms=other_ms,
            context_compaction_runs=context_compaction_runs,
            context_messages_trimmed=context_messages_trimmed,
            context_compaction_skipped_active_tasks=context_compaction_skipped_active_tasks,
        )
        record_turn_snapshot(
            self._memory_store,
            session_id=session_id,
            payload=payload,
            limit=200,
            logger_obj=self._logger,
        )

    def _capture_anonymized_run_trace(
        self,
        *,
        session_id: str,
        channel: Optional[str],
        chat_id: Optional[str],
        user_message_text: str,
        result: AgentLoopResult,
        turn_id: str,
    ) -> None:
        capture_anonymized_run_trace(
            workspace=self._workspace,
            session_id=session_id,
            channel=channel,
            chat_id=chat_id,
            user_message_text=user_message_text,
            result=result,
            turn_id=turn_id,
            logger_obj=self._logger,
        )

    def _get_store_text(self, method_name: str, *, session_id: str) -> str:
        return self._memory_consolidator.get_store_text(
            method_name, session_id=session_id
        )

    def _get_last_consolidated_cursor(
        self, *, session_id: str, history_len: int
    ) -> int:
        return self._memory_consolidator.get_last_consolidated_cursor(
            session_id=session_id, history_len=history_len
        )

    def _set_last_consolidated_cursor(self, *, session_id: str, value: int) -> None:
        self._memory_consolidator.set_last_consolidated_cursor(
            session_id=session_id, value=value
        )

    def _requires_exclusive_mcp_run(self) -> bool:
        return self._mcp_manager.requires_exclusive_run()

    def _can_share_mcp_session(self) -> bool:
        return self._mcp_manager.can_share_session()

    def _replace_session_history(
        self, session_id: str, messages: Sequence[Mapping[str, Any]]
    ) -> None:
        self._memory_consolidator.replace_session_history(session_id, messages)

    def _format_consolidation_transcript(
        self, history: Sequence[Mapping[str, Any]]
    ) -> str:
        return format_consolidation_transcript(history)

    async def _request_memory_consolidation(
        self, *, transcript: str, current_memory: str
    ) -> Dict[str, Any]:
        return await self._memory_consolidator.request_memory_consolidation(
            transcript=transcript, current_memory=current_memory
        )

    def _should_skip_memory_consolidation_llm(self, *, transcript: str) -> bool:
        return self._memory_consolidator.should_skip_memory_consolidation_llm(
            transcript=transcript
        )

    @staticmethod
    def _try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
        return try_parse_json_object(text)

    def _fallback_history_entry(self, transcript: str) -> str:
        return fallback_history_entry(transcript)

    @staticmethod
    def _normalize_history_entry(entry: str) -> str:
        return normalize_history_entry(entry)

    @staticmethod
    def _is_valid_memory_update(previous: str, candidate: str) -> bool:
        return is_valid_memory_update(previous, candidate)

    def _wire_tools(self) -> None:
        self._subagent_orchestrator.wire_tools(
            set_tool_context_cb=self._set_tool_context,
            create_subagent_manager_cb=self._create_default_subagent_manager,
            create_runtime_router_cb=self._create_default_runtime_router,
            swarm_callback=self._create_swarm_manager_and_run,
            build_loop_factory_cb=self._build_subagent_loop_factory,
        )

    def _set_tool_context(
        self, *, channel: Optional[str], chat_id: Optional[str]
    ) -> None:
        self._subagent_orchestrator.set_tool_context(channel=channel, chat_id=chat_id)

    def _create_default_subagent_manager(self) -> Optional["SubagentManager"]:
        return self._subagent_orchestrator.create_default_subagent_manager()

    def _create_default_runtime_router(self) -> Optional[Any]:
        return self._subagent_orchestrator.create_default_runtime_router()

    def _build_subagent_loop_factory(self) -> Callable[[], "AgentLoop"]:
        return self._subagent_orchestrator.build_subagent_loop_factory()

    @staticmethod
    def _parse_swarm_roles(
        task: str, agents: Optional[Sequence[str]] = None
    ) -> List[str]:
        return parse_swarm_roles(task, agents=agents)

    async def _create_swarm_manager_and_run(
        self,
        task: str,
        max_turns: int = 8,
        agents: list[str] | None = None,
        *,
        mode: str = "round_robin",
        resolve_budget: bool = True,
        cancel_event: Optional[Any] = None,
    ) -> str:
        return await self._subagent_orchestrator.create_swarm_manager_and_run(
            task,
            max_turns=max_turns,
            agents=agents,
            loop_factory=self._build_subagent_loop_factory(),
            mode=mode,
            resolve_budget=resolve_budget,
            cancel_event=cancel_event,
        )

    def _build_default_llm_callable(
        self,
        *,
        profile: Optional[str],
        provider: Optional[str],
        model: Optional[str],
    ) -> tuple[LLMCallable, str, Any]:
        return build_default_llm_callable(
            profile=profile,
            provider=provider,
            model=model,
            default_temperature=self._default_temperature,
            resolve_llm_config_fn=resolve_llm_config,
            load_llm_settings_fn=load_llm_settings,
            provider_kind_fn=provider_kind,
            resolve_openai_codex_fn=resolve_openai_codex,
            openai_codex_provider_cls=OpenAICodexProvider,
            resolve_codex_cli_fn=resolve_codex_cli,
            codex_cli_provider_cls=CodexCLIProvider,
            resolve_antigravity_cli_fn=resolve_antigravity_cli,
            antigravity_cli_provider_cls=AntigravityCLIProvider,
            resolve_openai_compat_fn=resolve_openai_compat,
            openai_compat_provider_cls=OpenAICompatProvider,
            unified_llm_provider_cls=UnifiedLLMProvider,
            raise_for_error_response_fn=raise_for_error_response,
            logger_obj=self._logger,
        )
