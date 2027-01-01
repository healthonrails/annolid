---
name: multi-agent-orchestration
description: Delegate tasks to external coding agents (Codex, Antigravity, Claude Code, Gemini CLI, OpenCode), spawn specialized behavior subagents, run consensus swarms, or drive persistent coding sessions.
metadata: '{"annolid":{"always":false,"tags":["subagent","spawn","swarm","multi-agent","delegate","orchestration","roundtable","consensus","coding session","codex","antigravity","agy","claude code","gemini cli","opencode","external agent","background task","behavior subagent"]}}'
---

# Multi-Agent Orchestration & Delegation

Use this skill when delegating tasks to external coding agents (Codex, Antigravity, Claude Code, Gemini CLI, OpenCode), spawning specialized behavior subagents, running multi-perspective swarms, or managing persistent coding sessions.

## Choose the Right Orchestration Tool

### 1. External Coding Agents (`delegate_to_agent`, `coding_session_*`)
Use `delegate_to_agent` first when the user asks to delegate work to Codex, Antigravity (`agy`), Claude Code, Gemini CLI, OpenCode, or any configured CLI agent:
- `delegate_to_agent(action="list_agents", check_health=true)` — check which external CLIs/endpoints are installed, their CLI versions, and auth readiness locally.
- `delegate_to_agent(action="run", agent="auto"|"antigravity"|"codex"|"claude_code"|"gemini_cli"|"opencode", task=..., goal?, invariants?, acceptance_check?, files=[...]?, workspace?, sandbox="read-only"|"workspace-write", wait=true|false, timeout_s=300, max_output_chars?)` — delegate a task inline (`wait=true`) or as a background session (`wait=false`).
- `delegate_to_agent(action="run_batch", tasks=[{task, agent?, files?, label?}, ...], max_parallel=3, sandbox="read-only")` — fan out up to 8 independent read-only investigations in parallel in one tool call.
- Keep `sandbox="read-only"` for reviews, analysis, and planning; request `sandbox="workspace-write"` only when the user explicitly wants file edits in the workspace.
- Follow up on background sessions with `delegate_to_agent(action="poll"|"send"|"list_sessions"|"abort"|"close", session_id=...)` or the equivalent `coding_session_start`, `coding_session_send`, `coding_session_poll`, `coding_session_list`, `coding_session_abort`, and `coding_session_close` tools.

### 2. Specialized Behavior Subagents (`spawn_behavior_subagent`)
Use `spawn_behavior_subagent(task, profile, label?, skill_names?, wait?)` for focused behavior-analysis roles (each loads a curated skill bundle automatically):

- `behavior_assay_inference` (`vision-language-analysis`, `behavior-assay-taxonomy`)
- `behavior_feature_planning` (`behavior-feature-selection`, `experimental-design`)
- `behavior_perception_routing` (`perception-routing`, `model-policy`)
- `behavior_segmentation` (`behavior-segmentation`, `timeline-reasoning`)
- `behavior_analysis_coding` (`sandboxed-analysis`, `metrics-derivation`)
- `behavior_polygon_classifier` (`polygon-classifier-training`, `behavior-evaluation`, `scientific-reporting`, `provenance`)
- `behavior_reporting` (`scientific-reporting`, `provenance`)

### 3. General Subagents & Task Control (`spawn`, `list_tasks`, `get_task_result`, `cancel_task`)
- `spawn(task, label?, runtime?, provider?, model?, workspace?, profile?, skill_names?, wait?)`: run an isolated subagent task (background by default unless `wait=true`).
- `list_tasks()`: inspect running or recently completed subagent and workspace-scoped ACP tasks.
- `get_task_result(task_id=..., task_ids=[...], wait_seconds=0..60)`: fetch one or await multiple background tasks in a single batch call.
- `cancel_task(task_id)`: cancel a runaway or superseded task.

### 4. Multi-Perspective Swarm / Roundtable (`run_swarm`)
- `run_swarm(task, max_turns?, agents?, mode="round_robin"|"chief_of_staff")`: run a bounded collaborative discussion (sequential `round_robin` or parallel fan-out `chief_of_staff` with Chief-of-Staff + Specialists + Reviewer).

## Delegation Best Practices

1. **Give Self-Contained Prompts (4 Anchors):** Include the exact **goal**, file paths (`files`), **invariants**, and **acceptance check** — external agents and subagents do not see implicit chat assumptions.
2. **Offload Bulky Read-Only Exploration:** Use `spawn(..., wait=true)` or `delegate_to_agent(..., sandbox="read-only", wait=true)` to isolate noisy codebase surveys or log audits so only a crisp summary enters the main conversation.
3. **Disjoint Ownership for Parallel Lanes:** Never assign two write-enabled agents to edit the same files concurrently; partition tasks by non-overlapping file paths or branches/worktrees.
4. **Author vs. Independent Fresh Reviewer:** After non-trivial code edits, run a fresh `sandbox="read-only"` review pass focused on diff scope, root-cause correctness, compatibility/security regressions, and verification proof.
5. **Respect Sandbox Defaults & Clean Up:** Keep `sandbox="read-only"` unless the user explicitly approves edits (`workspace-write`). Close completed coding sessions, cancel obsolete tasks, and verify delegated diffs and checks before reporting them.
