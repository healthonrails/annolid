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
- `delegate_to_agent(action="list_agents")` — check which external CLIs/endpoints are installed and available locally.
- `delegate_to_agent(action="run", agent="auto"|"antigravity"|"codex"|"claude_code"|"gemini_cli"|"opencode", task=..., files=[...]?, workspace?, sandbox="read-only"|"workspace-write", wait=true|false, timeout_s=300)` — delegate a task inline (`wait=true`) or as a background session (`wait=false`).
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

### 3. General Subagents & Task Control (`spawn`, `list_tasks`, `cancel_task`)
- `spawn(task, label?, runtime?, provider?, model?, workspace?, profile?, skill_names?, wait?)`: run an isolated subagent task (background by default unless `wait=true`).
- `list_tasks()`: inspect running or recently completed subagent tasks.
- `cancel_task(task_id)`: cancel a runaway or superseded task.

### 4. Multi-Perspective Swarm / Roundtable (`run_swarm`)
- `run_swarm(task, max_turns?, agents?)`: run a bounded collaborative discussion across multiple personas/perspectives (for brainstorming experimental designs, architecture tradeoffs, or peer critique).

## Delegation Best Practices

1. **Give Self-Contained Prompts**: Include exact file paths (`files`), workspace context, acceptance criteria, and expected outputs — external agents and subagents do not see implicit chat assumptions.
2. **Respect Sandbox Defaults**: Default to `sandbox="read-only"` unless the user explicitly approves edits (`workspace-write`).
3. **Clean Up & Verify**: Close completed coding sessions, cancel obsolete tasks, and always verify delegated paths, diffs, and metrics before reporting them to the user.
