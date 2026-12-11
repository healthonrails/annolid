# AGENTS.md, Skills & Power-User Playbook

Annolid Bot and Annolid's repository workflow share the same core design principles for reliable coding and research agents: keep persistent instructions concise, load specialized playbooks on demand, keep MCP schemas lean, bound context before it rots, and verify every change in a closed loop.

## 1. `AGENTS.md`: Concise Operating Constitution

Annolid uses two distinct `AGENTS.md` layers:

- **Repository `AGENTS.md`** (repo root): engineering invariants, architecture layering, vendored tree boundaries, coding-agent execution workflow, and the validation matrix for contributors and coding agents working on Annolid itself.
- **Workspace `AGENTS.md`** (`~/.annolid/workspace/AGENTS.md` or `<workspace>/AGENTS.md`): runtime operating instructions loaded into Annolid Bot's system prompt alongside `SOUL.md`, `USER.md`, `TOOLS.md`, and `IDENTITY.md`.

Best practices:

- Keep `AGENTS.md` crisp (under ~200 lines) with high-signal rules, commands, and invariants—never dump long tutorials into it.
- Use `annolid-run agent-onboard --dry-run` and `annolid-run agent-onboard` to initialize or synchronize workspace templates.
- Untouched bundled templates (`AGENTS.md`, `TOOLS.md`) auto-upgrade safely via SHA-256 hash tracking in `.annolid/bootstrap-manifest.json`, while any user-customized file is preserved untouched.

## 2. `SKILL.md`: On-Demand Playbooks (Zero Idle Prompt Tax)

Skills let you package repeatable multi-step workflows without paying token overhead on unrelated turns.

### Discovery & Precedence

Annolid discovers `<slug>/SKILL.md` directories in priority order (highest wins on name collision):

1. `<workspace>/skills/<slug>/SKILL.md` (workspace-local overrides & custom skills)
2. `<workspace>/.agents/skills/<slug>/SKILL.md` (project-shared `.agents` skills, compatible with cross-agent repo workflows)
3. `~/.annolid/skills/<slug>/SKILL.md` (managed/shared user skills)
4. `annolid/core/agent/skills/<slug>/SKILL.md` (built-in Annolid skills, including `coding-playbook`, `skill-creator`, `mcp-search`, and `multi-agent-orchestration`)
5. Extra directories configured via `ANNOLID_SKILLS_EXTRA_DIRS` or `skills.load.extraDirs` in `~/.annolid/config.json`

### Frontmatter Contract & Strict Validation

```markdown
---
name: my-workflow
description: Concise one-sentence summary of what the skill does and when to trigger it.
metadata: '{"annolid":{"always":false,"tags":["domain phrase","specific keyword"],"requires":{"bins":[]}}}'
---

# My Workflow

Step-by-step commands, safe defaults, and verification steps.
```

- Set `"always": false` by default so full instructions load only when triggered or explicitly requested (`/skill <name>`).
- Keep `metadata` valid JSON (malformed JSON strings fail manifest validation instead of being silently ignored).
- Use specific multi-word or domain `tags` and avoid overly generic single words that cause false-positive auto-loading.
- Keep each `SKILL.md` concise (ideally under 4 KB) and reference only verified tool names and CLI flags.

### Inspecting, Debugging & Reloading Skills

```bash
annolid-run agent skills inspect
annolid-run agent skills refresh
annolid-run agent skills shadow --candidate-pack /path/to/skill-pack
annolid-run agent-skill-pool --task-hint "fix failing test and audit git diff"
```

`annolid-run agent skills inspect` reports workspace/project manifest errors, skill counts by source (`workspace`, `workspace_agents`, `managed`, `builtin`), `always` skill counts, and prompt-budget warnings if too many or oversized `always: true` skills are active.

## 3. Lean MCP Tooling

External MCP servers provide live ground truth, but exposing dozens of unused tool schemas degrades tool selection and burns context tokens.

- Disable unused servers with `"enabled": false` in `~/.annolid/config.json`.
- Scope active servers with `allowTools`, `denyTools`, `maxTools`, and `readOnly: true`.
- Let MCP annotations (`readOnlyHint`, `destructiveHint`) guide parallel read-only execution and human-gated approval prompts.
- See the [MCP guide](mcp.md) for complete configuration examples and security audit checks.

## 4. Context Hygiene, Compaction & 2-Strike Recovery

Long multi-tool conversations suffer from context rot unless working memory is actively managed:

- **Dual message + character compaction:** `AgentLoop` compacts older non-system turns automatically when history exceeds either the message window (`48` messages) or the character budget (default `160,000` characters, configurable via `ANNOLID_AGENT_CONTEXT_MAX_CHARS`; set `0` to disable char-based compaction), while keeping system prompts and assistant/tool-call pairs intact.
- **Head + tail tool output preservation:** Oversized plain-text outputs (such as test logs, tracebacks, or diffs) are truncated from the middle so both initial context and trailing failure summaries stay visible to the model.
- **2-strike loop recovery:** If the agent repeats an identical tool call a second time, Annolid injects a concise course-correction nudge prompting a strategy change; a third consecutive identical cycle stalls cleanly (`stopped_reason="repeated_tool_calls"`) instead of burning iterations.
- **Inspect runtime telemetry:** Use `annolid-run agent-turn-snapshots --session-id <id>` to inspect tool usage counts, timings, and context compaction runs.

## 5. Closed Verification Loops, Parallelism & Safe Review

For coding and analysis tasks, use the built-in `coding-playbook` and `multi-agent-orchestration` skills (or type `/skill coding-playbook` in chat):

1. **Frame with 4 anchors:** Goal, exact Files/Symbols, Invariants, and Acceptance Command. Write a 3–5 bullet plan before editing more than 3 files.
2. **Closed verification loop:** Write or run a failing check first, apply the minimal root fix, then climb the verification pyramid (lint -> targeted tests -> lean-install/docs/GUI checks) *after* the final edit.
3. **Read-only offloading & independent review:** Delegate bulky exploration or independent diff review using `spawn(..., wait=true)` or `delegate_to_agent(..., sandbox="read-only", wait=true)` so exploratory noise stays out of the main thread.
4. **Disjoint ownership & diff audit:** Keep parallel write lanes on non-overlapping files/worktrees, review `git_status` and `git_diff` before handoff, and keep destructive actions behind explicit confirmation or `allow_mutation=true`.

## Related Docs

- [Agent and Automation Overview](agent_and_automation.md)
- [Model Context Protocol (MCP)](mcp.md)
- [Agent CLI with `annolid-run`](agent_annolid_run.md)
- [Codex and ACP](codex_and_acp.md)
- [Agent Security](agent_security.md)
