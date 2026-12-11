---
name: coding-playbook
description: Apply power-user coding-agent workflows for spec-first framing, plan-first multi-file edits, agentic TDD verification loops, context hygiene, 2-strike recovery, and diff auditing.
metadata: '{"annolid":{"always":false,"tags":["coding playbook","tdd","bug fix","refactor","code review","diff review","plan first","context hygiene","debugging","regression test","power user","verification loop"]}}'
---

# Coding Agent Power-User Playbook

Use this skill for software engineering, debugging, refactoring, test-writing, and code-review tasks inside a repository workspace.

## 1. Spec-First Framing & Plan-First Mode

Anchor every non-trivial coding task on 4 concrete items before editing:

1. **Goal:** exact user-visible behavior or bug fix.
2. **Files / Symbols:** verified paths found via `code_search`, `list_dir`, and `read_file`.
3. **Invariants:** public APIs, CLI flags, schemas, permissions, and layer rules that must not break.
4. **Acceptance Command:** the exact lint/test command that proves completion.

For edits touching **more than 3 files** or crossing subsystem boundaries, write a 3–5 bullet plan and blast radius before calling `edit_file` or `write_file`.

## 2. Closed Verification Loop (Agentic TDD)

1. Reproduce the failure or write a focused regression test first (`pytest -q --tb=short <test>`).
2. Confirm the test fails for the expected reason before editing production code.
3. Apply the minimal fix at the true root boundary (no bare `except:` or silent fallbacks).
4. Climb the verification pyramid: fast linter/format check -> targeted unit tests -> broader contract/integration checks.
5. Never claim a check passed unless it actually ran *after* the final edit.

## 3. Context Hygiene & 2-Strike Reset

- Keep command outputs bounded (`-q`, `--tb=short`, targeted test files) and cite file paths instead of pasting giant logs.
- **2-strike rule:** if the same tool call or error fails twice, stop patching symptoms. Re-read the full traceback and failing source boundary, switch strategy, or ask one focused question if genuinely blocked.

## 4. Isolation, Delegation & Diff Audit

- Offload bulky read-only codebase exploration or independent diff review via `spawn` or `delegate_to_agent(..., sandbox="read-only", wait=true)` so exploratory noise stays out of the main turn.
- Keep `sandbox="read-only"` by default when delegating; use `sandbox="workspace-write"` only with explicit approval and disjoint file ownership.
- Before finishing, inspect `git_status` and `git_diff` to verify:
  1. Only intended files changed (no unrelated formatting churn or stray artifacts).
  2. Root cause fixed cleanly without swallowing errors.
  3. External contracts, security boundaries, and docs stay synchronized.
  4. Final verification ran after the last edit.
