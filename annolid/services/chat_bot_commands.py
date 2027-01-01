"""Service facade for SOTA Annolid Bot chat slash commands.

Implements Vault-safe `/remember`, transparent `/memory`, Learn-by-Watching
`/routine`, and `/swarm` status/stop controls cleanly inside `annolid.services`
so GUI widgets never import `annolid.core.agent` directly.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional

from annolid.core.agent.memory import AgentMemoryStore
from annolid.core.agent.routines import (
    RoutineCompiler,
    RoutineRecorder,
    RoutineStore,
    slugify_routine_name,
)
from annolid.core.agent.security_redaction import (
    detect_secret_categories,
    redact_with_vault_secrets,
)
from annolid.core.agent.subagent import (
    cancel_tracked_subagent_task,
    drain_recent_subagent_announcements,
    list_tracked_subagent_tasks,
)
from annolid.core.agent.swarm import cancel_active_swarm, list_active_swarms
from annolid.infrastructure.agent_workspace import get_agent_workspace_path
from annolid.utils.atomic_io import atomic_write_text

__all__ = [
    "cancel_chat_active_tasks",
    "compile_and_save_routine_recorder",
    "create_routine_recorder",
    "get_chat_active_tasks_snapshot",
    "run_chat_memory_command",
    "run_chat_remember_command",
    "run_chat_routine_command",
    "run_chat_swarm_control_command",
]

_KV_LINE_RE = re.compile(r"^([A-Za-z0-9_.\- ]{1,64})\s*=\s*(.+)$")


def _resolve_workspace(workspace: Optional[Path | str]) -> Path:
    if workspace:
        return Path(workspace).expanduser().resolve()
    return Path(get_agent_workspace_path()).expanduser().resolve()


def run_chat_remember_command(
    *,
    note: str,
    workspace: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Save a durable fact to `memory/MEMORY.md` while enforcing the Vault-vs-Memory boundary."""
    text = str(note or "").strip()
    if not text:
        return {
            "ok": False,
            "error": (
                "Usage: `/remember <note>` or `/remember key=value` "
                "(e.g. `/remember prefer_model=grok-4` or `/remember Mouse IDs are left-to-right`)."
            ),
        }

    secret_hits = detect_secret_categories(text)
    if secret_hits:
        return {
            "ok": False,
            "blocked_secret": True,
            "secret_categories": secret_hits,
            "error": (
                "Refused to save credentials into persistent `MEMORY.md` "
                f"(detected: {', '.join(secret_hits)}). "
                "Keep secrets isolated in the Secret Vault via "
                "`annolid-run agent-secrets-set --path <config.path> --local <name> --value ...`."
            ),
        }

    ws = _resolve_workspace(workspace)
    store = AgentMemoryStore(ws)
    existing = store.read_long_term().rstrip()
    kv_match = _KV_LINE_RE.match(text)
    if kv_match:
        key = kv_match.group(1).strip()
        value = redact_with_vault_secrets(kv_match.group(2).strip()).strip()
        line = f"- {key}: {value}"
        lines = existing.splitlines() if existing else []
        key_pat = re.compile(rf"^\s*-\s*{re.escape(key)}\s*:")
        replaced = False
        for idx, cur in enumerate(lines):
            if key_pat.match(cur):
                lines[idx] = line
                replaced = True
                break
        if not replaced:
            lines.append(line)
        updated = "\n".join(lines).rstrip() + "\n"
        mode = "updated" if replaced else "saved"
    else:
        clean_note = redact_with_vault_secrets(text).strip()
        line = f"- {clean_note}"
        existing_lines = {ln.strip() for ln in existing.splitlines() if ln.strip()}
        if line in existing_lines:
            return {
                "ok": True,
                "result": f"Already remembered in `memory/MEMORY.md`:\n{line}",
                "line": line,
                "mode": "unchanged",
            }
        updated = (existing + "\n" + line).strip() + "\n" if existing else line + "\n"
        mode = "saved"

    store.write_long_term(updated)
    return {
        "ok": True,
        "result": (
            f"Memory {mode} to `memory/MEMORY.md`:\n{line}\n\n"
            "_Note: live chat instructions always override historical memory._"
        ),
        "line": line,
        "mode": mode,
    }


def run_chat_memory_command(
    *,
    action: str = "show",
    query: str = "",
    target: str = "",
    workspace: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Inspect, search, forget, audit, or check budget of workspace memory files."""
    ws = _resolve_workspace(workspace)
    store = AgentMemoryStore(ws)
    act = str(action or "show").strip().lower()

    if act in {"help"}:
        return {
            "ok": True,
            "result": (
                "## Memory Commands\n\n"
                "- `/memory` or `/memory show [MEMORY.md|HISTORY.md|DREAMS.md]`: view persistent memory.\n"
                "- `/memory search <query>`: search across `MEMORY.md`, `HISTORY.md`, `DREAMS.md`, and daily notes.\n"
                "- `/memory forget <pattern>`: remove matching lines from `MEMORY.md`.\n"
                "- `/memory budget`: show char counts and prompt-context footprint.\n"
                "- `/memory audit`: scan memory files for accidental secret leakage.\n"
                "- `/remember <note | key=value>`: save a durable fact (Vault-safe)."
            ),
        }

    if act in {"show", "list", "view"}:
        file_name = str(target or "MEMORY.md").strip() or "MEMORY.md"
        try:
            payload = store.memory_get(file_name, start_line=1, max_chars=6000)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if payload.get("error"):
            return {
                "ok": True,
                "result": (
                    f"## Workspace Memory (`{file_name}`)\n\n"
                    "*(Empty — use `/remember <note>` to save durable facts.)*"
                ),
            }
        content = str(payload.get("content") or "").strip()
        if not content:
            content = "*(Empty — use `/remember <note>` to save durable facts.)*"
        trunc = "\n\n*(truncated)*" if payload.get("truncated") else ""
        return {
            "ok": True,
            "result": (
                f"## Workspace Memory (`{payload.get('path')}` — "
                f"{payload.get('total_lines', 0)} lines)\n\n{content}{trunc}"
            ),
        }

    if act in {"search", "find", "grep"}:
        q = str(query or target or "").strip()
        if not q:
            return {"ok": False, "error": "Usage: `/memory search <query>`"}
        hits = store.memory_search(q, top_k=6, max_snippet_chars=300)
        if not hits:
            return {"ok": True, "result": f"No memory matches found for `{q}`."}
        lines = [f"## Memory Search (`{q}` — {len(hits)} matches)", ""]
        for row in hits:
            snippet = " ".join(str(row.get("snippet") or "").splitlines())[:240]
            lines.append(
                f"- `{row.get('path')}:{row.get('line_start')}-{row.get('line_end')}` "
                f"(score={float(row.get('score') or 0.0):.2f}): {snippet}"
            )
        return {"ok": True, "result": "\n".join(lines)}

    if act in {"forget", "delete", "remove"}:
        pattern = str(query or target or "").strip()
        if not pattern:
            return {"ok": False, "error": "Usage: `/memory forget <text or key>`"}
        existing = store.read_long_term()
        if not existing.strip():
            return {"ok": True, "result": "`memory/MEMORY.md` is already empty."}
        pat_low = pattern.lower()
        kept: List[str] = []
        removed: List[str] = []
        for ln in existing.splitlines():
            if pat_low in ln.lower() and not ln.strip().startswith("#"):
                removed.append(ln.strip())
            else:
                kept.append(ln)
        if not removed:
            return {
                "ok": True,
                "result": f"No lines matching `{pattern}` found in `memory/MEMORY.md`.",
            }
        new_body = "\n".join(kept).strip()
        atomic_write_text(store.memory_file, (new_body + "\n") if new_body else "")
        preview = "\n".join(f"- ~~{r}~~" for r in removed[:10])
        return {
            "ok": True,
            "removed_count": len(removed),
            "result": (
                f"Removed {len(removed)} line(s) from `memory/MEMORY.md`:\n{preview}"
            ),
        }

    if act == "budget":
        mem_text = store.read_long_term()
        hist_text = (
            store.history_file.read_text(encoding="utf-8")
            if store.history_file.exists()
            else ""
        )
        dreams_path = store.memory_dir / "DREAMS.md"
        dreams_text = (
            dreams_path.read_text(encoding="utf-8") if dreams_path.exists() else ""
        )
        daily_files = store.list_memory_files()
        injected = store.get_memory_context()
        return {
            "ok": True,
            "result": (
                "## Memory Budget\n\n"
                f"- Workspace: `{ws}`\n"
                f"- `MEMORY.md`: {len(mem_text):,} chars ({len(mem_text.splitlines())} lines)\n"
                f"- `HISTORY.md`: {len(hist_text):,} chars ({len(hist_text.splitlines())} lines)\n"
                f"- `DREAMS.md`: {len(dreams_text):,} chars\n"
                f"- Daily logs: {len(daily_files)} file(s)\n"
                f"- Injected system-prompt memory context: {len(injected):,} / 12,000 chars"
            ),
        }

    if act == "audit":
        findings: List[str] = []
        for path in [
            store.memory_file,
            store.history_file,
            store.memory_dir / "DREAMS.md",
            *store.list_memory_files()[:14],
        ]:
            if not path.exists():
                continue
            try:
                body = path.read_text(encoding="utf-8")
            except OSError:
                continue
            cats = detect_secret_categories(body)
            if cats:
                findings.append(
                    f"- `{path.name}`: potential secret pattern(s) ({', '.join(cats)})"
                )
        if not findings:
            return {
                "ok": True,
                "findings": [],
                "result": "## Memory Security Audit\n\nNo credential or secret patterns detected across workspace memory files.",
            }
        return {
            "ok": True,
            "findings": findings,
            "result": (
                "## Memory Security Audit (Findings)\n\n"
                + "\n".join(findings)
                + "\n\nUse `/memory forget <pattern>` or clean the file and move credentials to the Secret Vault."
            ),
        }

    return {
        "ok": False,
        "error": f"Unknown `/memory` subcommand `{act}`. Try `/memory help`.",
    }


def create_routine_recorder(*, name: str, source_prompt: str = "") -> RoutineRecorder:
    return RoutineRecorder(name=name, source_prompt=source_prompt)


def compile_and_save_routine_recorder(
    recorder: RoutineRecorder,
    *,
    workspace: Optional[Path | str] = None,
    description: str = "",
) -> Dict[str, Any]:
    ws = _resolve_workspace(workspace)
    spec = RoutineCompiler.compile_from_recorder(
        recorder, description=description, only_successful=False
    )
    store = RoutineStore(ws)
    saved = store.save(spec, compile_skill=True)
    return {
        "ok": True,
        "spec": spec.to_dict(),
        **saved,
        "result": (
            f"Compiled routine `{spec.name}` (`{spec.slug}`) with {len(spec.steps)} step(s).\n"
            f"- JSON: `{saved['routine_path']}`\n"
            f"- Skill: `{saved.get('skill_path', '')}`\n"
            f"- Parameters: {', '.join(f'`{k}`' for k in spec.parameters) or '(none)'}\n"
            f"Run `/routine dry-run {spec.slug}` to preview or `/routine run {spec.slug}` to replay."
        ),
    }


def run_chat_routine_command(
    *,
    action: str = "list",
    name: str = "",
    params: Optional[Mapping[str, Any]] = None,
    workspace: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Manage learned Annolid Bot routines (`list`, `show`, `dry-run`, `run`, `delete`, `help`)."""
    ws = _resolve_workspace(workspace)
    store = RoutineStore(ws)
    act = str(action or "list").strip().lower()

    if act == "help":
        return {
            "ok": True,
            "result": (
                "## Learned Routines (Learn by Watching)\n\n"
                "- `/routine record <name>`: start recording tool steps from subsequent turns.\n"
                "- `/routine stop`: stop recording and compile the trajectory into a reusable routine + `SKILL.md`.\n"
                "- `/routine list`: list saved routines in this workspace.\n"
                "- `/routine show <name>`: inspect routine parameters and steps.\n"
                "- `/routine dry-run <name> [key=value ...]`: preview resolved tool steps without executing.\n"
                "- `/routine run <name> [key=value ...]`: execute a saved routine.\n"
                "- `/routine delete <name>`: remove a saved routine and its compiled skill."
            ),
        }

    if act == "list":
        specs = store.list_routines()
        if not specs:
            return {
                "ok": True,
                "routines": [],
                "result": (
                    "## Saved Routines\n\n"
                    "*(None yet — run `/routine record <name>`, perform your workflow, then `/routine stop`.)*"
                ),
            }
        lines = [f"## Saved Routines ({len(specs)})", ""]
        for spec in specs:
            p_str = ", ".join(spec.parameters.keys()) if spec.parameters else "none"
            lines.append(
                f"- `{spec.slug}` — {len(spec.steps)} step(s) (params: `{p_str}`): {spec.description}"
            )
        return {
            "ok": True,
            "routines": [s.to_dict() for s in specs],
            "result": "\n".join(lines),
        }

    if act == "show":
        if not name:
            return {"ok": False, "error": "Usage: `/routine show <name>`"}
        spec = store.load(name)
        if spec is None:
            return {
                "ok": False,
                "error": f"Routine `{slugify_routine_name(name)}` not found.",
            }
        lines = [
            f"## Routine `{spec.name}` (`{spec.slug}`)",
            "",
            spec.description,
            "",
            f"- Verified: `{spec.verified}`",
            f"- Parameters: {json.dumps(spec.parameters, ensure_ascii=False)}",
            "",
            "### Steps",
        ]
        for idx, step in enumerate(spec.steps, 1):
            lines.append(
                f"{idx}. `{step.tool}` `{json.dumps(step.arguments, ensure_ascii=False, sort_keys=True)}`"
            )
        return {"ok": True, "spec": spec.to_dict(), "result": "\n".join(lines)}

    if act in {"dry_run", "dry-run", "preview"}:
        if not name:
            return {
                "ok": False,
                "error": "Usage: `/routine dry-run <name> [key=value ...]`",
            }
        spec = store.load(name)
        if spec is None:
            return {
                "ok": False,
                "error": f"Routine `{slugify_routine_name(name)}` not found.",
            }
        resolved_params, steps = RoutineCompiler.resolve_steps(spec, overrides=params)
        lines = [
            f"## Routine Dry-Run: `{spec.name}` (`{spec.slug}`)",
            "",
            f"- Resolved parameters: {json.dumps(resolved_params, ensure_ascii=False)}",
            "",
        ]
        for row in steps:
            lines.append(
                f"{row['index']}. `{row['tool']}` -> "
                f"`{json.dumps(row['arguments'], ensure_ascii=False, sort_keys=True)}`"
            )
        return {
            "ok": True,
            "resolved_params": resolved_params,
            "steps": steps,
            "result": "\n".join(lines),
        }

    if act == "run":
        if not name:
            return {
                "ok": False,
                "error": "Usage: `/routine run <name> [key=value ...]`",
            }
        spec = store.load(name)
        if spec is None:
            return {
                "ok": False,
                "error": f"Routine `{slugify_routine_name(name)}` not found.",
            }
        replay_prompt = RoutineCompiler.render_replay_prompt(spec, overrides=params)
        return {
            "ok": True,
            "replay_prompt": replay_prompt,
            "slug": spec.slug,
            "result": replay_prompt,
        }

    if act in {"delete", "remove", "rm"}:
        if not name:
            return {"ok": False, "error": "Usage: `/routine delete <name>`"}
        removed = store.delete(name)
        slug = slugify_routine_name(name)
        if not removed:
            return {"ok": False, "error": f"Routine `{slug}` not found."}
        return {
            "ok": True,
            "result": f"Deleted routine `{slug}` and its compiled `SKILL.md`.",
        }

    return {
        "ok": False,
        "error": f"Unknown `/routine` action `{act}`. Try `/routine help`.",
    }


def run_chat_swarm_control_command(
    *,
    action: str = "status",
    swarm_id: str = "",
) -> Dict[str, Any]:
    """Inspect or cooperatively stop active swarms."""
    act = str(action or "status").strip().lower()
    if act == "help":
        return {
            "ok": True,
            "result": (
                "## Swarm Commands\n\n"
                "- `/swarm <task> [mode=chief_of_staff|round_robin] [turns=N] [agents=Role1,Role2]`: run a multi-agent swarm.\n"
                "- `/swarm status`: list currently active swarms.\n"
                "- `/swarm stop [swarm_id]`: cancel an active swarm (or all active swarms).\n"
                "- `/swarm view`: open the 3D Swarm Visualizer."
            ),
        }
    if act == "status":
        rows = list_active_swarms()
        if not rows:
            return {
                "ok": True,
                "swarms": [],
                "result": "## Swarm Status\n\nNo active swarms are currently running.",
            }
        lines = [f"## Active Swarms ({len(rows)})", ""]
        for row in rows:
            lines.append(
                f"- `{row['swarm_id']}` [{row['mode']}] ({row['status']}, {row['elapsed_s']}s) "
                f"agents={', '.join(row['agents'])}: {row['task']}"
            )
        return {"ok": True, "swarms": rows, "result": "\n".join(lines)}

    if act in {"stop", "cancel"}:
        cancelled = cancel_active_swarm(swarm_id or None)
        if not cancelled:
            return {
                "ok": True,
                "cancelled": [],
                "result": "No matching active swarm was running.",
            }
        return {
            "ok": True,
            "cancelled": cancelled,
            "result": f"Requested cancellation for swarm(s): {', '.join(f'`{s}`' for s in cancelled)}.",
        }

    return {
        "ok": False,
        "error": f"Unknown `/swarm` control action `{act}`. Try `/swarm help`.",
    }


def get_chat_active_tasks_snapshot(
    *, drain_announcements: bool = True
) -> Dict[str, Any]:
    """Return active swarms, background subagents, coding sessions, and announcements."""
    from annolid.core.agent.coding_harness import list_active_coding_sessions

    swarms = list_active_swarms()
    subagents = list_tracked_subagent_tasks(include_finished=False)
    coding_sessions = list_active_coding_sessions()
    announcements = drain_recent_subagent_announcements() if drain_announcements else []
    return {
        "ok": True,
        "swarms": swarms,
        "subagents": subagents,
        "coding_sessions": coding_sessions,
        "announcements": announcements,
        "active_count": len(swarms) + len(subagents) + len(coding_sessions),
    }


def cancel_chat_active_tasks(*, kind: str = "all", task_id: str = "") -> Dict[str, Any]:
    """Cooperatively cancel active swarms, background subagents, and coding sessions."""
    from annolid.core.agent.coding_harness import cancel_active_coding_session

    norm_kind = str(kind or "all").strip().lower()
    target = str(task_id or "").strip() or None
    cancelled_swarms: List[str] = []
    cancelled_subagents: List[str] = []
    cancelled_coding: List[str] = []
    if norm_kind in {"all", "swarm", "swarms"}:
        cancelled_swarms = cancel_active_swarm(target)
    if norm_kind in {"all", "subagent", "subagents", "task", "tasks"}:
        cancelled_subagents = cancel_tracked_subagent_task(target)
    if norm_kind in {"all", "coding", "delegation", "session", "sessions"}:
        cancelled_coding = cancel_active_coding_session(target)
    total = len(cancelled_swarms) + len(cancelled_subagents) + len(cancelled_coding)
    return {
        "ok": True,
        "cancelled_swarms": cancelled_swarms,
        "cancelled_subagents": cancelled_subagents,
        "cancelled_coding_sessions": cancelled_coding,
        "total_cancelled": total,
    }
